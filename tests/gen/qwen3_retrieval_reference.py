"""Offline validation of a local Qwen3 retrieval checkpoint and a running server.

No network model downloads or remote code. Produce reference.json, then optionally
compare a Radiance deployment with --url and --model. Not run by CMake/CTest.
"""
import argparse
import json
import urllib.request
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("checkpoint", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--url")
p.add_argument("--model", default="qwen3")
p.add_argument("--threads", type=int, default=4)
a = p.parse_args()

if not a.url:
    import torch
    import transformers
    from transformers import AutoTokenizer, Qwen3Model, Qwen3ForCausalLM
    torch.set_num_threads(a.threads)
    rerank = (a.checkpoint / "1_LogitScore/config.json").exists()
    tokenizer = AutoTokenizer.from_pretrained(a.checkpoint, local_files_only=True,
                                               trust_remote_code=False, padding_side="left")
    cls = Qwen3ForCausalLM if rerank else Qwen3Model
    model, info = cls.from_pretrained(a.checkpoint, local_files_only=True, trust_remote_code=False,
                dtype=torch.bfloat16, attn_implementation="sdpa", output_loading_info=True)
    if info.get("missing_keys") or info.get("unexpected_keys") or info.get("mismatched_keys"):
        raise RuntimeError(info)
    model.eval()
    query = "Where can I borrow books?"
    docs = ["A public library lends books.", "A football match is played on grass.",
            "The library offers free books to borrow with a membership card."]
    cases = []
    if rerank:
        ids = json.loads((a.checkpoint / "1_LogitScore/config.json").read_text())
        instruction = "Given a web search query, retrieve relevant passages that answer the query"
        inputs = [tokenizer.apply_chat_template([
            {"role": "query", "content": query}, {"role": "document", "content": d}],
            tokenize=False) for d in docs]
        for doc, text in zip(docs, inputs):
            encoded = tokenizer(text, return_tensors="pt", add_special_tokens=False)
            with torch.no_grad():
                h = model.model(**encoded, use_cache=False).last_hidden_state[:, -1].float()
                logits = torch.nn.functional.linear(h, model.lm_head.weight[
                    [ids["false_token_id"], ids["true_token_id"]]].float())
                score = logits.softmax(-1)[0, 1].item()
            cases.append({"request": {"query": query, "documents": [doc]},
                          "tokens": encoded.input_ids[0].tolist(), "score": score})
    else:
        prompts = json.loads((a.checkpoint / "config_sentence_transformers.json").read_text())["prompts"]
        for text, name in [(query, "query"), *[(d, "document") for d in docs]]:
            encoded = tokenizer(prompts[name] + text, return_tensors="pt")
            with torch.no_grad():
                h = model(**encoded, use_cache=False).last_hidden_state[:, -1].float()
                vec = torch.nn.functional.normalize(h, dim=-1)[0].tolist()
            cases.append({"request": {"input": text, "prompt_name": name},
                          "tokens": encoded.input_ids[0].tolist(), "embedding": vec})
    a.output.write_text(json.dumps({"checkpoint": str(a.checkpoint), "rerank": rerank,
        "torch": torch.__version__, "transformers": transformers.__version__, "cases": cases}, indent=2))
    print(a.output)
else:
    import math
    data = json.loads(a.output.read_text())
    results = []
    failures = []
    for index, case in enumerate(data["cases"], start=1):
        body = {"model": a.model, **case["request"]}
        endpoint = "/v1/rerank" if data["rerank"] else "/v1/embeddings"
        req = urllib.request.Request(a.url.rstrip("/") + endpoint,
              data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=180) as response:
            answer = json.load(response)
        count = answer["usage"]["prompt_tokens"]
        if count != len(case["tokens"]):
            failures.append(f"Case {index}: {count} prompt tokens, expected {len(case['tokens'])}")
        if data["rerank"]:
            actual = answer["results"][0]["relevance_score"]
            error = abs(actual - case["score"])
            if not error < 0.015:
                failures.append(f"Case {index}: rerank score error {error:.6f} must be below 0.015")
            results.append({"score": actual, "reference": case["score"], "absolute_error": error})
        else:
            actual = answer["data"][0]["embedding"]
            expected = case["embedding"]
            if len(actual) != len(expected):
                failures.append(f"Case {index}: embedding width {len(actual)}, expected {len(expected)}")
                continue
            cosine = sum(x*y for x,y in zip(actual,expected)) / math.sqrt(
                sum(x*x for x in actual) * sum(x*x for x in expected))
            if not cosine > .999:
                failures.append(f"Case {index}: embedding cosine {cosine:.6f} must exceed 0.999")
            results.append({"cosine": cosine, "max_absolute_error": max(abs(x-y) for x,y in zip(actual,expected))})
    print(json.dumps(results, indent=2))
    if failures:
        raise SystemExit("\n".join(failures))
