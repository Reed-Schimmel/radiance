"""Offline Qwen3 oracle, never invoked by CMake/CTest.

Run with CPU torch and transformers; versions are recorded in the fixture.
Uses the upstream Qwen3Model with SDPA, BF16 weights and activations. The scalar
head is evaluated in FP32, matching Radiance's logits_gemm contract.
"""
import json
from pathlib import Path
import torch
import transformers
from transformers import Qwen3Config, Qwen3Model

torch.set_num_threads(1)
torch.manual_seed(1701)
config = Qwen3Config(hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                    vocab_size=320, max_position_embeddings=1024, rms_norm_eps=1e-6,
                    rope_theta=1000000, tie_word_embeddings=True)
config._attn_implementation = "sdpa"
model = Qwen3Model(config).to(torch.bfloat16).eval()
# Nontrivial norms expose wrong gain/rounding laws. Larger branches make causal
# masking and last-token selection observable even in a tiny randomly seeded model.
with torch.no_grad():
    for name, p in model.named_parameters():
        if "norm" in name:
            p.copy_(torch.empty_like(p, dtype=torch.float32).uniform_(0.7, 1.3))
        else:
            p.mul_(4)

def ids(text):
    specials = {"<|endoftext|>": 256, "<|im_start|>": 257, "<|im_end|>": 258}
    out = []
    while text:
        for token, i in specials.items():
            if text.startswith(token):
                out.append(i)
                text = text[len(token):]
                break
        else:
            out.extend(text[0].encode("utf-8"))
            text = text[1:]
    return out

@torch.no_grad()
def last(tokens):
    return model(input_ids=torch.tensor([tokens]), use_cache=False).last_hidden_state[0, -1].float()

def prompt(query, document, instruction):
    return ('<|im_start|>system\nJudge whether the Document meets the requirements based on '
            'the Query and the Instruct provided. Note that the answer can only be "yes" '
            'or "no".<|im_end|>\n<|im_start|>user\n<Instruct>: ' + instruction +
            '\n<Query>: ' + query + '\n<Document>: ' + document +
            '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')

weights = {name: {"shape": list(p.shape), "bf16": p.detach().view(torch.uint16).flatten().tolist()}
           for name, p in model.state_dict().items()}
embeddings = []
for text in ["A", "ABCD", "ZC", "Instruct: find\nQuery: A"]:
    h = last(ids(text))
    embeddings.append({"text": text, "tokens": ids(text),
                       "embedding": torch.nn.functional.normalize(h, dim=0).tolist()})
reranks = []
for instruction in ["Given a web search query, retrieve relevant passages that answer the query", "Find a match"]:
    for document in ["A", "ABCD", "ZC"]:
        text = prompt("Q", document, instruction)
        h = last(ids(text))
        logits = model.embed_tokens.weight[[2, 7]].float() @ h
        reranks.append({"query": "Q", "document": document, "instruction": instruction,
                        "prompt": text, "tokens": ids(text), "score": logits.softmax(-1)[1].item()})
result = {"torch": torch.__version__, "transformers": transformers.__version__,
          "config": config.to_dict(), "weights": weights, "embeddings": embeddings, "reranks": reranks}
target = Path(__file__).resolve().parent.parent / "data/golden/qwen3_retrieval.json"
target.write_text(json.dumps(result, separators=(",", ":")) + "\n")
print(target)
