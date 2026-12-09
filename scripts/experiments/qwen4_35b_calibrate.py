#!/usr/bin/env python3
"""Collect BF16 RADGRAM2 inputs for Qwen4-35B-A3B's IQR-V4 recipe."""

import argparse
from collections import Counter, defaultdict
import copy
import json
import os
from pathlib import Path
import random
import struct
import tempfile

import pyarrow.parquet as pq
from safetensors import safe_open
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen4MoeForConditionalGeneration
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask


def calibration_ids(tokenizer, corpus, sequences, length, seed):
    documents = pq.read_table(corpus, columns=["messages"]).to_pylist()
    random.Random(seed).shuffle(documents)
    samples = []
    for document in documents:
        ids = tokenizer.apply_chat_template(
            document["messages"], tokenize=True, add_generation_prompt=False, return_dict=False
        )
        if len(ids) >= length:
            samples.append(ids[:length])
        if len(samples) == sequences:
            return samples
    raise ValueError(f"Only {len(samples)} chat documents contain {length} tokens")


def load_draft(checkpoint, trunk):
    # Transformers loads the trunk and ignores the separately named MTP weights.
    donor = trunk.config.layer_types.index("indexed_attention")
    draft = copy.deepcopy(trunk.layers[donor])
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for shard in sorted({file for name, file in index.items() if name.startswith("mtp.")}):
        with safe_open(checkpoint / shard, framework="pt", device="cpu") as file:
            for name in file.keys():
                if name.startswith("mtp."):
                    tensors[name] = file.get_tensor(name)
    prefix = "mtp.layers.0."
    draft.load_state_dict({k[len(prefix):]: v for k, v in tensors.items() if k.startswith(prefix)}, strict=True)
    return draft, tensors


def draft_input(hidden, embedding, tensors, config):
    def normalize(x, weight):
        xf = x.float()
        return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + config.rms_norm_eps)
                * (1 + weight.float())).to(x.dtype)

    width = config.hidden_size
    hidden = hidden.unflatten(-1, (config.hc_count, width))
    hidden = normalize(hidden, tensors["mtp.pre_fc_norm_hidden.weight"].view(config.hc_count, width))
    embedding = normalize(embedding, tensors["mtp.pre_fc_norm_embedding.weight"])
    h = F.linear(hidden.float(), tensors["mtp.fc_hidden.weight"].float())
    e = F.linear(embedding.float(), tensors["mtp.fc_embedding.weight"].float())
    return (h + e.unsqueeze(-2)).flatten(-2).bfloat16()

def collect_on_gpu(trunk, draft, draft_tensors, samples, batch_size):
    """Keep the corpus residuals on the card and move each BF16 decoder layer there once."""
    device = torch.device("cuda:0")
    cfg = trunk.config
    trunk.rotary_emb.to(device)
    batches = []
    for start in range(0, len(samples), batch_size):
        ids = torch.tensor(samples[start:start + batch_size])
        embedding = trunk.embed_tokens(ids).to(device)
        ids = ids.to(device)
        pos = torch.arange(ids.size(1), device=device).view(1, 1, -1).expand(3, len(ids), -1)
        recurrent = create_recurrent_attention_mask(config=cfg, inputs_embeds=embedding,
                                                    attention_mask=None, cache=None)
        ple_ids = ids
        if recurrent is not None:
            eos = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else cfg.eos_token_id
            ple_ids = torch.where(recurrent.bool(), ids, eos)
        kwargs = dict(position_embeddings=trunk.rotary_emb(embedding, pos),
                      attention_mask=create_compression_mask(cfg, embedding, None),
                      conv_mask=recurrent, ple_input_ids=ple_ids, cache=None)
        batches.append([embedding.repeat(1, 1, cfg.hc_count), kwargs, embedding[:, 1:]])

    for index, layer in enumerate(trunk.layers):
        # Qwen's PLE already gathers on the embedding weight's own device. Keep that
        # table in RAM while its projections and the rest of this layer move to the card.
        ple = layer.ple.ple_embedding if layer.ple is not None else None
        if ple is not None:
            table = ple.ngram_embedding
            ple.ngram_embedding = None
        try:
            layer.to(device)
        finally:
            if ple is not None:
                ple.ngram_embedding = table
        for batch in batches:
            batch[0] = layer(batch[0], **batch[1])
        layer.cpu()
        print("Calibrated trunk layer", index, flush=True)

    entry_weights = {name: tensor.to(device) for name, tensor in draft_tensors.items()
                     if name.startswith(("mtp.fc_", "mtp.pre_fc_"))}
    draft.to(device)
    for hidden, _, embedding in batches:
        entry = draft_input(hidden[:, :-1], embedding, entry_weights, cfg)
        pos = torch.arange(1, embedding.size(1) + 1, device=device)
        pos = pos.view(1, 1, -1).expand(3, len(embedding), -1)
        draft(entry, position_embeddings=trunk.rotary_emb(embedding, pos),
              attention_mask=create_compression_mask(cfg, embedding, None), cache=None)
    print("Calibrated MTP layer", flush=True)



class DownInputs(torch.overrides.TorchFunctionMode):
    """Observe down_proj expert views inside Transformers' eager expert loop."""

    def __init__(self, weight, rows):
        self.base = weight.data_ptr()
        self.stride = weight.stride(0) * weight.element_size()
        self.count = weight.size(0)
        self.rows = rows

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.linear and len(args) >= 2:
            offset = args[1].data_ptr() - self.base
            expert, remainder = divmod(offset, self.stride)
            if not remainder and 0 <= expert < self.count:
                self.rows[expert].append(args[0].detach())
        return func(*args, **(kwargs or {}))


def save_gram(directory, stem, gram, rows):
    if not rows or not torch.isfinite(gram).all() or gram.trace().item() <= 0:
        raise ValueError(f"Invalid Gram for {stem}, {rows} rows")
    with (directory / f"gram.r0.{stem}.bin").open("wb") as file:
        file.write(struct.pack("<8sIIQII", b"RADGRAM2", gram.size(0), 0, rows, 0, 0))
        gram.cpu().contiguous().numpy().tofile(file)


@torch.inference_mode()
def collect(args):
    checkpoint, output = args.checkpoint.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / "bf16-grams"
    if target.exists():
        raise FileExistsError(f"Choose a new output directory. {target} already exists")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    tok = AutoTokenizer.from_pretrained(checkpoint / "tokenizer-compat", local_files_only=True)
    samples = calibration_ids(tok, args.corpus, args.sequences, args.length, args.seed)
    (output / "calibration-input-ids.json").write_text(json.dumps(samples))
    print("Loading the BF16 checkpoint on CPU", flush=True)
    model, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        checkpoint, dtype=torch.bfloat16, local_files_only=True, attn_implementation="eager",
        experts_implementation="eager", output_loading_info=True
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs", "conversion_errors"):
        if info.get(key):
            raise ValueError(f"Checkpoint load {key}: {str(info[key])[:1000]}")
    model.eval()
    trunk = model.model.language_model
    cfg = trunk.config
    draft_index = len(trunk.layers)
    held = tok("The capital of France is", return_tensors="pt").input_ids
    logits = model(input_ids=held, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    if not logits.isfinite().all():
        raise ValueError("Non-finite reference logits")
    logits.numpy().tofile(output / "hf-bf16-logits.f32")
    ref = {"ids": held[0].tolist(), "top_ids": logits.topk(10).indices.tolist(),
           "top_values": logits.topk(10).values.tolist()}
    (output / "hf-bf16-reference.json").write_text(json.dumps(ref, indent=2))
    print("Reference top token", ref["top_ids"][0], flush=True)

    draft, draft_tensors = load_draft(checkpoint, trunk)
    blocks = [*trunk.layers, draft]
    grams = {}
    counts = Counter()
    expert_inputs = [defaultdict(list) for _ in blocks]

    def accumulate(name, x):
        x = x.reshape(-1, x.shape[-1]).float()
        if name not in grams:
            grams[name] = x.new_zeros((x.size(1), x.size(1)))
        grams[name].addmm_(x.T, x)
        counts[name] += len(x)

    def tap(module, name):
        module.register_forward_pre_hook(lambda _, inputs: accumulate(name, inputs[0]))

    def tap_experts(module, layer):
        forward = module.forward
        def run(hidden, indices, weights):
            accumulate(f"blk.{layer}.ffn_gate_up_exps", hidden)
            with DownInputs(module.down_proj, expert_inputs[layer]):
                return forward(hidden, indices, weights)
        module.forward = run

    for layer, block in enumerate(blocks):
        stem = f"blk.{layer}."
        if hasattr(block, "self_attn"):
            tap(block.self_attn.q_proj, stem + "attn_qg")
            if layer == draft_index:
                tap(block.self_attn.o_proj, stem + "attn_output")
        else:
            tap(block.linear_attn.in_proj_qkv, stem + "ssm_inz")
        tap_experts(block.mlp.experts, layer)

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("GPU calibration requested with no visible GPU")
        collect_on_gpu(trunk, draft, draft_tensors, samples, args.batch_size)
    else:
        wide = []
        trunk.hyper_connection_mixer.register_forward_pre_hook(lambda _, inputs: wide.append(inputs[0]))
        for start in range(0, len(samples), args.batch_size):
            ids = torch.tensor(samples[start:start + args.batch_size])
            trunk(input_ids=ids, use_cache=False)
            # x[t] is the uncollapsed trunk residual. The teacher gives the MTP block token t+1.
            embedding = trunk.embed_tokens(ids[:, 1:])
            entry = draft_input(wide.pop()[:, :-1], embedding, draft_tensors, cfg)
            pos = torch.arange(1, ids.size(1)).view(1, 1, -1).expand(3, len(ids), -1)
            draft(entry, position_embeddings=trunk.rotary_emb(embedding, pos),
                  attention_mask=create_compression_mask(cfg, embedding, None), cache=None)
            print("Calibrated tokens", (start + len(ids)) * args.length, flush=True)

    # Publish Grams together after verifying the routed-row count of every layer.
    gram_dir = Path(tempfile.mkdtemp(prefix="bf16-grams-", dir=output))
    for name, gram in grams.items():
        multiplicity = cfg.num_experts_per_tok if name.endswith(".ffn_gate_up_exps") else 1
        save_gram(gram_dir, name, gram * multiplicity, counts[name] * multiplicity)
    draft_stem = f"blk.{draft_index}."
    for name in ("attn_k", "attn_v"):
        os.link(gram_dir / f"gram.r0.{draft_stem}attn_qg.bin", gram_dir / f"gram.r0.{draft_stem}{name}.bin")
    shared = draft_stem + "ffn_gate_up_exps"
    save_gram(gram_dir, draft_stem + "ffn_gate_up_shexp", grams[shared], counts[shared])
    energies = {}
    own = 0
    for layer, experts in enumerate(expert_inputs):
        stem = f"blk.{layer}.ffn_down_exps"
        pooled = torch.zeros((cfg.moe_intermediate_size, cfg.moe_intermediate_size))
        energies[layer] = []
        total = 0
        for expert in sorted(experts):
            x = torch.cat(experts.pop(expert)).float()
            gram = x.T @ x
            pooled += gram.cpu()
            energies[layer].append((expert, len(x), gram.trace().item()))
            total += len(x)
            if len(x) >= 4 * cfg.moe_intermediate_size:
                save_gram(gram_dir, f"{stem}.{expert}", gram, len(x))
                own += 1
        expected = cfg.num_experts_per_tok * counts[f"blk.{layer}.ffn_gate_up_exps"]
        if total != expected:
            raise ValueError(f"{stem}: captured {total} of {expected} routed rows")
        save_gram(gram_dir, stem, pooled, total)
    (gram_dir / "expert-energy.json").write_text(json.dumps(energies))
    manifest = {"tokens": sum(map(len, samples)), "sequences": len(samples), "layers": len(blocks),
                "individual_down_grams": own, "seed": args.seed, "device": args.device, "reference": ref}
    (gram_dir / "complete.json").write_text(json.dumps(manifest, indent=2))
    gram_dir.rename(target)
    print(target, manifest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("corpus", type=Path, help="Parquet file with a chat messages column")
    parser.add_argument("output", type=Path)
    parser.add_argument("--sequences", type=int, default=32)
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="cuda streams one layer at a time on visible GPU 0 and keeps the PLE table in RAM")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--seed", type=int, default=3540)
    args = parser.parse_args()
    if min(args.sequences, args.batch_size, args.threads) < 1 or args.length < 2:
        parser.error("sequences, batch-size, threads must be positive, length must be at least two")
    collect(args)
