#!/usr/bin/env python3
"""Build a hybrid ERNIE-5.5-Flash checkpoint directory: BF16 trunk weights from the BF16 release
paired with symlinked MXFP4 routed expert shards (and config/tokenizer) from the official release.

Usage:
    python3 scripts/ernie55_iq8r_hybrid.py <official_mxfp4_dir> <bf16_dir> <out_hybrid_dir>
"""
import argparse
import collections
import json
import os
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("official_dir", help="Official ERNIE-5.5-Flash-Preview (MXFP4 + FP8) checkpoint dir")
    ap.add_argument("bf16_dir", help="ERNIE-5.5-Flash-Preview-BF16 master checkpoint dir")
    ap.add_argument("out_dir", help="Output hybrid checkpoint directory")
    args = ap.parse_args()

    off = os.path.abspath(args.official_dir)
    bf = os.path.abspath(args.bf16_dir)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(off, "model.safetensors.index.json")) as f:
        oi = json.load(f)
    with open(os.path.join(bf, "model.safetensors.index.json")) as f:
        bi = json.load(f)

    wm = oi["weight_map"]
    trunk = []
    for k in wm:
        if "experts." in k:
            continue
        if k.endswith(".weight_scale_inv"):
            trunk.append(k[:-len("_scale_inv")])
        elif k.endswith("linear_o_group_proj_scale_inv"):
            trunk.append(k[:-len("_scale_inv")])
    trunk = sorted(set(trunk))
    print(f"trunk linears: {len(trunk)} ({trunk[:2]} .. {trunk[-2:]})")

    missing = [k for k in trunk if k not in bi["weight_map"]]
    if missing:
        raise SystemExit(f"missing {len(missing)} trunk tensors in {bf}: {missing[:5]}")

    by_shard = collections.defaultdict(list)
    for k in trunk:
        by_shard[bi["weight_map"][k]].append(k)

    out = {}
    for fname, keys in by_shard.items():
        with safe_open(os.path.join(bf, fname), "pt") as fh:
            for k in keys:
                out[k] = fh.get_tensor(k).contiguous()
    total_gb = sum(t.numel() * 2 for t in out.values()) / 1e9
    print(f"writing {len(out)} bf16 trunk tensors ({total_gb:.2f} GB)")
    save_file(out, os.path.join(out_dir, "model-trunk-bf16.safetensors"), metadata={"format": "pt"})

    new_wm = dict(wm)
    for k in trunk:
        new_wm[k] = "model-trunk-bf16.safetensors"
        new_wm.pop(k + "_scale_inv", None)
        if k.endswith(".weight"):
            new_wm.pop(k.replace(".weight", ".weight_scale_inv"), None)
    idx = {"metadata": oi.get("metadata", {}), "weight_map": new_wm}
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump(idx, f)

    for entry in sorted(os.listdir(off)):
        if entry == "model.safetensors.index.json" or entry.endswith(".ok") or entry.startswith(".") or entry == "__pycache__":
            continue
        dst = os.path.join(out_dir, entry)
        if not os.path.exists(dst):
            os.symlink(os.path.join(off, entry), dst)
    print(f"done: {out_dir} ({len(new_wm)} weight_map entries)")


if __name__ == "__main__":
    main()
