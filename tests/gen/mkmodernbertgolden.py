"""mkmodernbertgolden.py CKPTDIR OUT.json -- the goldens for tests/modernbert_e2e_test.cpp:
transformers' own ModernBERT on a tiny checkpoint the test writes, on the CPU in float32.

CKPTDIR is a directory the test keeps: run `RAD_E2E_KEEP=1 build/tests/modernbert_e2e_test` and
pass a directory it prints. The mode follows config.json's `architectures`: for a ModernBertModel
each row is the final hidden state pooled as `classifier_pooling` says (mean, or cls) and
L2-normalised, as /v1/embeddings returns it; for a ModernBertForSequenceClassification each row is
the raw logits. The golden records the FNV-1a hash of model.safetensors (the test refuses a golden
made from other weights), the transformers version and each input's token ids. The last input is a
pair, <bos> a <eos> b <eos>, as a cross-encoder reads one."""
import json
import os
import sys

import torch
import transformers

ckpt_dir, out = sys.argv[1], sys.argv[2]
cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
classify = "ForSequenceClassification" in cfg["architectures"][0]
BOS, EOS = cfg["bos_token_id"], cfg["eos_token_id"]


def fnv(path):
    h = 0xcbf29ce484222325
    with open(path, "rb") as f:
        for b in f.read():
            h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def seq(text):
    return [BOS] + list(text.encode()) + [EOS]


QUERY, DOC = "late parcel", "The parcel arrived two weeks late."
INPUTS = [seq("refund"), seq(DOC), seq("crushed box, intact vase; " * 3),
          seq(QUERY) + list(DOC.encode()) + [EOS]]

torch.set_grad_enabled(False)
cls = transformers.ModernBertForSequenceClassification if classify else transformers.ModernBertModel
model = cls.from_pretrained(ckpt_dir, dtype=torch.float32).eval()
# The same weights with every layer attending globally: the golden must tell the two apart by more
# than the test's tolerance, or a plugin that ignored the sliding window would pass.
full = cls(transformers.ModernBertConfig.from_pretrained(
    ckpt_dir, layer_types=["full_attention"] * cfg["num_hidden_layers"], global_attn_every_n_layers=1)).eval()
full.load_state_dict(model.state_dict())


def row(m, ids):
    x = torch.tensor([ids])
    if classify:
        return m(input_ids=x).logits[0]
    h = m(input_ids=x).last_hidden_state[0]
    v = h[0] if cfg["classifier_pooling"] == "cls" else h.mean(0)
    return v / v.norm()


rows = [row(model, ids) for ids in INPUTS]
window = max(float((a - row(full, ids)).abs().max()) for a, ids in zip(rows, INPUTS))
assert window > 0.05, f"sliding and global attention differ by only {window}: lengthen the inputs"
golden = {"weights_fnv": "%016x" % fnv(os.path.join(ckpt_dir, "model.safetensors")),
          "transformers": transformers.__version__, "mode": "classify" if classify else "embed",
          "pair": {"query": QUERY, "document": DOC}, "window_sensitivity": window,
          "inputs": INPUTS, "rows": [r.tolist() for r in rows]}
with open(out, "w") as f:
    json.dump(golden, f, indent=1)
print(golden["mode"], len(rows), "rows of", len(rows[0]), "| window sensitivity %.3f" % window)
