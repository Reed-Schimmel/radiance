"""mkreadoutgolden.py PLAIN_DIR MIDLOOP_DIR OUT.json -- the golden for tests/readout_decision_test.cpp:
GLiDE's own code over transformers' forward pass of the tiny qwen35 the test writes, in float32, on
the request in this file.

GLIDE_DIR is a GLiDE release with glide/recurrent.py (fastino/GLiDE-9B or -27B): its glide/model.py
builds the network (Qwen3_5TextModel with the full-attention layers reading the whole prompt, the
255-row readout at the last token), glide/recurrent.py the recurrent depth and glide/prompt.py each
question's prompt; Glide.decide_batch answers. Only the tokenizer is this file's: the tiny byte
tokenizer, with the chat template's render that GLiDE's Prompter asks of it (its tokenizer's
template at enable_thinking, reasoning_effort medium, as core/server/readout.cpp writes it).

PLAIN_DIR and MIDLOOP_DIR are the tiny releases as the test keeps them: run `RAD_E2E_KEEP=1
build/tests/readout_decision_test` and pass the two directories it prints. The golden records the
FNV-1a hashes of model.safetensors and readout.safetensors (the test refuses a golden made from
other weights), the request, and each question's answer."""
import json, os, re, sys
from types import SimpleNamespace
import torch
from safetensors.torch import load_file

plain_dir, midloop_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
# transformers routes Qwen3.5's delta net and causal convolution to fla's Triton kernels wherever
# those packages import; the golden is the reference PyTorch path on the CPU.
sys.modules["fla"] = None
sys.modules["causal_conv1d"] = None
sys.path.insert(0, os.environ["GLIDE_DIR"])
from glide.model import Glide, _Network  # noqa: E402

REQUEST = {
    "state": {"customer": "Ana", "message": "My parcel arrived two weeks late and the box was crushed. "
                                            "I would like a partial refund for the delay.",
              "channel": "email"},
    "questions": {
        "refund": {"type": "noul", "instructions": "Does the customer ask for money back?"},
        "team": {"type": "choice", "instructions": "Which team should take this?",
                 "criteria": {"shipping": "Delivery delays and damage in transit", "billing": "Charges and refunds",
                              "product": None, "sales": ""}},
        "tone": {"type": "score", "instructions": {"task": "rate the tone", "scale": "calm to angry"},
                 "criteria": {"0": "Calm", "1": "Mildly annoyed", "2": "Angry"}},
    },
}

SPECIAL = {"<|endoftext|>": 256, "<|im_start|>": 257, "<|im_end|>": 258}


class ByteTokenizer:
    """The tiny tokenizer: one byte one id, the three specials as added tokens; its chat template's
    render is GLiDE's tokenizer's at enable_thinking, reasoning_effort medium."""
    pad_token_id = 256

    def _ids(self, text):
        ids = []
        for piece in re.split(r"(<\|endoftext\|>|<\|im_start\|>|<\|im_end\|>)", text):
            ids.extend([SPECIAL[piece]] if piece in SPECIAL else piece.encode("utf-8"))
        return ids

    def __call__(self, texts, add_special_tokens=False):
        return {"input_ids": [self._ids(t) for t in texts] if isinstance(texts, list) else self._ids(texts)}

    def apply_chat_template(self, messages, add_generation_prompt, tokenize, enable_thinking, reasoning_effort):
        assert len(messages) == 1 and messages[0]["role"] == "user" and add_generation_prompt and not tokenize
        return "<|im_start|>user\n" + messages[0]["content"] + "<|im_end|>\n<|im_start|>assistant\n<think>\n"

    def get_vocab(self):
        return {}


def fnv(path):
    h = 0xcbf29ce484222325
    for b in open(path, "rb").read():
        h = ((h ^ b) * 0x100000001b3) & (2**64 - 1)
    return h


def golden(ckpt_dir):
    from transformers import Qwen3_5TextConfig
    cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    c = {k: v for k, v in cfg.items() if k not in ("architectures", "model_type")}
    text_config = Qwen3_5TextConfig(**c)
    text_config._attn_implementation = "sdpa"
    config = json.load(open(os.path.join(ckpt_dir, "decision_config.json")))
    net = _Network(text_config, None, config.get("midloop"))
    sd = {k.replace("model.language_model.", ""): v.float()
          for k, v in load_file(os.path.join(ckpt_dir, "model.safetensors")).items() if k.startswith("model.")}
    missing, unexpected = net.backbone.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise SystemExit(f"backbone: missing {missing}, unexpected {unexpected}")
    net.readout.weight.data.copy_(load_file(os.path.join(ckpt_dir, "readout.safetensors"))["weight"].float())
    net = net.float().eval()
    tok = ByteTokenizer()
    m = Glide(net, tok, config, device="cpu")
    entries, _ = m._prepare(REQUEST)
    r = m.decide_batch([REQUEST])[0]
    return {"weights_fnv": "%016x" % fnv(os.path.join(ckpt_dir, "model.safetensors")),
            "readout_fnv": "%016x" % fnv(os.path.join(ckpt_dir, "readout.safetensors")),
            "request": REQUEST, "input_tokens": r["usage"]["input_tokens"],
            "keys": {qk: keys for qk, _, keys, _ in entries}, "answers": r["answers"]}


with torch.no_grad():
    gold = {"plain": golden(plain_dir), "midloop": golden(midloop_dir)}
json.dump(gold, open(out, "w"), indent=1)
print(f"{out}: plain {gold['plain']['input_tokens']} tokens, midloop {gold['midloop']['input_tokens']} tokens")
