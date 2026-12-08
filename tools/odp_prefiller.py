#!/usr/bin/env python3
"""odp_prefiller.py -- merge an ISTA-DASLab NVFP4 ODP prefiller into a Qwen3.8-27B HF checkpoint.

    odp_prefiller.py BASE_HF_DIR ODP_GGUF_DIR DST [--variant IQ2_XXS] [--shards 8]
    odp_prefiller.py --self-test

BASE_HF_DIR is a Hugging Face BF16 checkpoint directory (e.g. Qwen/Qwen3.8-27B) with
model.safetensors.index.json. ODP_GGUF_DIR holds the 64-part GGUF prefiller blocks from
ISTA-DASLab/Qwen3.8-27B-NVFP4-prefiller (e.g. Qwen3.8-27B-ODP-IQ2_XXS-00001-of-00064.gguf).

DST becomes a valid HF safetensors directory with every transformer linear projection replaced
by the dequantized BF16 NVFP4 prefiller weights; every other file (embeddings, norms, conv1d,
A_log, dt_bias, in_proj_a/b, lm_head, vision tower, tokenizer, config) is hard-linked/symlinked
from BASE_HF_DIR without copying. Pass DST to rad-convert with an IQ8R recipe (e.g.
data/recipes/q38-27b-iq8r-rtn.recipe) to build a fast native-WMMA prefill .rad container for
--handoff-mixed-quant disaggregated serving (2x R9700 prefill -> 2x MI60 low-bit decode).

NVFP4 dequantization matches IST-DASLab/disaggregated-llama.cpp (ggml-quants.c:dequantize_row_nvfp4
and ggml-impl.h:ggml_ue4m3_to_fp32) bit-for-bit, then multiplies by odp.scale.<proj> and rounds
to BF16 (round-to-nearest-even). Pure numpy; no PyTorch required.
"""
import argparse
import errno
import glob
import json
import os
import re
import struct
import tempfile

import numpy as np

# ggml-common.h: kvalues_fp4 / kvalues_mxfp4 (= 2 * E2M1_float)
KVALUES_FP4 = np.array(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32
)

QK_NVFP4 = 64
QK_NVFP4_SUB = 16
N_SUB = QK_NVFP4 // QK_NVFP4_SUB
BLOCK_NVFP4_BYTES = N_SUB + QK_NVFP4 // 2  # 4 + 32 = 36 bytes per 64 elements

GGML_TYPE_BF16 = 30
GGML_TYPE_NVFP4 = 40

# Build exact 256-entry LUT for ggml_ue4m3_to_fp32 (returns value * 0.5 to match KVALUES_FP4).
def _build_ue4m3_lut():
    lut = np.zeros(256, dtype=np.float32)
    for x in range(256):
        m = x & 0x7F
        if m == 0 or m == 0x7F:
            lut[x] = 0.0
            continue
        exp = (m >> 3) & 0xF
        man = m & 0x7
        if exp == 0:
            raw = float(man) * (2.0 ** -9)
        else:
            raw = (1.0 + float(man) / 8.0) * (2.0 ** (exp - 7))
        lut[x] = np.float32(raw * 0.5)
    return lut


UE4M3_LUT = _build_ue4m3_lut()


def fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round float32 array to BF16 (uint16) using IEEE round-to-nearest-even."""
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    # Handle NaN preservation and round-to-nearest-even for finite/inf values
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    out = np.where(is_nan, (u32 >> np.uint32(16)) | np.uint32(0x0040), (u32 + rounding_bias) >> np.uint32(16))
    return out.astype(np.uint16)


def dequantize_nvfp4(raw: np.ndarray, shape_nk, global_scale: float) -> np.ndarray:
    """Dequantize raw uint8 bytes of GGML_TYPE_NVFP4 tensor shaped (N, K) into float32 (N, K)."""
    n, k = shape_nk
    if k % QK_NVFP4 != 0:
        raise ValueError(f"K={k} is not a multiple of QK_NVFP4={QK_NVFP4}")
    nb = k // QK_NVFP4
    expected = n * nb * BLOCK_NVFP4_BYTES
    if raw.size != expected:
        raise ValueError(f"NVFP4 byte size mismatch: got {raw.size}, expected {expected} for {(n, k)}")

    blocks = raw.reshape(n, nb, BLOCK_NVFP4_BYTES)
    scales = UE4M3_LUT[blocks[:, :, :N_SUB]]  # (n, nb, 4)
    qs = blocks[:, :, N_SUB:].reshape(n, nb, N_SUB, QK_NVFP4_SUB // 2)  # (n, nb, 4, 8)

    lo = KVALUES_FP4[qs & 0x0F]  # (n, nb, 4, 8) -> positions 0..7
    hi = KVALUES_FP4[qs >> 4]    # (n, nb, 4, 8) -> positions 8..15

    out = np.empty((n, nb, N_SUB, QK_NVFP4_SUB), dtype=np.float32)
    s = scales[:, :, :, None]
    out[:, :, :, :QK_NVFP4_SUB // 2] = lo * s
    out[:, :, :, QK_NVFP4_SUB // 2:] = hi * s
    out = out.reshape(n, k)
    if global_scale != 1.0:
        out *= np.float32(global_scale)
    return out


# ------------------------------------------------------------------ GGUF v3 reader (minimal)

MAX_GGUF_STR_LEN = 1 << 20
MAX_GGUF_ARRAY_LEN = 1 << 20
MAX_GGUF_KV = 1 << 16
MAX_GGUF_TENSORS = 1 << 16
MAX_GGUF_DIMS = 4
MAX_GGUF_ALIGN = 1 << 20
MAX_GGUF_DEPTH = 8


def _read_exact(f, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"unexpected EOF in GGUF header (wanted {n} bytes, got {len(buf)})")
    return buf


def _read_str_f(f) -> str:
    length = struct.unpack("<Q", _read_exact(f, 8))[0]
    if length > MAX_GGUF_STR_LEN:
        raise ValueError(f"GGUF string length {length} exceeds limit {MAX_GGUF_STR_LEN}")
    return _read_exact(f, length).decode("utf-8")


def _read_gguf_val_f(f, vtype: int, depth: int = 0):
    if depth > MAX_GGUF_DEPTH:
        raise ValueError(f"GGUF nested array depth exceeds limit {MAX_GGUF_DEPTH}")
    fmt_map = {
        0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
        4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
        10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
    }
    if vtype in fmt_map:
        fmt, sz = fmt_map[vtype]
        return struct.unpack(fmt, _read_exact(f, sz))[0]
    if vtype == 8:
        return _read_str_f(f)
    if vtype == 9:
        et, cnt = struct.unpack("<IQ", _read_exact(f, 12))
        if cnt > MAX_GGUF_ARRAY_LEN:
            raise ValueError(f"GGUF array length {cnt} exceeds limit {MAX_GGUF_ARRAY_LEN}")
        return [_read_gguf_val_f(f, et, depth + 1) for _ in range(cnt)]
    raise ValueError(f"unsupported GGUF value type {vtype}")


def read_odp_gguf_header(path: str):
    """Parse a GGUF v2/v3 header -> (kv_dict, tensors_list, data_base_offset)."""
    with open(path, "rb") as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", _read_exact(f, 24))
        if magic != b"GGUF" or ver not in (2, 3):
            raise ValueError(f"{path}: not a GGUF v2/v3 file (magic={magic!r}, ver={ver})")
        if n_kv > MAX_GGUF_KV:
            raise ValueError(f"{path}: GGUF kv count {n_kv} exceeds limit {MAX_GGUF_KV}")
        if n_tensors > MAX_GGUF_TENSORS:
            raise ValueError(f"{path}: GGUF tensor count {n_tensors} exceeds limit {MAX_GGUF_TENSORS}")
        kv = {}
        for _ in range(n_kv):
            k = _read_str_f(f)
            vt = struct.unpack("<I", _read_exact(f, 4))[0]
            kv[k] = _read_gguf_val_f(f, vt)
        tensors = []
        for _ in range(n_tensors):
            name = _read_str_f(f)
            nd = struct.unpack("<I", _read_exact(f, 4))[0]
            if nd > MAX_GGUF_DIMS:
                raise ValueError(f"{path}: tensor '{name}' rank {nd} exceeds limit {MAX_GGUF_DIMS}")
            dims = struct.unpack(f"<{nd}Q", _read_exact(f, 8 * nd))  # GGML order: (ne0=K, ne1=N)
            ttype, toff = struct.unpack("<IQ", _read_exact(f, 12))
            tensors.append({"name": name, "dims": dims, "type": ttype, "offset": toff})
        off = f.tell()
    raw_align = kv.get("general.alignment", 32)
    if isinstance(raw_align, bool) or not isinstance(raw_align, int):
        raise ValueError(f"{path}: invalid general.alignment {raw_align!r}")
    align = raw_align
    if align < 1 or align > MAX_GGUF_ALIGN or (align & (align - 1)) != 0:
        raise ValueError(f"{path}: general.alignment {align} must be a power of 2 in [1, {MAX_GGUF_ALIGN}]")
    data_base = (off + align - 1) // align * align
    return kv, tensors, data_base


def st_write(path: str, tensors):
    """Write safetensors file: tensors is [(name, np.ndarray, dtype_str)]."""
    hdr, off = {}, 0
    for name, arr, dt in tensors:
        hdr[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + arr.nbytes]}
        off += arr.nbytes
    h = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for _, arr, _ in tensors:
            f.write(np.ascontiguousarray(arr).tobytes())


def detect_layer_prefix(weight_map: dict) -> str:
    for k in weight_map:
        for cand in ("model.language_model.layers", "model.layers"):
            if k.startswith(cand + ".0."):
                return cand
    raise SystemExit("odp_prefiller.py: could not detect layer prefix in model.safetensors.index.json")


def read_gdn_head_geom(base_dir: str):
    """Return (n_k, n_v, d_k, d_v) from config.json (top-level or text_config), or None."""
    cfg_path = os.path.join(base_dir, "config.json")
    if not os.path.isfile(cfg_path):
        return None
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    tc = cfg.get("text_config", cfg)
    keys = ("linear_num_key_heads", "linear_num_value_heads",
            "linear_key_head_dim", "linear_value_head_dim")
    if all(k in tc for k in keys):
        return tuple(int(tc[k]) for k in keys)
    return None


def unpermute_gdn_weight(w: np.ndarray, proj: str, gdn_geom) -> np.ndarray:
    """Undo llama.cpp GGUF GDN V-head grouping (v_per_k, n_k, d_v) -> HF (n_k, v_per_k, d_v)."""
    if gdn_geom is None:
        return w
    n_k, n_v, d_k, d_v = gdn_geom
    if n_k <= 0 or n_v <= n_k or (n_v % n_k) != 0:
        return w
    v_per_k = n_v // n_k
    v_dim = n_v * d_v
    qk_dim = 2 * n_k * d_k
    if proj == "q" and w.shape[0] == qk_dim + v_dim:
        out = w.copy()
        v = w[qk_dim:].reshape(v_per_k, n_k, d_v, w.shape[1])
        out[qk_dim:] = v.transpose(1, 0, 2, 3).reshape(v_dim, w.shape[1])
        return out
    if proj == "z" and w.shape[0] == v_dim:
        return w.reshape(v_per_k, n_k, d_v, w.shape[1]).transpose(1, 0, 2, 3).reshape(v_dim, w.shape[1])
    if proj == "out" and w.shape[1] == v_dim:
        return w.reshape(w.shape[0], v_per_k, n_k, d_v).transpose(0, 2, 1, 3).reshape(w.shape[0], v_dim)
    return w


def odp_hf_name(prefix: str, layer: int, kind: int, proj: str):
    """Map ODP projection name to Hugging Face Qwen3.8-27B weight tensor name, or None if skipped."""
    if kind == 0:  # Gated DeltaNet linear attention layer
        table = {
            "q":    "linear_attn.in_proj_qkv.weight",
            "z":    "linear_attn.in_proj_z.weight",
            "out":  "linear_attn.out_proj.weight",
            "gate": "mlp.gate_proj.weight",
            "up":   "mlp.up_proj.weight",
            "down": "mlp.down_proj.weight",
            # ba.weight is frozen BF16 in_proj_a/b shared with the decoder; keep base HF tensors.
            "ba":   None,
        }
    elif kind == 1:  # Full attention layer
        table = {
            "q":    "self_attn.q_proj.weight",
            "k":    "self_attn.k_proj.weight",
            "v":    "self_attn.v_proj.weight",
            "out":  "self_attn.o_proj.weight",
            "gate": "mlp.gate_proj.weight",
            "up":   "mlp.up_proj.weight",
            "down": "mlp.down_proj.weight",
        }
    else:
        raise ValueError(f"unknown odp.kind={kind} on layer {layer}")
    if proj not in table:
        raise ValueError(f"unexpected ODP projection '{proj}' on layer {layer} (kind={kind})")
    leaf = table[proj]
    return None if leaf is None else f"{prefix}.{layer}.{leaf}"


def link_or_symlink(src: str, dst: str):
    try:
        os.link(src, dst)
    except OSError as e:
        if e.errno in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOTSUP):
            os.symlink(os.path.abspath(src), dst)
        else:
            raise


def find_odp_parts(odp_dir: str, variant: str):
    pat = f"*-{variant}-*-of-*.gguf" if variant else "*.gguf"
    files = sorted(glob.glob(os.path.join(odp_dir, pat)))
    if not files:
        raise SystemExit(f"odp_prefiller.py: no GGUF files matching {pat} in {odp_dir}")
    by_layer = {}
    for path in files:
        kv, tensors, base = read_odp_gguf_header(path)
        if kv.get("general.architecture") != "odp":
            continue
        layer = int(kv["odp.layer"])
        if layer in by_layer:
            raise SystemExit(
                f"odp_prefiller.py: multiple ODP variants found for layer {layer}; pass --variant "
                f"(e.g. --variant IQ2_XXS)"
            )
        by_layer[layer] = (path, kv, tensors, base)
    if not by_layer:
        raise SystemExit(f"odp_prefiller.py: no general.architecture=odp GGUF parts in {odp_dir}")
    expected = list(range(len(by_layer)))
    if sorted(by_layer.keys()) != expected:
        raise SystemExit(f"odp_prefiller.py: incomplete layer set ({len(by_layer)} parts)")
    return [by_layer[i] for i in expected]


def convert(base_dir: str, odp_dir: str, dst_dir: str, variant: str, n_shards: int):
    idx_path = os.path.join(base_dir, "model.safetensors.index.json")
    if not os.path.isfile(idx_path):
        raise SystemExit(f"odp_prefiller.py: {idx_path} not found")
    with open(idx_path, "r", encoding="utf-8") as f:
        index = json.load(f)
    weight_map = dict(index["weight_map"])
    prefix = detect_layer_prefix(weight_map)
    gdn_geom = read_gdn_head_geom(base_dir)

    parts = find_odp_parts(odp_dir, variant)
    n_layers = len(parts)
    print(f"odp_prefiller: found {n_layers} ODP layers in {odp_dir} (prefix={prefix}, gdn_geom={gdn_geom})")

    os.makedirs(dst_dir, exist_ok=True)
    if os.listdir(dst_dir):
        raise SystemExit(f"odp_prefiller.py: destination {dst_dir} must be absent or empty")

    # Link all files from base_dir except model.safetensors.index.json (which we rewrite).
    for entry in sorted(os.listdir(base_dir)):
        if entry == "model.safetensors.index.json":
            continue
        src = os.path.join(base_dir, entry)
        dst = os.path.join(dst_dir, entry)
        if os.path.isdir(src):
            os.symlink(os.path.abspath(src), dst)
        else:
            link_or_symlink(src, dst)

    n_shards = max(1, min(n_shards, n_layers))
    layers_per_shard = (n_layers + n_shards - 1) // n_shards
    replaced = 0

    for si in range(n_shards):
        l0 = si * layers_per_shard
        l1 = min(n_layers, l0 + layers_per_shard)
        if l0 >= l1:
            break
        shard_name = f"odp-prefill-{si + 1:05d}-of-{n_shards:05d}.safetensors"
        shard_tensors = []

        for l in range(l0, l1):
            path, kv, tensors, data_base = parts[l]
            kind = int(kv["odp.kind"])
            with open(path, "rb") as f:
                for t in tensors:
                    tname = t["name"]
                    if not tname.endswith(".weight"):
                        continue
                    proj = tname[:-len(".weight")]
                    hf_name = odp_hf_name(prefix, l, kind, proj)
                    if hf_name is None:
                        continue
                    if hf_name not in weight_map:
                        raise SystemExit(
                            f"odp_prefiller.py: mapped tensor '{hf_name}' not found in base index"
                        )
                    if t["type"] != GGML_TYPE_NVFP4:
                        raise SystemExit(
                            f"odp_prefiller.py: expected GGML_TYPE_NVFP4 (40) for {tname} on "
                            f"layer {l}, got {t['type']}"
                        )
                    # GGML dims are (ne0=K, ne1=N); HF safetensors shape is (N, K).
                    if len(t["dims"]) != 2:
                        raise ValueError(f"{path}: expected 2-D tensor for {tname}, got dims={t['dims']}")
                    k_dim, n_dim = int(t["dims"][0]), int(t["dims"][1])
                    if k_dim <= 0 or n_dim <= 0 or k_dim % QK_NVFP4 != 0:
                        raise ValueError(
                            f"{path}: invalid NVFP4 shape {(n_dim, k_dim)} for {tname} "
                            f"(K must be a positive multiple of {QK_NVFP4})"
                        )
                    nbytes = (n_dim * (k_dim // QK_NVFP4)) * BLOCK_NVFP4_BYTES
                    f.seek(data_base + int(t["offset"]))
                    raw = np.frombuffer(_read_exact(f, nbytes), dtype=np.uint8)
                    gscale = float(kv.get(f"odp.scale.{proj}", 1.0))
                    w_f32 = dequantize_nvfp4(raw, (n_dim, k_dim), gscale)
                    if kind == 0:
                        w_f32 = unpermute_gdn_weight(w_f32, proj, gdn_geom)
                    w_bf16 = fp32_to_bf16_u16(w_f32)
                    shard_tensors.append((hf_name, w_bf16, "BF16"))
                    weight_map[hf_name] = shard_name
                    replaced += 1

        st_write(os.path.join(dst_dir, shard_name), shard_tensors)
        print(f"  wrote {shard_name}: layers {l0}..{l1 - 1} ({len(shard_tensors)} tensors)")

    new_index = dict(index)
    new_index["weight_map"] = weight_map
    with open(os.path.join(dst_dir, "model.safetensors.index.json"), "w", encoding="utf-8") as f:
        json.dump(new_index, f, indent=2)
    print(f"odp_prefiller: done -- replaced {replaced} linear weights in {dst_dir}")


# ------------------------------------------------------------------ self-test

def _ref_dequantize_row_nvfp4(raw_bytes: bytes, k: int, global_scale: float):
    """Scalar line-by-line mirror of ggml-quants.c:dequantize_row_nvfp4 for verification."""
    out = np.zeros(k, dtype=np.float32)
    nb = k // QK_NVFP4
    for i in range(nb):
        b_off = i * BLOCK_NVFP4_BYTES
        for s in range(N_SUB):
            d = float(UE4M3_LUT[raw_bytes[b_off + s]])
            for j in range(QK_NVFP4_SUB // 2):
                byte = raw_bytes[b_off + N_SUB + s * (QK_NVFP4_SUB // 2) + j]
                v0 = float(KVALUES_FP4[byte & 0x0F])
                v1 = float(KVALUES_FP4[byte >> 4])
                out[i * QK_NVFP4 + s * QK_NVFP4_SUB + j] = np.float32(v0 * d)
                out[i * QK_NVFP4 + s * QK_NVFP4_SUB + j + QK_NVFP4_SUB // 2] = np.float32(v1 * d)
    return out * np.float32(global_scale)


def _write_test_gguf(path: str, layer: int, kind: int, tensors_spec, kv_scales):
    def pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    kvs = [
        ("general.architecture", 8, "odp"),
        ("odp.layer", 4, layer),
        ("odp.kind", 4, kind),
    ]
    for k, v in kv_scales.items():
        kvs.append((k, 6, float(v)))

    buf = bytearray()
    buf += struct.pack("<4sIQQ", b"GGUF", 3, len(tensors_spec), len(kvs))
    for k, vt, v in kvs:
        buf += pack_str(k) + struct.pack("<I", vt)
        if vt == 8:
            buf += pack_str(v)
        elif vt == 4:
            buf += struct.pack("<I", v)
        elif vt == 6:
            buf += struct.pack("<f", v)

    data_chunks = []
    off = 0
    for name, (k_dim, n_dim), ttype, raw in tensors_spec:
        buf += pack_str(name) + struct.pack("<IQQIQ", 2, k_dim, n_dim, ttype, off)
        data_chunks.append(raw)
        off += len(raw)

    pad = (-len(buf)) % 32
    buf += b"\x00" * pad
    for c in data_chunks:
        buf += c
    with open(path, "wb") as f:
        f.write(buf)


def self_test():
    # 1. UE4M3 edge values
    assert UE4M3_LUT[0] == 0.0
    assert UE4M3_LUT[0x7F] == 0.0
    assert UE4M3_LUT[0x38] == np.float32(0.5)   # exp=7, man=0 -> 1.0 * 0.5
    assert UE4M3_LUT[0x01] == np.float32(2.0 ** -10)  # smallest subnormal * 0.5
    assert UE4M3_LUT[0x7E] == np.float32(224.0)  # 448.0 * 0.5

    # 2. Vectorized dequantize_nvfp4 matches scalar reference bit-for-bit
    rng = np.random.default_rng(42)
    n, k = 7, 128
    raw = rng.integers(0, 256, size=n * (k // QK_NVFP4) * BLOCK_NVFP4_BYTES, dtype=np.uint8)
    gscale = 0.00012345
    got = dequantize_nvfp4(raw, (n, k), gscale)
    for row in range(n):
        row_bytes = raw[row * (k // QK_NVFP4) * BLOCK_NVFP4_BYTES:(row + 1) * (k // QK_NVFP4) * BLOCK_NVFP4_BYTES].tobytes()
        ref = _ref_dequantize_row_nvfp4(row_bytes, k, gscale)
        assert np.array_equal(got[row], ref), f"row {row} mismatch"

    # 3. End-to-end synthetic 2-layer conversion (1 linear layer + 1 full-attn layer)
    with tempfile.TemporaryDirectory() as td:
        base_dir = os.path.join(td, "base")
        odp_dir = os.path.join(td, "odp")
        dst_dir = os.path.join(td, "dst")
        os.makedirs(base_dir)
        os.makedirs(odp_dir)

        prefix = "model.language_model.layers"
        base_tensors = [
            ("model.language_model.embed_tokens.weight", np.zeros((16, 64), dtype=np.uint16), "BF16"),
            (f"{prefix}.0.linear_attn.in_proj_qkv.weight", np.zeros((4, 64), dtype=np.uint16), "BF16"),
            (f"{prefix}.0.linear_attn.in_proj_z.weight", np.zeros((4, 64), dtype=np.uint16), "BF16"),
            (f"{prefix}.0.linear_attn.in_proj_a.weight", np.ones((2, 64), dtype=np.uint16), "BF16"),
            (f"{prefix}.0.linear_attn.out_proj.weight", np.zeros((4, 64), dtype=np.uint16), "BF16"),
            (f"{prefix}.0.mlp.gate_proj.weight", np.zeros((4, 64), dtype=np.uint16), "BF16"),
            (f"{prefix}.0.mlp.up_proj.weight", np.zeros((4, 64), dtype=np.uint16), "BF16"),
            (f"{prefix}.0.mlp.down_proj.weight", np.zeros((4, 64), dtype=np.uint16), "BF16"),
            (f"{prefix}.1.self_attn.q_proj.weight", np.zeros((4, 64), dtype=np.uint16), "BF16"),
            (f"{prefix}.1.self_attn.k_proj.weight", np.zeros((4, 64), dtype=np.uint16), "BF16"),
            (f"{prefix}.1.self_attn.v_proj.weight", np.zeros((4, 64), dtype=np.uint16), "BF16"),
            (f"{prefix}.1.self_attn.o_proj.weight", np.zeros((4, 64), dtype=np.uint16), "BF16"),
            (f"{prefix}.1.mlp.gate_proj.weight", np.zeros((4, 64), dtype=np.uint16), "BF16"),
            (f"{prefix}.1.mlp.up_proj.weight", np.zeros((4, 64), dtype=np.uint16), "BF16"),
            (f"{prefix}.1.mlp.down_proj.weight", np.zeros((4, 64), dtype=np.uint16), "BF16"),
        ]
        st_write(os.path.join(base_dir, "model-00001-of-00001.safetensors"), base_tensors)
        wmap = {name: "model-00001-of-00001.safetensors" for name, _, _ in base_tensors}
        with open(os.path.join(base_dir, "model.safetensors.index.json"), "w") as f:
            json.dump({"metadata": {}, "weight_map": wmap}, f)

        w_raw = rng.integers(0, 256, size=4 * BLOCK_NVFP4_BYTES, dtype=np.uint8).tobytes()
        ba_raw = np.zeros((4, 64), dtype=np.uint16).tobytes()
        _write_test_gguf(
            os.path.join(odp_dir, "Qwen3.8-27B-ODP-IQ2_XXS-00001-of-00002.gguf"),
            layer=0, kind=0,
            tensors_spec=[
                ("q.weight", (64, 4), GGML_TYPE_NVFP4, w_raw),
                ("z.weight", (64, 4), GGML_TYPE_NVFP4, w_raw),
                ("out.weight", (64, 4), GGML_TYPE_NVFP4, w_raw),
                ("gate.weight", (64, 4), GGML_TYPE_NVFP4, w_raw),
                ("up.weight", (64, 4), GGML_TYPE_NVFP4, w_raw),
                ("down.weight", (64, 4), GGML_TYPE_NVFP4, w_raw),
                ("ba.weight", (64, 4), GGML_TYPE_BF16, ba_raw),
            ],
            kv_scales={f"odp.scale.{p}": 0.25 for p in ("q", "z", "out", "gate", "up", "down")},
        )
        _write_test_gguf(
            os.path.join(odp_dir, "Qwen3.8-27B-ODP-IQ2_XXS-00002-of-00002.gguf"),
            layer=1, kind=1,
            tensors_spec=[
                ("q.weight", (64, 4), GGML_TYPE_NVFP4, w_raw),
                ("k.weight", (64, 4), GGML_TYPE_NVFP4, w_raw),
                ("v.weight", (64, 4), GGML_TYPE_NVFP4, w_raw),
                ("out.weight", (64, 4), GGML_TYPE_NVFP4, w_raw),
                ("gate.weight", (64, 4), GGML_TYPE_NVFP4, w_raw),
                ("up.weight", (64, 4), GGML_TYPE_NVFP4, w_raw),
                ("down.weight", (64, 4), GGML_TYPE_NVFP4, w_raw),
            ],
            kv_scales={f"odp.scale.{p}": 0.5 for p in ("q", "k", "v", "out", "gate", "up", "down")},
        )

        convert(base_dir, odp_dir, dst_dir, variant="IQ2_XXS", n_shards=1)
        with open(os.path.join(dst_dir, "model.safetensors.index.json")) as f:
            out_idx = json.load(f)
        assert out_idx["weight_map"]["model.language_model.embed_tokens.weight"] == "model-00001-of-00001.safetensors"
        assert out_idx["weight_map"][f"{prefix}.0.linear_attn.in_proj_a.weight"] == "model-00001-of-00001.safetensors"
        assert out_idx["weight_map"][f"{prefix}.0.linear_attn.in_proj_qkv.weight"] == "odp-prefill-00001-of-00001.safetensors"
        assert out_idx["weight_map"][f"{prefix}.1.self_attn.q_proj.weight"] == "odp-prefill-00001-of-00001.safetensors"

    # 4. Malformed GGUF header bounds rejection
    with tempfile.TemporaryDirectory() as td:
        def _expect_bad(name, payload):
            p = os.path.join(td, name)
            with open(p, "wb") as f:
                f.write(payload)
            try:
                read_odp_gguf_header(p)
            except ValueError:
                return
            raise AssertionError(f"{name}: expected ValueError")

        # Oversized KV / tensor counts
        _expect_bad("huge_kv.gguf", struct.pack("<4sIQQ", b"GGUF", 3, 0, MAX_GGUF_KV + 1))
        _expect_bad("huge_tensors.gguf", struct.pack("<4sIQQ", b"GGUF", 3, MAX_GGUF_TENSORS + 1, 0))
        # Oversized string length
        _expect_bad("huge_str.gguf", struct.pack("<4sIQQQ", b"GGUF", 3, 0, 1, MAX_GGUF_STR_LEN + 1))
        # Oversized array length
        k_arr = b"a"
        _expect_bad(
            "huge_arr.gguf",
            struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)
            + struct.pack("<Q", len(k_arr)) + k_arr
            + struct.pack("<IIQ", 9, 4, MAX_GGUF_ARRAY_LEN + 1),
        )
        # Invalid rank (nd > MAX_GGUF_DIMS)
        tname = b"x"
        _expect_bad(
            "bad_nd.gguf",
            struct.pack("<4sIQQ", b"GGUF", 3, 1, 0)
            + struct.pack("<Q", len(tname)) + tname
            + struct.pack("<I", MAX_GGUF_DIMS + 1),
        )
        # Zero / non-power-of-two general.alignment
        k_al = b"general.alignment"
        for tag, aval in (("zero_align.gguf", 0), ("nonpow2_align.gguf", 48)):
            _expect_bad(
                tag,
                struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)
                + struct.pack("<Q", len(k_al)) + k_al
                + struct.pack("<II", 4, aval),
            )

    print("odp_prefiller: self-test passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base_hf_dir", nargs="?", help="Base BF16 Hugging Face checkpoint directory")
    ap.add_argument("odp_gguf_dir", nargs="?", help="Directory holding the 64 ODP NVFP4 GGUF part files")
    ap.add_argument("dst_dir", nargs="?", help="Output safetensors directory (must be absent or empty)")
    ap.add_argument("--variant", default="", help="ODP variant tag when dir holds multiple (e.g. IQ2_XXS)")
    ap.add_argument("--shards", type=int, default=8, help="Number of output safetensors shards (default 8)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in dequant + conversion self-test")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not (args.base_hf_dir and args.odp_gguf_dir and args.dst_dir):
        ap.error("BASE_HF_DIR ODP_GGUF_DIR DST are required (or pass --self-test)")
    convert(args.base_hf_dir, args.odp_gguf_dir, args.dst_dir, args.variant, args.shards)


if __name__ == "__main__":
    main()
