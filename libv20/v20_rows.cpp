/* v20_rows.cpp -- kernel row table and plugin exports for libv20 (Vega 20 / MI60, gfx906).
 *
 * Op schemas are drawn directly from abi/rad_op_schemas.h via rad_build_kernel_schema_subset().
 * Hardware-neutral GPU kernels are delegated to libgeneric (rad_plugin_uses_generic() -> 1).
 */

#include "v20_plugin.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"

#include <dirent.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef V20_BUILD_TARGET
#  define V20_BUILD_TARGET "gfx906"
#endif

/* ================================================================== constraints */

static const RadConstraint cAttnPaged[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16 i8"),
    C_EQ("block_size", 16), C_GE("causal", 0),
    C_GE("q_len", 1), C_GE("head_dim", 64),
    C_LE("head_dim", 512), C_DIV("head_dim", 64),
    C_GE("gqa", 1),
};
static const RadConstraint cAttnPagedTree[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16 i8"),
    C_EQ("block_size", 16), C_EQ("causal", 1),
    C_GE("q_len", 1), C_LE("q_len", 64),
    C_GE("head_dim", 64), C_LE("head_dim", 512),
    C_DIV("head_dim", 64), C_GE("gqa", 1),
};
static const RadConstraint cAttnPagedGq[] = {
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16 i8"),
    C_EQ("block_size", 16), C_GE("causal", 0), C_GE("q_len", 1),
    C_GE("head_dim", 128), C_LE("head_dim", 256), C_DIV("head_dim", 128),
    C_GE("gqa", 1), C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint cQNormRope[] = {
    C_GE("head_dim", 256), C_LE("head_dim", 512), C_DIV("head_dim", 256), C_IN("dtype", "bf16"),
};
static const RadConstraint cQNormRopeH128[] = {
    C_EQ("head_dim", 128), C_IN("dtype", "bf16"),
};
static const RadConstraint cGemmW4A8[] = {
    C_IN("dtype", "w4a8"), C_EQ("group", 128),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 128), C_DIV("K", 128),
};
static const RadConstraint cGemmW8A8[] = {
    C_IN("dtype", "w8a8"), C_EQ("group", 128),
    C_GE("M", 1), C_GE("N", 1), C_GE("K", 128), C_DIV("K", 128),
};
static const RadConstraint cGemmBf16[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1),
};
static const RadConstraint cLogitsBf[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n_vocab", 1), C_GE("n_embd", 1),
};
static const RadConstraint cLogitRerankI8[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("R", 1), C_LE("R", 64),
    C_GE("n_vocab", 1), C_GE("n_embd", 128), C_DIV("n_embd", 128),
};
static const RadConstraint cLogitsI8[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n_vocab", 1),
    C_GE("n_embd", 128), C_DIV("n_embd", 128),
};
static const RadConstraint cArBf16P2p[] = {
    C_IN("dtype", "bf16"), C_EQ("world_size", 2),
    C_EQ("exact", 1), C_P2P, C_GE("numel", 1),
};
static const RadConstraint cArBf16Host[] = {
    C_IN("dtype", "bf16"), C_EQ("world_size", 2),
    C_EQ("exact", 1), C_GE("numel", 1),
};
static const RadConstraint cArBf16Wht6P2p[] = {
    C_IN("dtype", "bf16"), C_EQ("world_size", 2),
    C_EQ("exact", 0), C_P2P, C_GE("numel", 1),
};
static const RadConstraint cArBf16Wht6Host[] = {
    C_IN("dtype", "bf16"), C_EQ("world_size", 2),
    C_EQ("exact", 0), C_GE("numel", 1),
};
static const RadConstraint cAgP2p[] = {
    C_IN("dtype", "f32 u32 i32"), C_EQ("world_size", 2), C_P2P, C_GE("numel", 1),
};
static const RadConstraint cAgHost[] = {
    C_IN("dtype", "f32 u32 i32"), C_EQ("world_size", 2), C_GE("numel", 1),
};
static const RadConstraint cHadQuantI8g[] = {
    C_DIV("n", 128), C_GE("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"), C_GE("M", 1),
};
static const RadConstraint cArHadQuantI8gP2p[] = {
    C_DIV("n", 128), C_GE("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_P2P, C_GE("M", 1),
};
static const RadConstraint cArHadQuantI8gHost[] = {
    C_DIV("n", 128), C_GE("n", 128), C_EQ("group", 128), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_GE("M", 1),
};
static const RadConstraint cArRmsNormQuantI8P2p[] = {
    C_DIV("n", 16), C_GE("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_P2P, C_GE("M", 1),
};
static const RadConstraint cArRmsNormQuantI8Host[] = {
    C_DIV("n", 16), C_GE("n", 16), C_LE("n", 30720), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_GE("M", 1),
};
static const RadConstraint cArRmsNormP2p[] = {
    C_DIV("n", 8), C_GE("n", 8), C_LE("n", 30720), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_P2P, C_GE("M", 1),
};
static const RadConstraint cArRmsNormHost[] = {
    C_DIV("n", 8), C_GE("n", 8), C_LE("n", 30720), C_IN("dtype", "bf16"),
    C_EQ("world_size", 2), C_GE("M", 1),
};
static const RadConstraint cGemmIqr[] = {
    C_IN("dtype", "i8a8h i8a8"), C_EQ("group", 128), C_DIV("K", 128), C_DIV("N", 16),
    C_GE("M", 1), C_GE("N", 16), C_GE("K", 128),
};
static const RadConstraint cGemmIqrGated[] = {
    C_LE("M", 64), C_DIV("K", 256), C_DIV("N", 256), C_EQ("group", 128),
    C_IN("dtype", "i8a8h"), C_IN("act", "silu"),
};
static const RadConstraint cGemmW2A8[] = {
    C_IN("dtype", "w2a8"), C_EQ("group", 128), C_DIV("K", 128), C_DIV("N", 16),
    C_GE("M", 1), C_GE("N", 16), C_GE("K", 128),
};
static const RadConstraint cLogitsVocab[] = {
    C_DIV("n_embd", 256), C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("n_vocab", 1),
};
static const RadConstraint cGdnKktSolve[] = {
    C_EQ("head_k", 128), C_EQ("chunk", 64),
};
static const RadConstraint cGdnChunkScan[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("chunk", 64),
};
static const RadConstraint cGdnRecurrent[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128),
};
static const RadConstraint cGdnConvRecurrent[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4),
    C_GE("q_len", 1), C_LE("q_len", 8),
};
static const RadConstraint cGdnConvRecurrentTree[] = {
    C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("conv_width", 4),
    C_GE("q_len", 1), C_LE("q_len", 16), C_IN("state_form", "anchor"),
};

/* ================================================================== kernel rows */

enum { V20_PRIO = 100 };

static const RadKernelInfo kKernels[] = {
    /* --- Paged attention --- */
    { "v20_attn_paged", "attn_paged", "attn",
      "wave64 FlashDecoding/FlashAttention paged attention (hd=64..512, bf16/i8 KV, split-KV)",
      "block_size=16, causal in {0,1}, hd in {64..512}, any gqa, window >= 0",
      "bf16 q/out, bf16 or i8 KV cache (libr4d-compatible)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPaged), NOTUNE,
      nullptr, nullptr, v20_rad_attn_paged, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_paged_qrow", "attn_paged_qrow", "attn",
      "wave64 FlashDecoding/FlashAttention paged attention with pitched q (hd=64..512, bf16/i8 KV)",
      "block_size=16, causal in {0,1}, hd in {64..512}, any gqa, window >= 0",
      "pitched bf16 q, bf16 out, bf16 or i8 KV cache",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPaged), NOTUNE,
      nullptr, nullptr, v20_rad_attn_paged, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_paged_gate_had_quant", "attn_paged_gate_had_quant", "attn",
      "wave64 paged attention fused with sigmoid output gate + FWHT-128 i8g quant (splits=1 and split-KV)",
      "block_size=16, hd in {128,256}, any gqa, group=128, act=sigmoid, bf16/i8 KV",
      "bf16 q/gate -> bf16 out + row-major i8 q8 + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPagedGq), NOTUNE,
      nullptr, nullptr, v20_attn_paged_gate_had_quant, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_paged_quant_i8", "attn_paged_quant_i8", "attn",
      "wave64 paged attention fused with per-row step-order i8 quant (fused split-KV combine+quant)",
      "block_size=16, causal in {0,1}, hd in {64..512}, any gqa, bf16/i8 KV",
      "bf16 q -> bf16 out + step-order i8 q8 + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPaged), NOTUNE,
      nullptr, nullptr, v20_attn_paged_quant_i8, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_q_norm_rope_bf16", "q_norm_rope", "attn",
      "wave64 fused per-head Q RMSNorm + NeoX RoPE in place (hd=256/512)",
      "head_dim in {256, 512}, neox, rotary/head ladder", "bf16 q inout, bf16/f32 q_w",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQNormRope), NOTUNE,
      nullptr, nullptr, v20_rad_q_norm_rope, nullptr, nullptr, nullptr, nullptr },

    { "v20_q_norm_rope_h128_bf16", "q_norm_rope", "attn",
      "wave64 fused per-head Q RMSNorm + NeoX RoPE in place (hd=128)",
      "head_dim=128, neox, rotary/head ladder", "bf16 q inout, bf16/f32 q_w",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cQNormRopeH128), NOTUNE,
      nullptr, nullptr, v20_rad_q_norm_rope, nullptr, nullptr, nullptr, nullptr },

    { "v20_attn_paged_tree", "attn_paged_tree", "attn",
      "wave64 tree-verify paged attention (spec_parent mask, hd=64..512, bf16/i8 KV, split-KV)",
      "block_size=16, causal=1, q_len<=64, hd in {64..512}, any gqa, window >= 0",
      "bf16 q/out, bf16 or i8 KV cache, i32 spec_parent",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPagedTree), NOTUNE,
      nullptr, nullptr, v20_attn_paged_tree, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    { "v20_attn_paged_qrow_tree", "attn_paged_qrow_tree", "attn",
      "wave64 tree-verify paged attention with pitched q (spec_parent mask, hd=64..512, bf16/i8 KV)",
      "block_size=16, causal=1, q_len<=64, hd in {64..512}, any gqa, window >= 0",
      "pitched bf16 q, bf16 out, bf16 or i8 KV cache, i32 spec_parent",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAttnPagedTree), NOTUNE,
      nullptr, nullptr, v20_attn_paged_tree, v20_attn_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

    /* --- GEMM & logits --- */
    { "v20_gemm_w4a8", "gemm_nt_q", "gemm",
      "gfx906 v_dot4_i32_i8 (sdot4) w4a8 GEMM (decode + tiled)",
      "dtype=w4a8, group=128, K%128==0, any M >= 1",
      "i8 step-order a, f32 a_scale, canonical i4 b, f16 b_scale -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmW4A8), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_w4a8, nullptr, nullptr, nullptr, v20_shape_gemm_w4a8 },

    { "v20_gemm_w8a8", "gemm_nt_q", "gemm",
      "gfx906 v_dot4_i32_i8 (sdot4) symmetric w8a8 GEMM (DFlash2 8-bit draft head + decode/tiled)",
      "dtype=w8a8, group=128, K%128==0, any M >= 1",
      "i8 step-order a, f32 per-row a_scale, canonical i8 b, f16 b_scale -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmW8A8), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_w8a8, nullptr,
      v20_rad_layout_w8a8_rowmajor, nullptr, nullptr, nullptr },

    { "v20_gemm_iqr", "gemm_nt_q", "gemm",
      "gfx906 wave64 MAD trellis IQR-V4 & signed i2/i3/i4 GEMM (sdot4 decode + tiled prefill)",
      "dtype=i8a8h/i8a8, group=128, K%128==0, N%16==0",
      "i8 row-major rotated a, f32 a_scale, IQR trellis or signed i2/i3/i4 b -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmIqr), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_iqr, nullptr,
      v20_rad_layout_iqr, v20_rad_relayout_iqr, nullptr, v20_rad_unrelayout_iqr },

    { "v20_gemm_iqr_gated", "gemm_nt_q_gated", "gemm",
      "gfx906 wave64 fused IQR-V4 & signed i2/i3/i4 gate_up GEMM + SiLU + FWHT-128 + i8g quant (M<=16)",
      "M<=16, dtype=i8a8h, act=silu, group=128, K%256==0, N%256==0",
      "i8 row-major rotated a, f32 a_scale, IQR/signed gate_up -> i8 q, f32 scale, opt out_bf16",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmIqrGated), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_iqr_gated, v20_rad_gemm_iqr_gated_scratch,
      v20_rad_layout_iqr, v20_rad_relayout_iqr, nullptr, v20_rad_unrelayout_iqr },

    { "v20_gemm_i8a8", "gemm_nt_q", "gemm",
      "gfx906 wave64 plain row-major i8 GEMM (MTP rotated blk.64 layers)",
      "dtype=i8a8h/i8a8, group=128, K%128==0, N%16==0",
      "i8 row-major a, f32 a_scale, plain i8 b, bf16 b_scale -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cGemmIqr), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_i8a8, nullptr,
      v20_rad_layout_i8_rowmajor, nullptr, nullptr, nullptr },

    { "v20_gemm_w2a8", "gemm_nt_q", "gemm",
      "gfx906 wave64 asymmetric u2 w2a8 GEMM (MTP U2 draft head)",
      "dtype=w2a8, group=128, K%128==0, N%16==0",
      "i8 step-order a, f32 a_scale+a_sum, packed u2 b + f16/u8 sz -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmW2A8), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_w2a8, nullptr,
      v20_rad_layout_w2a8, v20_rad_relayout_w2a8, nullptr, v20_rad_unrelayout_w2a8 },

    { "v20_gemm_bf16", "gemm_nt", "gemm",
      "wave64 bf16 GEMM (f32 accumulate, decode + tiled)",
      "dtype=bf16, any M, N, K", "bf16 a, b -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGemmBf16), NOTUNE,
      nullptr, nullptr, v20_rad_gemm_bf16, nullptr, nullptr, nullptr, v20_shape_gemm_bf16 },

    { "v20_logits_gemm_vocab_iqr", "logits_gemm_vocab", "vocab",
      "gfx906 wave64 multi-class MAD trellis IQR-V4 vocab-weighted logits GEMM",
      "n_embd%256==0, dtype=bf16, up to 4 bitwidth classes",
      "bf16 x -> FWHT128 split-i8 -> f32 logits",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cLogitsVocab), NOTUNE,
      nullptr, nullptr, v20_rad_logits_gemm_vocab_iqr, v20_rad_logits_gemm_vocab_scratch,
      v20_rad_layout_iqr_vocab, v20_rad_relayout_iqr_vocab, nullptr, v20_rad_unrelayout_iqr_vocab },

    { "v20_logits_gemm_i8", "logits_gemm", "vocab",
      "wave64 per-128-group i8 vocabulary projection to f32 logits (decode + tree + tiled)",
      "dtype=bf16, n_embd%128==0, any M, n_vocab", "bf16 x, i8+bf16-scale lm_head -> f32 logits",
      RAD_DOMAIN_DEVICE, V20_PRIO + 1, ROW(cLogitsI8), NOTUNE,
      nullptr, nullptr, v20_rad_logits_gemm_i8, nullptr,
      v20_rad_layout_logits_i8, v20_rad_relayout_logits_i8, nullptr,
      v20_rad_unrelayout_logits_i8 },

    { "v20_logit_rerank_i8", "logit_rerank", "vocab",
      "wave64 per-128-group i8 candidate logit rescoring + descending sort (ties to lower id)",
      "dtype=bf16, R <= 64, n_embd%128==0, any M, n_vocab", "bf16 x, i8+bf16-scale lm_head, i32 idx_in -> i32 idx, f32 val[, pairs]",
      RAD_DOMAIN_DEVICE, V20_PRIO + 1, ROW(cLogitRerankI8), NOTUNE,
      nullptr, nullptr, v20_rad_logit_rerank_i8, nullptr,
      v20_rad_layout_logits_i8, v20_rad_relayout_logits_i8, nullptr,
      v20_rad_unrelayout_logits_i8 },

    { "v20_logits_gemm_bf16", "logits_gemm", "vocab",
      "wave64 bf16 vocabulary projection to f32 logits (decode + tiled)",
      "dtype=bf16, any M, n_vocab, n_embd", "bf16 x, lm_head -> f32 logits",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cLogitsBf), NOTUNE,
      nullptr, nullptr, v20_rad_logits_gemm_bf16, nullptr, nullptr, nullptr, v20_shape_logits_gemm },

    /* --- FWHT-128 rotated i8g quant & fusions --- */
    { "v20_had_quant_act_i8g", "had_quant_act_i8g", "quant",
      "wave64 FWHT-128 rotated per-128-group symmetric i8 quantiser",
      "bf16, group=128, n%128==0", "bf16 x -> i8 row-major q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, v20_rad_had_quant_act_i8g, nullptr, nullptr, nullptr, nullptr },

    { "v20_rmsnorm_had_quant_i8g", "rmsnorm_had_quant_i8g", "quant",
      "wave64 fused [residual add +] RMSNorm + FWHT-128 per-group i8 quant",
      "bf16, group=128, n%128==0", "bf16 in -> i8 row-major q + f32 scale + opt out_bf16",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, v20_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },

    { "v20_gated_had_quant_i8g", "gated_had_quant_i8g", "quant",
      "wave64 fused silu/sigmoid gate*up + FWHT-128 per-group i8 quant",
      "bf16, group=128, n%128==0", "bf16 gate_up -> i8 row-major q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, v20_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },

    { "v20_gate_had_quant_i8g", "gate_had_quant_i8g", "quant",
      "wave64 fused act(gate)*x + FWHT-128 per-group i8 quant (in-place safe)",
      "bf16, group=128, n%128==0", "bf16 gate, x -> i8 row-major q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, v20_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr, nullptr },

    /* --- Gated DeltaNet (GDN) --- */
    { "v20_gdn_kkt_solve", "gdn_kkt_solve", "gdn",
      "wave64 GDN WY chunk64 lower-triangular KKT inverse (I + L)^-1",
      "head_k=128, chunk=64", "bf16 k + f32 beta/g -> bf16 A",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnKktSolve), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_kkt_solve, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_chunk_scan", "gdn_chunk_scan", "gdn",
      "wave64 GDN chunked delta-rule scan (f32 or f16 state)",
      "head_k=128, head_v=128, chunk=64", "bf16 qkvA + f32/f16 state -> bf16 o + state",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnChunkScan), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_chunk_scan, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_recurrent_update", "gdn_recurrent_update", "gdn",
      "wave64 GDN recurrent delta-rule update (per_candidate/anchor, f32/f16 state)",
      "head_k=128, head_v=128", "bf16 qkv + f32/f16 state -> bf16 o",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnRecurrent), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_recurrent_update, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_conv_recurrent_update", "gdn_conv_recurrent_update", "gdn",
      "wave64 fused GDN conv + recurrent delta-rule update + gated RMSNorm",
      "conv_width=4, head_k=128, head_v=128, q_len in 1..8", "bf16 x + states -> bf16 o",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnConvRecurrent), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_conv_recurrent_update, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_conv_recurrent_update_had", "gdn_conv_recurrent_update_had", "gdn",
      "wave64 fused GDN conv + recurrent update + gated RMSNorm + FWHT-128 i8g quant",
      "conv_width=4, head_k=128, head_v=128, q_len in 1..8", "bf16 x + states -> bf16 o + i8 o_q + f32 o_scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnConvRecurrent), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_conv_recurrent_update_had, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_conv_recurrent_update_tree", "gdn_conv_recurrent_update_tree", "gdn",
      "wave64 fused GDN conv + tree-verify low-rank recurrent update + gated RMSNorm",
      "conv_width=4, head_k=128, head_v=128, q_len in 1..16, anchor", "bf16 x + states + i32 spec_parent -> bf16 o",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnConvRecurrentTree), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_conv_recurrent_update_tree, nullptr, nullptr, nullptr, nullptr },

    { "v20_gdn_conv_recurrent_update_had_tree", "gdn_conv_recurrent_update_had_tree", "gdn",
      "wave64 fused GDN conv + tree-verify low-rank recurrent update + gated RMSNorm + FWHT-128 i8g quant",
      "conv_width=4, head_k=128, head_v=128, q_len in 1..16, anchor", "bf16 x + states + i32 spec_parent -> bf16 o + i8 o_q + f32 o_scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cGdnConvRecurrentTree), NOTUNE,
      nullptr, nullptr, v20_rad_gdn_conv_recurrent_update_had_tree, nullptr, nullptr, nullptr, nullptr },

    /* --- TP2 Collectives (P2P preferred, host-mailbox fallback when --p2p off) --- */
    { "v20_ar_rmsnorm_quant_i8", "ar_rmsnorm_quant_i8", "ar",
      "TP2 exact P2P all-reduce + [post-norm + residual add + scalar] + RMSNorm + step-order i8 quant",
      "world_size=2, device.p2p=1, n%16==0, n<=30720", "bf16 x inout -> i8 step-order q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArRmsNormQuantI8P2p), NOTUNE,
      v20_ar_ln_init, v20_ar_fini, v20_rad_ar_rmsnorm_quant_i8, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_quant_i8_host", "ar_rmsnorm_quant_i8", "ar",
      "TP2 exact host-mailbox all-reduce + [post-norm + residual add + scalar] + RMSNorm + i8 quant",
      "world_size=2, n%16==0, n<=30720", "bf16 x inout -> i8 step-order q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArRmsNormQuantI8Host), NOTUNE,
      v20_ar_ln_host_init, v20_ar_fini, v20_rad_ar_rmsnorm_quant_i8, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_bf16", "ar_rmsnorm", "ar",
      "TP2 exact P2P all-reduce + [residual add +] RMSNorm into bf16 output",
      "world_size=2, device.p2p=1, n%8==0, n<=30720", "bf16 x inout -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArRmsNormP2p), NOTUNE,
      v20_ar_ln_init, v20_ar_fini, v20_rad_ar_rmsnorm, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_bf16_host", "ar_rmsnorm", "ar",
      "TP2 exact host-mailbox all-reduce + [residual add +] RMSNorm into bf16 output",
      "world_size=2, n%8==0, n<=30720", "bf16 x inout -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArRmsNormHost), NOTUNE,
      v20_ar_ln_host_init, v20_ar_fini, v20_rad_ar_rmsnorm, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_sandwich_rmsnorm_bf16", "ar_sandwich_rmsnorm", "ar",
      "TP2 exact P2P all-reduce + [post-norm + residual add + scalar] + RMSNorm into bf16 output",
      "world_size=2, device.p2p=1, n%8==0, n<=30720", "bf16 x inout -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArRmsNormP2p), NOTUNE,
      v20_ar_ln_init, v20_ar_fini, v20_rad_ar_sandwich_rmsnorm, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_sandwich_rmsnorm_bf16_host", "ar_sandwich_rmsnorm", "ar",
      "TP2 exact host-mailbox all-reduce + [post-norm + residual add + scalar] + RMSNorm into bf16 output",
      "world_size=2, n%8==0, n<=30720", "bf16 x inout -> bf16 y",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArRmsNormHost), NOTUNE,
      v20_ar_ln_host_init, v20_ar_fini, v20_rad_ar_sandwich_rmsnorm, nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_had_quant_i8g", "ar_rmsnorm_had_quant_i8g", "ar",
      "TP2 exact P2P all-reduce + [residual add +] RMSNorm + FWHT-128 i8g quant",
      "world_size=2, device.p2p=1, group=128, n%128==0", "bf16 x inout -> i8 q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArHadQuantI8gP2p), NOTUNE,
      v20_ar_ln_init, v20_ar_fini, v20_rad_ar_rmsnorm_had_quant_i8g,
      nullptr, nullptr, nullptr, nullptr },

    { "v20_ar_rmsnorm_had_quant_i8g_host", "ar_rmsnorm_had_quant_i8g", "ar",
      "TP2 exact host-mailbox all-reduce + [residual add +] RMSNorm + FWHT-128 i8g quant",
      "world_size=2, group=128, n%128==0", "bf16 x inout -> i8 q + f32 scale",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArHadQuantI8gHost), NOTUNE,
      v20_ar_ln_host_init, v20_ar_fini, v20_rad_ar_rmsnorm_had_quant_i8g,
      nullptr, nullptr, nullptr, nullptr },

    { "v20_all_reduce_bf16", "all_reduce", "ar",
      "TP2 exact bf16 all-reduce over P2P (f32 ascending rank order)",
      "world_size=2, dtype=bf16, exact=1, device.p2p=1", "bf16 x inout (optional y)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArBf16P2p), NOTUNE,
      v20_ar_init, v20_ar_fini, v20_rad_all_reduce_bf16, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_reduce_bf16_host", "all_reduce", "ar",
      "TP2 exact bf16 all-reduce over pinned host mailbox (f32 ascending rank order)",
      "world_size=2, dtype=bf16, exact=1", "bf16 x inout (optional y)",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArBf16Host), NOTUNE,
      v20_ar_host_init, v20_ar_fini, v20_rad_all_reduce_bf16, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_reduce_bf16_wht6", "all_reduce", "ar",
      "TP2 WHT-64 6-bit compressed bf16 all-reduce over P2P (falls back to exact below min_bytes)",
      "world_size=2, dtype=bf16, exact=0, device.p2p=1", "bf16 x inout (optional y)",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cArBf16Wht6P2p), NOTUNE,
      v20_ar_init, v20_ar_fini, v20_rad_all_reduce_bf16, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_reduce_bf16_wht6_host", "all_reduce", "ar",
      "TP2 WHT-64 6-bit compressed bf16 all-reduce over host mailbox",
      "world_size=2, dtype=bf16, exact=0", "bf16 x inout (optional y)",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cArBf16Wht6Host), NOTUNE,
      v20_ar_host_init, v20_ar_fini, v20_rad_all_reduce_bf16, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_gather_f32", "all_gather", "ar",
      "TP2 32-bit all-gather over P2P (flat or row-interleaved)",
      "world_size=2, dtype in f32/u32/i32, device.p2p=1", "32-bit x -> y",
      RAD_DOMAIN_DEVICE, V20_PRIO, ROW(cAgP2p), NOTUNE,
      v20_ar_init, v20_ar_fini, v20_rad_all_gather_f32, nullptr, nullptr, nullptr, nullptr },

    { "v20_all_gather_f32_host", "all_gather", "ar",
      "TP2 32-bit all-gather over pinned host mailbox (flat or row-interleaved)",
      "world_size=2, dtype in f32/u32/i32", "32-bit x -> y",
      RAD_DOMAIN_DEVICE, V20_PRIO - 1, ROW(cAgHost), NOTUNE,
      v20_ar_host_init, v20_ar_fini, v20_rad_all_gather_f32, nullptr, nullptr, nullptr, nullptr },
};

/* ================================================================== plugin exports */

static const RadKernelSchemaSubset& v20_schemas() {
    static const RadKernelSchemaSubset s =
        rad_build_kernel_schema_subset(kKernels, NELEM(kKernels));
    return s;
}

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libv20",
    "0.1.0",
    "Vega 20 (MI60, gfx906, wave64) kernel library for disaggregated decode",
    V20_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_uses_generic(void) { return 1; }

extern "C" int rad_kernel_schema_count(void) { return v20_schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    const auto& s = v20_schemas();
    return (i >= 0 && i < s.count) ? s.items[i] : nullptr;
}

extern "C" int rad_kernel_count(void) { return NELEM(kKernels); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return (i >= 0 && i < NELEM(kKernels)) ? &kKernels[i] : nullptr;
}

/* Open iff KFD reports at least one gfx906 (Vega 20 / MI60, gfx_target_version == 90006) card. */
extern "C" int rad_plugin_open(void) {
    DIR* d = opendir("/sys/class/kfd/kfd/topology/nodes");
    if (!d) return RAD_E_UNSUPPORTED;
    bool found = false;
    while (struct dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        char path[512];
        std::snprintf(path, sizeof(path), "/sys/class/kfd/kfd/topology/nodes/%s/properties",
                      e->d_name);
        FILE* f = std::fopen(path, "r");
        if (!f) continue;
        char line[128];
        while (std::fgets(line, sizeof(line), f)) {
            unsigned long long v = 0;
            if (std::sscanf(line, "gfx_target_version %llu", &v) == 1) {
                if (v == 90006ull) found = true;
                break;
            }
        }
        std::fclose(f);
        if (found) break;
    }
    closedir(d);
    return found ? RAD_OK : RAD_E_UNSUPPORTED;
}

extern "C" void rad_plugin_close(void) { v20_collectives_close(); }

extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    if (k->family && std::strcmp(k->family, "ar") == 0) return 0;
    return k->scratch == nullptr ? 1 : 0;
}

extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    return (k && (k->init == v20_ar_init || k->init == v20_ar_host_init ||
                  k->init == v20_ar_ln_init || k->init == v20_ar_ln_host_init)) ? 1 : 0;
}
