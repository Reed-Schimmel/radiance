/* cdna_rows.cpp -- the libcdna row table, tuning axes, and plugin entry points for AMD CDNA1
 * (gfx908, Instinct MI100, Wave64). Op schemas are shared via abi/rad_op_schemas.h; hardware-
 * neutral GPU ops are delegated to libgeneric (rad_plugin_uses_generic() -> 1).
 *
 * Pure host C++ (no HIP).
 */

#include "cdna_plugin.h"
#include "rad_op_schemas.h"
#include "rad_abi_layout.h"
#include "rad_row_macros.h"

#ifndef CDNA_BUILD_TARGET
#define CDNA_BUILD_TARGET "gfx908"
#endif

#include <dirent.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

/* ================================================================== tuning & config helpers */

static const int64_t kNt[]    = { 0, 1 };
static const int64_t kImpl2[] = { 0, 1 };

static const RadTunable tImpl2[] = {
    { "impl", kImpl2, NELEM(kImpl2), 0,
      "0 = LDS table E4M3 decode, 1 = per-byte ALU E4M3 decode" }
};

static const RadTunable tGemmM16[] = {
    { "nt", kNt, NELEM(kNt), 1, "non-temporal weight streaming" }
};

static int impl_tune_valid(const RadParam* p, int n_p, const RadParam* c, int n_c)
{
    (void)p; (void)n_p;
    const long long impl = rad_param_geti(c, n_c, "impl", 0);
    return impl >= 0 && impl <= 1;
}

static long long tune_i(const RadArgs* a, const RadTunable* t, int n, const char* key)
{
    if (a && a->p)
        for (int i = 0; i < a->n_p; ++i)
            if (a->p[i].key && !std::strcmp(a->p[i].key, key) && a->p[i].kind == RAD_P_INT)
                return a->p[i].ival;
    for (int i = 0; i < n; ++i)
        if (!std::strcmp(t[i].key, key)) return t[i].deflt;
    return 0;
}

extern "C" void cdna_cfg_gemm(const RadArgs* a, CdnaGemmCfg* out)
{
    out->sk   = 1;
    out->kb   = 128;
    out->nt   = (int)tune_i(a, tGemmM16, NELEM(tGemmM16), "nt");
    out->impl = (int)tune_i(a, tImpl2, NELEM(tImpl2), "impl");
}

extern "C" void cdna_cfg_split(const RadArgs* a, CdnaSplitCfg* out)
{
    long long s = 0;
    if (a && rad_args_geti(a, "splits", &s) && s > 0) out->splits = (int)s;
    else out->splits = 0;
}

extern "C" void cdna_cfg_mv(const RadArgs* a, CdnaMvCfg* out)
{
    (void)a;
    out->rb = 4;
}

/* ================================================================== constraints */

static const RadConstraint cGdnKktSolve[]  = { C_EQ("head_k", 128), C_EQ("chunk", 64) };
static const RadConstraint cGdnChunkScan[] = { C_EQ("head_k", 128), C_EQ("head_v", 128), C_EQ("chunk", 64) };
static const RadConstraint cGdnConvRecurrent[] = {
    C_EQ("conv_width", 4), C_EQ("head_k", 128), C_EQ("head_v", 128), C_GE("q_len", 1)
};
static const RadConstraint cGdnRecurrent[] = { C_EQ("head_k", 128), C_EQ("head_v", 128) };
static const RadConstraint cGemmNtBias[]    = { C_IN("dtype", "bf16"), C_GE("M", 1), C_GE("N", 1), C_GE("K", 1) };
static const RadConstraint cAttnDenseBf16[] = {
    C_IN("dtype", "bf16"), C_GE("head_dim", 2), C_LE("head_dim", 512), C_GE("gqa", 1)
};
static const RadConstraint cQuantFp8[] = {
    C_IN("dtype", "bf16"), C_EQ("group", CDNA_FP8_BLOCK), C_DIV("n", 4)
};
static const RadConstraint cQuantI8g[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 128), C_DIV("n", 4)
};
static const RadConstraint cQuantI8g256[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 256), C_DIV("n", 4)
};
static const RadConstraint cGateQuantFp8[] = {
    C_IN("dtype", "bf16"), C_EQ("group", CDNA_FP8_BLOCK), C_DIV("n", 128)
};
static const RadConstraint cRmsQuantFp8[] = {
    C_IN("dtype", "bf16"), C_EQ("group", CDNA_FP8_BLOCK), C_DIV("n", 4)
};
static const RadConstraint cHadQuantI8g[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 128), C_DIV("n", 128)
};
static const RadConstraint cHadQuantIq8r[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 256), C_DIV("n", 256)
};
static const RadConstraint cGatedHadQuantI8g[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 128), C_DIV("n", 128)
};
static const RadConstraint cGatedHadQuantIq8r[] = {
    C_IN("dtype", "bf16"), C_EQ("group", 256), C_DIV("n", 256)
};
static const RadConstraint cDequantFp8[] = {
    C_IN("dtype", "fp8_e4m3"), C_GE("group", 1), C_GE("n", 1)
};
static const RadConstraint cDequantI8[] = {
    C_IN("dtype", "i8"), C_GE("group", 1), C_GE("n", 1)
};
static const RadConstraint cGemmM16[] = {
    C_IN("dtype", "bf16"), C_GE("M", 1), C_LE("M", 16), C_DIV("K", 8), C_GE("N", 1)
};
static const RadConstraint cGemmM16F16[] = {
    C_IN("dtype", "f16"), C_GE("M", 1), C_LE("M", 16), C_DIV("K", 8), C_GE("N", 1)
};
static const RadConstraint cGemmNTTiled[] = {
    C_IN("dtype", "bf16"), C_GE("M", 17), C_DIV("K", 8), C_GE("N", 8)
};
static const RadConstraint cLogitsGemm[] = {
    C_GE("M", 1), C_GE("n_vocab", 4), C_DIV("n_embd", 32)
};
static const RadConstraint cGemmQI8a8M16[] = {
    C_IN("dtype", "i8a8 i8a8h"), C_EQ("group", 128),
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQI8a8Tiled[] = {
    C_IN("dtype", "i8a8 i8a8h"), C_EQ("group", 128),
    C_GE("M", 65), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQIq8rM16[] = {
    C_IN("dtype", "i8a8 i8a8h"), C_EQ("group", 256),
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 256), C_GE("N", 1)
};
static const RadConstraint cGemmQIq8rTiled[] = {
    C_IN("dtype", "i8a8 i8a8h"), C_EQ("group", 256),
    C_GE("M", 65), C_DIV("K", 256), C_GE("N", 1)
};
static const RadConstraint cGemmQIqr[] = {
    C_IN("dtype", "i8a8h"), C_EQ("group", 128),
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 16)
};
static const RadConstraint cEmbedIqr[] = { C_IN("dtype", "bf16"), C_DIV("n_embd", 128) };
static const RadConstraint cLogitsVocabIqr[] = { C_IN("dtype", "bf16"), C_DIV("n_embd", 128) };
static const RadConstraint cGemmQGatedIqr[] = {
    C_IN("dtype", "i8a8h"), C_EQ("group", 128), C_IN("act", "silu sigmoid"),
    C_GE("M", 1), C_DIV("K", 128), C_DIV("N", 256)
};
static const RadConstraint cGemmQMxfp4a8[] = {
    C_IN("dtype", "mxfp4a8"), C_EQ("group", 32), C_GE("M", 1), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cConvNhwc[]  = { C_IN("dtype", "bf16") };
static const RadConstraint cAttnCrossBf16[] = {
    C_IN("dtype", "bf16"), C_GE("head_dim", 64), C_LE("head_dim", 256), C_DIV("head_dim", 64),
    C_GE("gqa", 1), C_LE("causal", 1)
};
static const RadConstraint cGemmQW4a16M64[] = {
    C_IN("dtype", "w4a16_asym"), C_EQ("group", 128),
    C_GE("M", 1), C_LE("M", 64), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQW4a8i8[] = {
    C_IN("dtype", "w4a8i8_asym"), C_EQ("group", 128),
    C_GE("M", 1), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQW2a8[] = {
    C_IN("dtype", "w2a8"), C_EQ("group", 128),
    C_GE("M", 1), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQFp8a16[] = {
    C_IN("dtype", "fp8a16"), C_EQ("group", CDNA_FP8_BLOCK),
    C_GE("M", 1), C_LE("M", 8), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQFp8a8M16[] = {
    C_IN("dtype", "fp8a8 fp8a8f32"), C_EQ("group", CDNA_FP8_BLOCK),
    C_GE("M", 1), C_LE("M", 16), C_DIV("K", 128), C_GE("N", 1)
};
static const RadConstraint cGemmQFp8a8Tiled[] = {
    C_IN("dtype", "fp8a8 fp8a8f32"), C_EQ("group", CDNA_FP8_BLOCK),
    C_GE("M", 17), C_DIV("K", 128), C_GE("N", 1)
};

#define CDNA_ATTN_CONSTRAINTS(hd, gqa)                                                         \
    static const RadConstraint cAttnBf16_h##hd##_gqa##gqa[] = {                                \
        C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16"),                                     \
        C_EQ("head_dim", hd), C_EQ("gqa", gqa), C_EQ("block_size", 16), C_GE("q_len", 1)       \
    };                                                                                         \
    static const RadConstraint cAttnFp8_h##hd##_gqa##gqa[] = {                                 \
        C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),                                 \
        C_EQ("head_dim", hd), C_EQ("gqa", gqa), C_EQ("block_size", 16), C_GE("q_len", 1)       \
    };                                                                                         \
    static const RadConstraint cAttnI8_h##hd##_gqa##gqa[] = {                                  \
        C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "i8"),                                       \
        C_EQ("head_dim", hd), C_EQ("gqa", gqa), C_EQ("block_size", 16), C_GE("q_len", 1)       \
    };

CDNA_ATTN_CONSTRAINTS(128, 1)
CDNA_ATTN_CONSTRAINTS(128, 2)
CDNA_ATTN_CONSTRAINTS(128, 4)
CDNA_ATTN_CONSTRAINTS(128, 8)
CDNA_ATTN_CONSTRAINTS(128, 6)
CDNA_ATTN_CONSTRAINTS(128, 12)
CDNA_ATTN_CONSTRAINTS(128, 16)
CDNA_ATTN_CONSTRAINTS(256, 1)
CDNA_ATTN_CONSTRAINTS(256, 2)
CDNA_ATTN_CONSTRAINTS(256, 4)
CDNA_ATTN_CONSTRAINTS(256, 8)
CDNA_ATTN_CONSTRAINTS(256, 6)
CDNA_ATTN_CONSTRAINTS(256, 12)
CDNA_ATTN_CONSTRAINTS(256, 16)
CDNA_ATTN_CONSTRAINTS(512, 1)
CDNA_ATTN_CONSTRAINTS(512, 2)
CDNA_ATTN_CONSTRAINTS(512, 4)
CDNA_ATTN_CONSTRAINTS(512, 8)
CDNA_ATTN_CONSTRAINTS(512, 16)

#undef CDNA_ATTN_CONSTRAINTS

#define CDNA_ATTN_ROWS(hd, gqa)                                                                \
    { "attn_paged_bf16_h" #hd "_gqa" #gqa, "attn_paged", "attn",                               \
      "Wave64 paged attention over a bf16 KV cache, causal/non-causal and sliding window",     \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q, kv_cache and out, i32 block_table and seqused, fp32 softmax",                   \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnBf16_h##hd##_gqa##gqa), NOTUNE,                                                 \
      nullptr, nullptr, cdna_rad_attn_win_h##hd##_gqa##gqa,                                    \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_fp8_h" #hd "_gqa" #gqa, "attn_paged", "attn",                                \
      "Wave64 paged attention over an E4M3 KV cache, causal/non-causal and sliding window",    \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, fp8_e4m3 kv_cache, optional f32 descales, fp32 softmax",                \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnFp8_h##hd##_gqa##gqa), NOTUNE,                                                  \
      nullptr, nullptr, cdna_rad_attn_win_h##hd##_gqa##gqa,                                    \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_bf16_h" #hd "_gqa" #gqa, "attn_paged_qrow", "attn",                     \
      "Wave64 paged attention with q read at its own row pitch (bf16 cache)",                  \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q, kv_cache and out, i32 block_table and seqused, fp32 softmax",                   \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnBf16_h##hd##_gqa##gqa), NOTUNE,                                                 \
      nullptr, nullptr, cdna_rad_attn_qrow_h##hd##_gqa##gqa,                                   \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_fp8_h" #hd "_gqa" #gqa, "attn_paged_qrow", "attn",                      \
      "Wave64 paged attention with q read at its own row pitch (E4M3 cache)",                  \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, fp8_e4m3 kv_cache, optional f32 descales, fp32 softmax",                \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnFp8_h##hd##_gqa##gqa), NOTUNE,                                                  \
      nullptr, nullptr, cdna_rad_attn_qrow_h##hd##_gqa##gqa,                                   \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_ahead_bf16_h" #hd "_gqa" #gqa, "attn_paged_ahead", "attn",                   \
      "Wave64 non-causal paged attention with sliding window behind query (bf16 cache)",       \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q, kv_cache and out, i32 block_table and seqused, fp32 softmax",                   \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnBf16_h##hd##_gqa##gqa), NOTUNE,                                                 \
      nullptr, nullptr, cdna_rad_attn_ahead_h##hd##_gqa##gqa,                                  \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_ahead_fp8_h" #hd "_gqa" #gqa, "attn_paged_ahead", "attn",                    \
      "Wave64 non-causal paged attention with sliding window behind query (E4M3 cache)",       \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, fp8_e4m3 kv_cache, optional f32 descales, fp32 softmax",                \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnFp8_h##hd##_gqa##gqa), NOTUNE,                                                  \
      nullptr, nullptr, cdna_rad_attn_ahead_h##hd##_gqa##gqa,                                  \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_ahead_bf16_h" #hd "_gqa" #gqa, "attn_paged_qrow_ahead", "attn",         \
      "Wave64 non-causal pitched-q paged attention with sliding window behind query (bf16)",   \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q, kv_cache and out, i32 block_table and seqused, fp32 softmax",                   \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnBf16_h##hd##_gqa##gqa), NOTUNE,                                                 \
      nullptr, nullptr, cdna_rad_attn_qrow_ahead_h##hd##_gqa##gqa,                             \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_ahead_fp8_h" #hd "_gqa" #gqa, "attn_paged_qrow_ahead", "attn",          \
      "Wave64 non-causal pitched-q paged attention with sliding window behind query (E4M3)",   \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, fp8_e4m3 kv_cache, optional f32 descales, fp32 softmax",                \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnFp8_h##hd##_gqa##gqa), NOTUNE,                                                  \
      nullptr, nullptr, cdna_rad_attn_qrow_ahead_h##hd##_gqa##gqa,                             \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_i8_h" #hd "_gqa" #gqa, "attn_paged", "attn",                                 \
      "Wave64 paged attention over an int8 KV cache with per-token-head f16 scales",           \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, i8 kv_cache [blocks, kv_heads, 16, 2*hd+4], fp32 softmax",              \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnI8_h##hd##_gqa##gqa), NOTUNE,                                                   \
      nullptr, nullptr, cdna_rad_attn_win_h##hd##_gqa##gqa,                                    \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_i8_h" #hd "_gqa" #gqa, "attn_paged_qrow", "attn",                       \
      "Wave64 paged attention with q read at its own row pitch (int8 cache)",                  \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, i8 kv_cache [blocks, kv_heads, 16, 2*hd+4], fp32 softmax",              \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnI8_h##hd##_gqa##gqa), NOTUNE,                                                   \
      nullptr, nullptr, cdna_rad_attn_qrow_h##hd##_gqa##gqa,                                   \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_ahead_i8_h" #hd "_gqa" #gqa, "attn_paged_ahead", "attn",                     \
      "Wave64 non-causal paged attention with sliding window behind query (int8 cache)",       \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, i8 kv_cache [blocks, kv_heads, 16, 2*hd+4], fp32 softmax",              \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnI8_h##hd##_gqa##gqa), NOTUNE,                                                   \
      nullptr, nullptr, cdna_rad_attn_ahead_h##hd##_gqa##gqa,                                  \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged }, \
    { "attn_paged_qrow_ahead_i8_h" #hd "_gqa" #gqa, "attn_paged_qrow_ahead", "attn",           \
      "Wave64 non-causal pitched-q paged attention with sliding window behind query (int8)",   \
      "head_dim " #hd ", gqa " #gqa ", block_size 16; split-KV at decode",                     \
      "bf16 q and out, i8 kv_cache [blocks, kv_heads, 16, 2*hd+4], fp32 softmax",              \
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,                                                \
      ROW(cAttnI8_h##hd##_gqa##gqa), NOTUNE,                                                   \
      nullptr, nullptr, cdna_rad_attn_qrow_ahead_h##hd##_gqa##gqa,                             \
      cdna_rad_attn_win_h##hd##_gqa##gqa##_scratch, nullptr, nullptr, cdna_shape_attn_paged },

/* ================================================================== the rows */

static const RadKernelInfo kKernels[] = {
    { "rmsnorm_quant_fp8_bf16", "rmsnorm_quant_fp8", "quant",
      "optional residual add, RMS norm and per-group E4M3 quantiser in one pass",
      "group 128, n a multiple of 4; one workgroup per row",
      "bf16 x, optional residual, gain and optional out_bf16, fp8_e4m3 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cRmsQuantFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_rmsnorm_quant_fp8, nullptr, nullptr, nullptr,
      cdna_shape_rmsnorm_quant_fp8 },
    { "rmsnorm_had_quant_i8g_bf16", "rmsnorm_had_quant_i8g", "quant",
      "optional residual add, RMS norm, 128-wide Walsh-Hadamard, and per-(row, 128) int8 quantiser",
      "group 128, n a multiple of 128; one workgroup per row",
      "bf16 x, optional residual, gain and optional unrotated out_bf16, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_rmsnorm_had_quant_i8g },
    { "rmsnorm_had_quant_iq8r_bf16", "rmsnorm_had_quant_i8g", "quant",
      "optional residual add, RMS norm, 128-wide Walsh-Hadamard, and per-(row, 256) int8 quantiser (IQ8R)",
      "group 256, n a multiple of 256; one workgroup per row",
      "bf16 x, optional residual, gain and optional unrotated out_bf16, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cHadQuantIq8r), NOTUNE,
      nullptr, nullptr, cdna_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_rmsnorm_had_quant_i8g },
    { "gdn_kkt_solve_k128_c64", "gdn_kkt_solve", "gdn",
      "gdn chunk preamble: blocked 16->32->64 inverse with split-f16 MFMA merges",
      "head_k 128, chunk 64, varlen via cu, any H/Hg ratio",
      "bf16 k, f32 beta/gate, bf16 or f32 A",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnKktSolve), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_kkt_solve, nullptr, nullptr, nullptr, nullptr },
    { "gdn_chunk_scan_k128_v128_c64", "gdn_chunk_scan", "gdn",
      "gated delta net chunked scan, state resident in MFMA accumulators",
      "head_k 128, head_v 128, chunk 64, varlen via cu, optional h0/ht/state_idx",
      "bf16 q/k/v/o, bf16 or f32 A, f32 gate/beta, f32 or f16 state",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnChunkScan), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_chunk_scan, nullptr, nullptr, nullptr, nullptr },
    { "gdn_conv_recurrent_update_k128_v128_bf16", "gdn_conv_recurrent_update", "gdn",
      "gdn decode conv then recurrence, q/k/v staged in scratch (byte-identical to the pair)",
      "conv width 4, head_k/head_v 128; the two rows' own limits",
      "as gdn_conv_update_w4_h128_bf16 and gdn_recurrent_update_k128_v128_bf16",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnConvRecurrent), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_conv_recurrent_update, cdna_rad_gdn_conv_recurrent_update_scratch,
      nullptr, nullptr, nullptr },
    { "gdn_recurrent_update_k128_v128_bf16", "gdn_recurrent_update", "gdn",
      "gdn decode recurrence with the folded gated RMS norm; per_candidate and anchor state forms",
      "head_k/head_v 128, any value/key head ratio, padded paged state; anchor windows past 16 "
      "skipped on the device",
      "bf16 q/k/v/z/o, bf16 or f32 a/b, f32 A_log/dt_bias, f32 or f16 state, optional e4m3 o_q",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGdnRecurrent), NOTUNE,
      nullptr, nullptr, cdna_rad_gdn_recurrent_update, nullptr, nullptr, nullptr, nullptr },
    { "embed_lookup_iqr", "embed_lookup", "gemm",
      "embedding gather from a trellis table (IQR), each step's rows decoded from their run's "
      "codes, then each 128 rotated back by the unnormalised Hadamard; out-of-shard ids yield zero",
      "n_embd a multiple of 128",
      "i32 tokens, trellis wte (table or computed, bf16 or E4M3-under-f32 scales), bf16 x",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cEmbedIqr), NOTUNE,
      nullptr, nullptr, cdna_rad_embed_lookup_iqr, nullptr,
      cdna_layout_embed_iqr, cdna_relayout_embed_iqr, cdna_shape_embed_lookup,
      cdna_unrelayout_embed_iqr },
    { "quant_act_fp8_bf16", "quant_act_fp8", "quant",
      "symmetric per-(row, group) E4M3 activation quantiser: scale = amax / 448, 1 for all-zero",
      "group 128, n a multiple of 4; Wave64 butterfly reduction",
      "bf16 x, fp8_e4m3 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cQuantFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_quant_act_fp8, nullptr, nullptr, nullptr, cdna_shape_quant_act_fp8 },
    { "quant_act_i8g_bf16", "quant_act_i8g", "quant",
      "symmetric per-(row, group) int8 activation quantiser: scale = amax / 127, 1 for all-zero",
      "group 128, n a multiple of 4; row-major codes",
      "bf16 x, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cQuantI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_quant_act_i8g, nullptr, nullptr, nullptr, cdna_shape_quant_act_i8g },
    { "quant_act_i8g256_bf16", "quant_act_i8g", "quant",
      "symmetric per-(row, 256) int8 activation quantiser: scale = amax / 127, 1 for all-zero",
      "group 256, n a multiple of 4; row-major codes",
      "bf16 x, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cQuantI8g256), NOTUNE,
      nullptr, nullptr, cdna_rad_quant_act_i8g, nullptr, nullptr, nullptr, cdna_shape_quant_act_i8g },
    { "gated_quant_fp8_bf16", "gated_quant_fp8", "quant",
      "act(gate) * up over a fused [M, 2n] projection, then per-group E4M3 quantiser",
      "group 128, n a multiple of 128",
      "bf16 gate_up, fp8_e4m3 q, f32 scale, optional bf16 out_bf16",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGateQuantFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_gated_quant_fp8, nullptr, nullptr, nullptr,
      cdna_shape_gated_quant_fp8 },
    { "had_quant_act_i8g_bf16", "had_quant_act_i8g", "quant",
      "128-wide Walsh-Hadamard rotation on Wave64, then per-(row, 128) symmetric int8",
      "group 128, n a multiple of 128; row-major codes",
      "bf16 x, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cHadQuantI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_had_quant_act_i8g, nullptr, nullptr, nullptr,
      cdna_shape_quant_act_i8g },
    { "had_quant_act_iq8r_bf16", "had_quant_act_i8g", "quant",
      "128-wide Walsh-Hadamard rotation on Wave64, then per-(row, 256) symmetric int8 (IQ8R)",
      "group 256, n a multiple of 256; two 128-wide FWHT blocks per scale",
      "bf16 x, i8 q, f32 scale",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cHadQuantIq8r), NOTUNE,
      nullptr, nullptr, cdna_rad_had_quant_act_i8g, nullptr, nullptr, nullptr,
      cdna_shape_quant_act_i8g },
    { "gated_had_quant_i8g_bf16", "gated_had_quant_i8g", "quant",
      "act(gate) * up, 128-wide Walsh-Hadamard rotation, then per-(row, 128) symmetric int8",
      "group 128, n a multiple of 128; row-major codes",
      "bf16 gate_up, i8 q, f32 scale, optional bf16 out_bf16",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGatedHadQuantI8g), NOTUNE,
      nullptr, nullptr, cdna_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_gated_had_quant_i8g },
    { "gated_had_quant_iq8r_bf16", "gated_had_quant_i8g", "quant",
      "act(gate) * up, 128-wide Walsh-Hadamard rotation, then per-(row, 256) symmetric int8 (IQ8R)",
      "group 256, n a multiple of 256; two 128-wide FWHT blocks per scale",
      "bf16 gate_up, i8 q, f32 scale, optional bf16 out_bf16",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cGatedHadQuantIq8r), NOTUNE,
      nullptr, nullptr, cdna_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr,
      cdna_shape_gated_had_quant_i8g },
    { "dequant_fp8_bf16", "dequant", "quant",
      "y = q * scale from E4M3 codes and f32 group scales",
      "any n and group",
      "fp8_e4m3 q, f32 scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cDequantFp8), NOTUNE,
      nullptr, nullptr, cdna_rad_dequant, nullptr, nullptr, nullptr, cdna_shape_dequant },
    { "dequant_i8_bf16", "dequant", "quant",
      "y = q * scale from int8 codes and f32 group scales",
      "any n and group",
      "i8 q, f32 scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cDequantI8), NOTUNE,
      nullptr, nullptr, cdna_rad_dequant, nullptr, nullptr, nullptr, cdna_shape_dequant },
    { "gemm_nt_bf16_m16", "gemm_nt", "gemm",
      "a[M,K] @ b[N,K]^T at decode/verify heights (M <= 16) via Wave64 dot2_f32_f16",
      "M <= 16, K a multiple of 8; activations staged in LDS, weights streamed",
      "bf16 a, b and y, fp32 accumulation",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmM16), tGemmM16, NELEM(tGemmM16), nullptr,
      nullptr, nullptr, cdna_rad_gemm_nt_bf16_m16, nullptr, nullptr, nullptr, cdna_shape_gemm_nt },
    { "gemm_nt_f16_m16", "gemm_nt", "gemm",
      "a[M,K] @ b[N,K]^T at decode/verify heights (M <= 16) via Wave64 dot2_f32_f16",
      "M <= 16, K a multiple of 8; activations staged in LDS, weights streamed",
      "f16 a, b and y, fp32 accumulation",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmM16F16), tGemmM16, NELEM(tGemmM16), nullptr,
      nullptr, nullptr, cdna_rad_gemm_nt_bf16_m16, nullptr, nullptr, nullptr, cdna_shape_gemm_nt },
    { "gemm_nt_bf16_tiled", "gemm_nt", "gemm",
      "a[M,K] @ b[N,K]^T at prefill heights (M >= 17), 128x128 LDS tiles",
      "M >= 17, K a multiple of 32, N >= 8; 8x8 f32 accumulators per lane",
      "bf16 a, b and y, fp32 accumulation",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_TILED,
      ROW(cGemmNTTiled), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_bf16_tiled, nullptr, nullptr, nullptr, cdna_shape_gemm_nt },
    { "gemm_nt_bias_bf16", "gemm_nt_bias", "gemm",
      "y = res + act(a @ b^T + bias) via CDNA1 MFMA 16x16x16bf16_1k 64x64 tiled GEMM",
      "any M, N, K; optional gelu/gelu_tanh and residual add",
      "bf16 a, b, res and y, bf16 or f32 bias, fp32 accumulation",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cGemmNtBias), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_bias, nullptr, nullptr, nullptr, cdna_shape_gemm_nt_bias },
    { "attn_dense_bf16", "attn_dense", "attn",
      "unpaged varlen attention over cu_seqlens segments (vision and encoder towers)",
      "head_dim <= 512, any gqa, causal or non-causal, optional window and block",
      "bf16 q, k, v and out, i32 cu_seqlens, fp32 softmax",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cAttnDenseBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_dense, nullptr, nullptr, nullptr, cdna_shape_attn_dense },
    { "logits_gemm_bf16", "logits_gemm", "vocab",
      "logits[M, n_vocab] = x[M, n_embd] @ lm_head[n_vocab, n_embd]^T in f32",
      "M <= 16 skinny Wave64 dot2, M > 16 128x128 LDS tiled; supports plain bf16 and block/row-scaled E4M3 or int8 heads",
      "bf16 x, bf16 or joined E4M3/int8 lm_head, f32 logits",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cLogitsGemm), tImpl2, NELEM(tImpl2), impl_tune_valid,
      nullptr, nullptr, cdna_rad_logits_gemm_bf16, nullptr,
      cdna_layout_logits_head, cdna_relayout_logits_head, cdna_shape_logits_gemm },
    { "logits_gemm_vocab_iqr", "logits_gemm_vocab", "vocab",
      "the vocabulary-weighted IQR head: the input rotated by fwht128 and held at sixteen bits "
      "(hi and lo int8 planes a (token, 128)), each class's computed-trellis rows decoded where "
      "they are read (the gemm_nt_q_iqr kernels), f32 logits written at each row's id",
      "any M; n_embd a multiple of 128; each class a multiple of its trellis run",
      "bf16 x, classes of tcq_code=mad codes under one f32 scale a row, f32 logits",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY, ROW(cLogitsVocabIqr), NOTUNE,
      nullptr, nullptr, cdna_rad_logits_gemm_vocab_iqr, cdna_rad_logits_gemm_vocab_iqr_scratch,
      cdna_layout_vocab_iqr, cdna_relayout_vocab_iqr, nullptr, cdna_unrelayout_vocab_iqr },
    { "attn_cross_bf16", "attn_cross", "attn",
      "unpaged varlen cross attention, keys a run of their own per entry (cu_k), MFMA flash attention",
      "head_dim 64/128/192/256, any gqa, causal or non-causal (from each run's start)",
      "bf16 q, k, v and out, i32 cu_seqlens and cu_k, f16 MFMA products, fp32 softmax",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cAttnCrossBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_cross, nullptr, nullptr, nullptr, cdna_shape_attn_cross },
    { "attn_dense_mfma_bf16", "attn_dense", "attn",
      "unpaged varlen attention over cu_seqlens segments, MFMA flash attention (scalar fallback)",
      "head_dim 64/128/192/256 MFMA without window/block/cu_div; else the scalar kernel (head_dim <= 512)",
      "bf16 q, k, v and out, i32 cu_seqlens, f16 MFMA products, fp32 softmax",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ATTN_DECODE,
      ROW(cAttnDenseBf16), NOTUNE,
      nullptr, nullptr, cdna_rad_attn_dense_mfma, nullptr, nullptr, nullptr, cdna_shape_attn_dense },
    { "conv2d_nhwc_bf16", "conv2d_nhwc", "conv",
      "an image convolution as an implicit GEMM on the bf16 MFMA over (tap, cin), the weight read as "
      "stored ([cout][cin][k][k]); nearest-2x upsampling, same/down/causal padding and stride folded "
      "into per-thread receptive-field offsets",
      "k 1 or 3 with cin % 8 == 0: 128 or 256 pixels x 192/128/96/64/16 output channels a block, "
      "8 (k 3) or 32 (k 1) input channels a K stage; anything else a direct kernel; x and y row "
      "pitches honoured (y may be a column slice)",
      "bf16 image, weight and bias, fp32 accumulate, bias after the product, one RTNE rounding",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_ONLY,
      ROW(cConvNhwc), NOTUNE,
      nullptr, nullptr, cdna_rad_conv2d_nhwc, nullptr, nullptr, nullptr, cdna_shape_conv2d_nhwc },
    { "gemm_nt_q_i8a8_m16", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 GEMM for i8a8 and i8a8h at M <= 64 (group 128)",
      "M <= 64, group 128, K a multiple of 128; 4 waves per block (16x64 output tile)",
      "i8 a with f32 a_scale [M, K/128], i8 b with bf16/f16/f32 b_scale [N, K/128], bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQI8a8M16), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_i8a8_m16, nullptr,
      cdna_layout_gemm_nt_q_i8_rowmajor, cdna_relayout_gemm_nt_q_i8_rowmajor, cdna_shape_gemm_nt_q_i8a8 },
    { "gemm_nt_q_i8a8_tiled", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 64x64 tiled GEMM for i8a8 and i8a8h at M >= 65 (group 128)",
      "M >= 65, group 128, K a multiple of 128; 64x64 block tile",
      "i8 a with f32 a_scale [M, K/128], i8 b with bf16/f16/f32 b_scale [N, K/128], bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_TILED,
      ROW(cGemmQI8a8Tiled), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_i8a8_tiled, nullptr,
      cdna_layout_gemm_nt_q_i8_rowmajor, cdna_relayout_gemm_nt_q_i8_rowmajor, cdna_shape_gemm_nt_q_i8a8 },
    { "gemm_nt_q_iq8r_m16", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 GEMM for i8a8 and i8a8h at M <= 64 (group 256, IQ8R)",
      "M <= 64, group 256, K a multiple of 256; 4 waves per block (16x64 output tile)",
      "i8 a with f32 a_scale [M, K/256], i8 b with plain or two-level b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQIq8rM16), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_i8a8_m16, nullptr,
      cdna_layout_gemm_nt_q_i8_rowmajor, cdna_relayout_gemm_nt_q_i8_rowmajor, cdna_shape_gemm_nt_q_i8a8 },
    { "gemm_nt_q_iq8r_tiled", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 64x64 tiled GEMM for i8a8 and i8a8h at M >= 65 (group 256, IQ8R)",
      "M >= 65, group 256, K a multiple of 256; 64x64 block tile",
      "i8 a with f32 a_scale [M, K/256], i8 b with plain or two-level b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_TILED,
      ROW(cGemmQIq8rTiled), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_i8a8_tiled, nullptr,
      cdna_layout_gemm_nt_q_i8_rowmajor, cdna_relayout_gemm_nt_q_i8_rowmajor, cdna_shape_gemm_nt_q_i8a8 },
    { "gemm_nt_q_iqr", "gemm_nt_q", "gemm",
      "IQR-V3/V4 computed-trellis weight (tcq_code=mad) decoded where it is read, against the "
      "rotated int8 activation: M <= 4 a decode-and-dot GEMV, M >= 5 a 128-row MFMA 16x16x16i8 "
      "tile over weights decoded into LDS",
      "any M, group 128, K a multiple of 128, N a multiple of 16 and of the trellis run",
      "i8 a with f32 a_scale [M, K/128], trellis codes (2 to 7 bits, L 16) under one f32 scale a "
      "row and a factor a 128-K block or a bf16 scale a (row, 128), bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQIqr), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_iqr, cdna_rad_gemm_nt_q_iqr_scratch,
      cdna_layout_gemm_nt_q_iqr, cdna_relayout_gemm_nt_q_iqr, cdna_shape_gemm_nt_q_i8a8,
      cdna_unrelayout_gemm_nt_q_iqr },
    { "gemm_nt_q_gated_iqr", "gemm_nt_q_gated", "gemm",
      "gemm_nt_q_iqr over the [2n, K] gate_up weight into scratch, then gated_had_quant_i8g "
      "over it (the pair it replaces, back to back)",
      "any M, group 128, K a multiple of 128, N a multiple of 256",
      "i8 a with f32 a_scale, IQR trellis b and b_scale, i8 q with f32 scale [M, n/128], "
      "optional bf16 out",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQGatedIqr), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_gated_iqr, cdna_rad_gemm_nt_q_gated_iqr_scratch,
      cdna_layout_gemm_nt_q_iqr, cdna_relayout_gemm_nt_q_iqr, nullptr,
      cdna_unrelayout_gemm_nt_q_iqr },
    { "gemm_nt_q_mxfp4a8", "gemm_nt_q", "gemm",
      "OCP-MXFP4 weight against quant_act_fp8's E4M3 activation: both decoded to f16, two "
      "16x16x16 f16 MFMAs a 32-K group folded in f32 at the group's E8M0 and the activation's scale",
      "any M, group 32, K a multiple of 128; 16x64 output tile",
      "fp8_e4m3 a with f32 a_scale [M, K/128], fp4_e2m1 b with e8m0 b_scale [N, K/32], bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQMxfp4a8), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_mxfp4a8, nullptr,
      cdna_layout_gemm_nt_q_mxfp4, nullptr, nullptr },
    { "gemm_nt_q_w4a16asym_m64", "gemm_nt_q", "gemm",
      "asymmetric 4-bit weight against bf16 activation (M <= 4 fast vector dot, M <= 64 MFMA 16x16x16f16)",
      "M <= 64, group 128, K a multiple of 128",
      "bf16 a, u4 b, joined (scale, zero) b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQW4a16M64), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_w4a16_m64, nullptr,
      cdna_layout_gemm_nt_q_w4, cdna_relayout_gemm_nt_q_w4, nullptr },
    { "gemm_nt_q_w4a8i8_tiled", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 64x64 tiled GEMM for asymmetric 4-bit weight against per-group i8 activation",
      "M >= 1, group 128, K a multiple of 128",
      "i8 a with f32 a_scale [M, K/128], u4 b, joined (scale, zero) b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_TILED,
      ROW(cGemmQW4a8i8), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_w4a8i8, nullptr,
      cdna_layout_gemm_nt_q_w4, cdna_relayout_gemm_nt_q_w4, nullptr },
    { "gemm_nt_q_w2a8_mfma", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16i8 GEMM for 2-bit asymmetric draft head against quant_act_i8 activation",
      "M >= 1, group 128, K a multiple of 128",
      "step-ordered i8 a with f32 a_scale [M] and a_sum [K/128, Mpad], u2 b, joined (scale, zero) b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_M16,
      ROW(cGemmQW2a8), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_w2a8, nullptr,
      cdna_layout_gemm_nt_q_w4, cdna_relayout_gemm_nt_q_w4, nullptr },
    { "gemm_nt_q_fp8a16_m16", "gemm_nt_q", "gemm",
      "bf16 activation against block-scaled E4M3 weight at decode heights (M <= 8)",
      "M <= 8, group 128, K a multiple of 128",
      "bf16 a, fp8_e4m3 b, bf16/f16/f32 b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_FP8_M16,
      ROW(cGemmQFp8a16), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_fp8a16_m1, nullptr,
      cdna_layout_gemm_nt_q_fp8_rowmajor, nullptr, cdna_shape_gemm_nt_q_fp8 },
    { "gemm_nt_q_fp8a8_m16", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16f16 GEMM for E4M3 activation and weight at M <= 16",
      "M <= 16, group 128, K a multiple of 128",
      "fp8_e4m3 a and b, f32 a_scale, bf16/f16/f32 b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_FP8_M16,
      ROW(cGemmQFp8a8M16), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_fp8a8_m16, nullptr,
      cdna_layout_gemm_nt_q_fp8_rowmajor, nullptr, cdna_shape_gemm_nt_q_fp8 },
    { "gemm_nt_q_fp8a8_tiled", "gemm_nt_q", "gemm",
      "CDNA1 MFMA 16x16x16f16 GEMM for E4M3 activation and weight at M >= 17",
      "M >= 17, group 128, K a multiple of 128",
      "fp8_e4m3 a and b, f32 a_scale, bf16/f16/f32 b_scale, bf16 y",
      RAD_DOMAIN_DEVICE, CDNA_PRIO_GEMM_FP8_TILED,
      ROW(cGemmQFp8a8Tiled), NOTUNE,
      nullptr, nullptr, cdna_rad_gemm_nt_q_fp8a8_tiled, nullptr,
      cdna_layout_gemm_nt_q_fp8_rowmajor, nullptr, cdna_shape_gemm_nt_q_fp8 },
    CDNA_ATTN_ROWS(128, 1)
    CDNA_ATTN_ROWS(128, 2)
    CDNA_ATTN_ROWS(128, 4)
    CDNA_ATTN_ROWS(128, 8)
    CDNA_ATTN_ROWS(128, 6)
    CDNA_ATTN_ROWS(128, 12)
    CDNA_ATTN_ROWS(128, 16)
    CDNA_ATTN_ROWS(256, 1)
    CDNA_ATTN_ROWS(256, 2)
    CDNA_ATTN_ROWS(256, 4)
    CDNA_ATTN_ROWS(256, 8)
    CDNA_ATTN_ROWS(256, 6)
    CDNA_ATTN_ROWS(256, 12)
    CDNA_ATTN_ROWS(256, 16)
    CDNA_ATTN_ROWS(512, 1)
    CDNA_ATTN_ROWS(512, 2)
    CDNA_ATTN_ROWS(512, 4)
    CDNA_ATTN_ROWS(512, 8)
    CDNA_ATTN_ROWS(512, 16)
};

#undef CDNA_ATTN_ROWS

/* ================================================================== plugin exports */

static const RadKernelSchemaSubset& plugin_schemas(void)
{
    static const RadKernelSchemaSubset sub =
        rad_build_kernel_schema_subset(kKernels, NELEM(kKernels));
    return sub;
}

extern "C" int rad_kernel_schema_count(void)
{
    return plugin_schemas().count;
}

extern "C" const RadOpSchema* rad_kernel_schema_at(int i)
{
    const RadKernelSchemaSubset& sub = plugin_schemas();
    if (i < 0 || i >= sub.count) return nullptr;
    return sub.items[i];
}

extern "C" int rad_kernel_count(void)
{
    return NELEM(kKernels);
}

extern "C" const RadKernelInfo* rad_kernel_at(int i)
{
    if (i < 0 || i >= rad_kernel_count()) return nullptr;
    return &kKernels[i];
}

extern "C" int rad_kernel_concurrent(int i)
{
    const RadKernelInfo* k = rad_kernel_at(i);
    if (!k) return 0;
    return k->scratch == nullptr;
}

static const RadPluginInfo kInfo = {
    RAD_PLUGIN_KERNEL,
    "libcdna",
    "0.1.0",
    "the AMD CDNA (gfx908, Instinct MI100) Wave64 kernel library: paged/dense/cross attention, "
    "gated delta net, fp8 and Wave64 Walsh-Hadamard int8 quantisers, MFMA conv2d, and CDNA1 "
    "MFMA 16x16x16 / dot2 GEMMs across bf16, fp8, i8a8/i8a8h, w4a16/w4a8i8, w2a8, mxfp4 and IQR",
    CDNA_BUILD_TARGET,
};

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
extern "C" int rad_plugin_uses_generic(void) { return 1; }

extern "C" int rad_plugin_open(void)
{
    const char* root = "/sys/class/kfd/kfd/topology/nodes";
    DIR* d = opendir(root);
    if (!d) return RAD_E_UNSUPPORTED;
    /* Only a gfx908 card (gfx_target_version 90008): the code objects are built for it alone, and
     * gfx906 (MI50/60) has no matrix cores, gfx90a (MI200) a different MFMA set. */
    bool gfx908 = false;
    while (const dirent* e = readdir(d)) {
        if (e->d_name[0] == '.') continue;
        const std::string path = std::string(root) + "/" + e->d_name + "/properties";
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) continue;
        char key[64];
        unsigned long long v = 0;
        while (std::fscanf(f, "%63s %llu", key, &v) == 2)
            if (!std::strcmp(key, "gfx_target_version") && v == 90008ull)
                gfx908 = true;
        std::fclose(f);
    }
    closedir(d);
    return gfx908 ? RAD_OK : RAD_E_UNSUPPORTED;
}
