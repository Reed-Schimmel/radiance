// r2d_qk_norm_rope.hip -- qk_norm_rope (neox, the register layout) with one wave per (row, head).
//
// docs/OPS.md's qk_norm_rope over a fused [q heads | k heads | v heads] row, in place: each q and k
// head is RMS-normed against its gain and rounded to bf16, then NeoX-rotated over `rotary_dim`;
// with `v_norm` each v head is RMS-normed at unit gain and not rotated.
//
// libgeneric's qk_norm_rope_kernel (gen_encoder_bf16.hip) runs one 256-thread workgroup per row,
// each wave walking heads 8 apart. At decode a step has a handful of rows, so a handful of
// workgroups do all of it: at Gemma 4's sliding-layer shape (16 q + 8 k + 8 v heads of 256) that is
// 14.5 us a call at 1-16 rows on a V620, and the op runs about 36 times a decode step (25 sliding
// layers of the verify pass plus the drafter's). This kernel spreads the same work over (row, head
// group): a workgroup is 4 waves and each wave owns one head, so a 7-row step is 56 workgroups
// instead of 7, 6.3 us a call. Each workgroup builds the row's sin/cos itself, so past ~1024 rows
// libgeneric's workgroup a row is the faster, and the row stops at 1024.
//
// What a wave does to its head is libgeneric's MODE 0 line for line: lane l holds elements
// l, l+32, ... (kR2dQkMaxE of them), the sum of squares is the same xor butterfly, the scale is
// 1/sqrtf(ss/head_dim + eps), the normed value is rounded to bf16 before the rotation, and the
// rotation pairs (j, j + rot/64) with the same products. Each workgroup computes the row's sin/cos
// into LDS with the same expressions (powf ladder, sincosf). Both units compile -ffp-contract=off
// (cmake/RadAddPlugin.cmake), so the output is the same bytes as libgeneric's; r2d_selftest's
// qk_norm_rope case checks it against libgeneric's row.
//
// Served: up to 1024 rows, mode neox with rotary_dim / 2 a multiple of 32, head_dim a multiple of
// 32 up to 1024, bf16 qkv, bf16 or f32 gains (or none), i32 or f32 positions, any row pitch.
// Chained at M <= 64 where the engine asks (libgeneric also requires the card to be gfx1030 itself;
// libgfx1030's chained rows take every card it loads on). The row's constraints say so at declare; gptj, the section modes, rotary_dim 0 and a rotary_dim whose
// half is not whole slices stay with libgeneric, which serves them in its other kernels.
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_chain.h"
#include "r2d_emit.h"
#include "r2d_common.h"
#include <cstdint>
#include <cstring>
#include <cmath>

namespace {

constexpr uint32_t kR2dQkWaves   = 4;                  // heads a workgroup, one wave each
constexpr uint32_t kR2dQkThreads = 32 * kR2dQkWaves;
constexpr uint32_t kR2dQkMaxHalf = 512;                // rotary pairs a head (rotary_dim <= 1024)
constexpr int      kR2dQkMaxE    = 32;                 // elements a lane: head_dim up to 1024

__device__ __forceinline__ float qk_bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

// Round to nearest even, NaN kept quiet: libgeneric's gen_f2bf.
__device__ __forceinline__ uint16_t qk_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float qk_wave_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// A norm gain element, bf16 or (w_f32) f32; an absent gain is one, without `wadd`.
__device__ __forceinline__ float qk_gain(const void* w, uint32_t e, int w_f32, float wadd) {
    if (!w) return 1.0f;
    return (w_f32 ? ((const float*)w)[e] : qk_bf2f(((const uint16_t*)w)[e])) + wadd;
}

__device__ __forceinline__ float qk_pos(const void* pos, int pos_f32, size_t i) {
    return pos_f32 ? ((const float*)pos)[i] : (float)((const int*)pos)[i];
}

// CH `r4dchain` is the chained form (r2d_chain.h), at decode heights: it waits for the launch in
// front inside the kernel, and every thread reaches the add (no early return).
template <class CH>
__global__ __launch_bounds__(kR2dQkThreads) void r2d_qk_norm_rope_kernel(
    uint16_t* __restrict__ qkv, const void* __restrict__ pos, const void* __restrict__ qw,
    const void* __restrict__ kw, uint32_t head_dim, uint32_t n_head, uint32_t n_head_kv,
    uint32_t rot, int v_norm, float theta, float eps, float rscale, float wadd, uint32_t ld,
    int w_f32, int pos_f32) {
    __shared__ float cs_s[kR2dQkMaxHalf], sn_s[kR2dQkMaxHalf];
    if constexpr (CH::on) r2d_chain_wait();
    const uint32_t m = blockIdx.x;
    const uint32_t n_rope = n_head + n_head_kv;
    const uint32_t n_norm = n_rope + (v_norm ? n_head_kv : 0);
    const uint32_t half = rot / 2;
    uint16_t* row = qkv + (size_t)m * ld;
    const float div = rscale != 0.0f ? rscale : 1.0f;

    {
        const float p = qk_pos(pos, pos_f32, m) / div;
        for (uint32_t i = threadIdx.x; i < half; i += kR2dQkThreads) {
            const float inv = 1.0f / powf(theta, (float)(2 * i) / (float)rot);
            sincosf(p * inv, &sn_s[i], &cs_s[i]);
        }
    }
    __syncthreads();

    const uint32_t lane = threadIdx.x & 31;
    const uint32_t hh = blockIdx.y * kR2dQkWaves + (threadIdx.x >> 5);
    if (hh < n_norm) {
        const int E = (int)(head_dim / 32);
        uint16_t* h = row + hh * head_dim;
        float x[kR2dQkMaxE];
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < kR2dQkMaxE; ++j)
            if (j < E) { x[j] = qk_bf2f(h[lane + 32u * (uint32_t)j]); ss += x[j] * x[j]; }
        ss = qk_wave_sum32(ss);
        const float sc = 1.0f / sqrtf(ss / (float)head_dim + eps);
        const bool is_v = hh >= n_rope;
        const void* w = hh < n_head ? qw : kw;
#pragma unroll
        for (int j = 0; j < kR2dQkMaxE; ++j)
            if (j < E) {
                const float g = is_v ? 1.0f : qk_gain(w, lane + 32u * (uint32_t)j, w_f32, wadd);
                x[j] = qk_bf2f(qk_f2bf(x[j] * sc * g));
            }
        if (!is_v) {
            const int hj = (int)(half / 32);
#pragma unroll
            for (int j = 0; j < kR2dQkMaxE / 2; ++j)
                if (j < hj) {
                    const uint32_t i = lane + 32u * (uint32_t)j;
                    const float x0 = x[j], x1 = x[j + hj];
                    x[j]      = x0 * cs_s[i] - x1 * sn_s[i];
                    x[j + hj] = x0 * sn_s[i] + x1 * cs_s[i];
                }
        }
#pragma unroll
        for (int j = 0; j < kR2dQkMaxE; ++j)
            if (j < E) h[lane + 32u * (uint32_t)j] = qk_f2bf(x[j]);
    }
    if constexpr (CH::on) r2d_chain_done();
}

enum { QN_QKV = 0, QN_POS, QN_QW, QN_KW };

}  // namespace

/* The RadArgs entry. Every refusal here is one libgeneric's qk_norm_rope makes for the same
 * call, or a form the row's constraints already keep away (mode, rotary_dim, head_dim), so a call
 * that resolved to this row at declare is not refused at issue for a reason libgeneric would have
 * served. One exception: positions [M, 1] whose rows are not adjacent (stride[0] != 1).
 * libgeneric checks only stride[1] there and reads them as adjacent; this row refuses them. */
extern "C" int r2d_rad_qk_norm_rope(const RadArgs* a, RadStream s) {
    const RadTensor* qkv = r2d_opt(a, QN_QKV);
    const RadTensor* pos = r2d_opt(a, QN_POS);
    const RadTensor* qw  = r2d_opt(a, QN_QW);
    const RadTensor* kw  = r2d_opt(a, QN_KW);
    if (!qkv || !pos) return R2D_NO(RAD_E_INVAL);
    if (qkv->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    const RadTensor* w0 = qw ? qw : kw;
    if (w0 && ((w0->dtype != RAD_BF16 && w0->dtype != RAD_F32) ||
               (qw && kw && kw->dtype != qw->dtype)))
        return R2D_NO(RAD_E_DTYPE);
    if ((qw && !r2d_contig(qw)) || (kw && !r2d_contig(kw))) return R2D_NO(RAD_E_STRIDE);
    if (const char* md = r2d_gets(a, "mode"))
        if (std::strcmp(md, "neox")) return R2D_NO(RAD_E_UNSUPPORTED);
    const long long hd  = r2d_geti_or(a, "head_dim", 0);
    const long long nh  = r2d_geti_or(a, "n_head", 0);
    const long long nkv = r2d_geti_or(a, "n_head_kv", 0);
    const long long rot = r2d_geti_or(a, "rotary_dim", hd);
    if (hd <= 0 || nh <= 0 || nkv <= 0 || (qw && r2d_numel(qw) < hd) || (kw && r2d_numel(kw) < hd))
        return R2D_NO(RAD_E_SHAPE);
    if (hd > 32 * kR2dQkMaxE || hd % 32 || rot <= 0 || rot > hd || (rot / 2) % 32 ||
        rot / 2 > (long long)kR2dQkMaxHalf)
        return R2D_NO(RAD_E_SHAPE);
    if (pos->dtype != RAD_I32 && pos->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    /* The kernel reads the positions one after another: [1, M] steps along stride[1], [M, 1]
     * along stride[0]. */
    if (pos->rank == 2 ? pos->stride[pos->shape[0] == 1 ? 1 : 0] != 1 : !r2d_contig(pos))
        return R2D_NO(RAD_E_STRIDE);
    /* neox turns by one position a row: [M], or [1, M] / [M, 1]. */
    if (pos->rank >= 2 && pos->shape[0] != 1 && pos->shape[pos->rank - 1] != 1)
        return R2D_NO(RAD_E_SHAPE);
    const long long M = r2d_numel(pos);
    const long long width = (nh + 2 * nkv) * hd;
    long long Mq = 0;
    const long long ld = r2d_rows_pitch(qkv, width, &Mq);
    if (ld < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mq < M) return R2D_NO(RAD_E_SHAPE);

    const long long n_norm = nh + nkv + (r2d_geti_or(a, "v_norm", 0) ? nkv : 0);
    const uint32_t gy = (uint32_t)((n_norm + kR2dQkWaves - 1) / kR2dQkWaves);
    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
    const int w_f32 = w0 && w0->dtype == RAD_F32 ? 1 : 0;
    const int pos_f32 = pos->dtype == RAD_F32 ? 1 : 0;
#define R2D_QN_E(CH_)                                                                            \
    R2D_EMIT(s, (r2d_qk_norm_rope_kernel<CH_>), dim3((uint32_t)M, gy), dim3(kR2dQkThreads), 0,  \
             (uint16_t*)r2d_wp(qkv), r2d_p(pos), r2d_p(qw), r2d_p(kw), (uint32_t)hd,            \
             (uint32_t)nh, (uint32_t)nkv, (uint32_t)rot, (int)r2d_geti_or(a, "v_norm", 0),      \
             (float)r2d_getf(a, "theta", 10000.0), (float)r2d_getf(a, "eps", 1e-6),             \
             (float)r2d_getf(a, "scale", 1.0), (float)r2d_getf(a, "wadd", 0.0), (uint32_t)ld,   \
             w_f32, pos_f32)
    const int rc = chain ? R2D_QN_E(r4dchain) : R2D_QN_E(R2dUnchained);
#undef R2D_QN_E
    return rc;
}
