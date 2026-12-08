/* cdna_filter_ops.hip -- the image filters' (upscalers') elementwise and layout ops for AMD CDNA1
 * (gfx908, Instinct MI100, Wave64). libref/ref_gen.cpp states each op; these follow it with f32
 * arithmetic, each product and sum correctly rounded (the pragma below, besides the build's
 * -ffp-contract=off), and one rounding to the output's dtype, so results match libref's bits.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

#include <cstring>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"

#pragma clang fp contract(off)

namespace {

enum : int { kAT = 256 };

/* An element of a bf16 or f32 operand, read as f32; stored rounded to its dtype. */
__device__ __forceinline__ float ld1(const uint16_t* p, size_t i) { return bf16_to_f32(p[i]); }
__device__ __forceinline__ float ld1(const float* p, size_t i) { return p[i]; }
__device__ __forceinline__ void st1(uint16_t* p, size_t i, float v) { p[i] = f32_to_bf16(v); }
__device__ __forceinline__ void st1(float* p, size_t i, float v) { p[i] = v; }

/* ================================================================== add_scaled, pixel_unshuffle
 * ESRGAN's: a residual added at a scale, y = rd(a + alpha b) (f32 product and sum), and torch's
 * pixel_unshuffle with channels innermost (libref's ref_pixel_unshuffle), a copy. */
template <typename TA, typename TB, typename TY>
__global__ __launch_bounds__(kAT) void add_scaled_kernel(
    const TA* __restrict__ a, const TB* __restrict__ b, TY* y, long long total, int n, float alpha,
    long long a_ld, long long b_ld, long long y_ld)
{
    const long long i = (long long)blockIdx.x * kAT + threadIdx.x;
    if (i >= total) return;
    const long long r = i / n;
    const int c = (int)(i - r * n);
    const float v = __fadd_rn(ld1(a, (size_t)(r * a_ld + c)), __fmul_rn(alpha, ld1(b, (size_t)(r * b_ld + c))));
    st1(y, (size_t)(r * y_ld + c), v);
}

/* A thread an output element: pixel (oy, ox), channel (c r + i) r + j. */
template <typename TX, typename TY>
__global__ __launch_bounds__(kAT) void pixel_unshuffle_kernel(
    const TX* __restrict__ x, TY* __restrict__ y, int C, int r, int Wo, long long total,
    long long x_ld, long long y_ld)
{
    const long long t = (long long)blockIdx.x * kAT + threadIdx.x;
    if (t >= total) return;
    const int Co = C * r * r;
    const long long pix = t / Co;
    const int co = (int)(t - pix * Co);
    const long long oy = pix / Wo, ox = pix - oy * Wo;
    const int c = co / (r * r), ij = co - c * r * r, i = ij / r, j = ij - i * r;
    st1(y, (size_t)(oy * y_ld + ox * Co + co), ld1(x, (size_t)((oy * r + i) * x_ld + (ox * r + j) * C + c)));
}

/* pixel_shuffle: a thread an output element, (oy r + i, ox r + j, c). */
template <typename TX, typename TR, typename TY>
__global__ __launch_bounds__(kAT) void pixel_shuffle_kernel(
    const TX* __restrict__ x, const TR* __restrict__ res, TY* __restrict__ y, int C, int r, int W,
    long long total, long long x_ld, long long r_ld, long long y_ld)
{
    const long long t = (long long)blockIdx.x * kAT + threadIdx.x;
    if (t >= total) return;
    const long long Wo = (long long)W * r;
    const long long py = t / (Wo * C), rem = t - py * Wo * C;
    const long long px = rem / C;
    const int c = (int)(rem - px * C);
    const long long oy = py / r, ox = px / r;
    const int i = (int)(py - oy * r), j = (int)(px - ox * r);
    float v = ld1(x, (size_t)(oy * x_ld + ox * C * r * r + (c * r + i) * r + j));
    if (res) v = __fadd_rn(v, ld1(res, (size_t)(oy * r_ld + ox * C + c)));
    st1(y, (size_t)(py * y_ld + px * C + c), v);
}

/* ================================================================== host helpers */
inline int st_of(hipError_t e) { return e == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE); }
inline unsigned blocks_for(long long total) { return (unsigned)((total + kAT - 1) / kAT); }
inline hipStream_t hs(RadStream s) { return (hipStream_t)(uintptr_t)s; }
inline bool is_bf16(const RadTensor* t) { return t && t->dtype == RAD_BF16; }
/* bf16 or f32 */
inline bool is_fl(const RadTensor* t) { return t && (t->dtype == RAD_BF16 || t->dtype == RAD_F32); }

/* The rows of an operand read as [rows, n] and its row pitch, or false. */
inline bool rows_of(const RadTensor* t, long long n, long long* rows, long long* ld)
{
    *ld = cdna_rows_pitch(t, n, rows);
    return *ld >= 0;
}

}  // namespace

/* add_scaled: a, b, y; bf16 or f32 each; y may be a or b. */
extern "C" int cdna_rad_add_scaled(const RadArgs* a, RadStream s)
{
    const RadTensor *A = cdna_opt(a, 0), *B = cdna_opt(a, 1), *Y = cdna_opt(a, 2);
    if (!A || !B || !Y) return CDNA_NO(RAD_E_INVAL);
    if (!is_fl(A) || !is_fl(B) || !is_fl(Y)) return CDNA_NO(RAD_E_DTYPE);
    const long long n = cdna_geti_or(a, "n", 0);
    if (n <= 0 || n >= (1ll << 31)) return CDNA_NO(RAD_E_SHAPE);
    long long ra = 0, al = 0, rb = 0, bl = 0, ry = 0, yl = 0;
    if (!rows_of(A, n, &ra, &al) || !rows_of(B, n, &rb, &bl) || !rows_of(Y, n, &ry, &yl))
        return CDNA_NO(RAD_E_STRIDE);
    if (ry <= 0 || ra < ry || rb < ry) return CDNA_NO(RAD_E_SHAPE);
    const float alpha = (float)cdna_getf_or(a, "alpha", 1.0);
    const long long total = ry * n;
    const dim3 grid(blocks_for(total));
    if (is_bf16(A) && is_bf16(B) && is_bf16(Y))
        CDNA_KLAUNCH((add_scaled_kernel<uint16_t, uint16_t, uint16_t>), grid, dim3(kAT), hs(s),
                     (const uint16_t*)A->data, (const uint16_t*)B->data, (uint16_t*)Y->data, total,
                     (int)n, alpha, al, bl, yl);
    else if (!is_bf16(A) && !is_bf16(B) && !is_bf16(Y))
        CDNA_KLAUNCH((add_scaled_kernel<float, float, float>), grid, dim3(kAT), hs(s),
                     (const float*)A->data, (const float*)B->data, (float*)Y->data, total, (int)n,
                     alpha, al, bl, yl);
    else
        return CDNA_NO(RAD_E_DTYPE);
    return st_of(hipGetLastError());
}

/* pixel_unshuffle: x [H, W * C] bf16 or f32 (rows at their pitch), y [H / r, (W / r) C r r]
 * bf16 or f32. */
extern "C" int cdna_rad_pixel_unshuffle(const RadArgs* a, RadStream s)
{
    const RadTensor *x = cdna_opt(a, 0), *y = cdna_opt(a, 1);
    if (!x || !y) return CDNA_NO(RAD_E_INVAL);
    if (!is_fl(x) || !is_fl(y)) return CDNA_NO(RAD_E_DTYPE);
    const long long C = cdna_geti_or(a, "C", 0), r = cdna_geti_or(a, "r", 0);
    if (C <= 0 || r <= 0 || x->rank != 2 || x->shape[1] % C) return CDNA_NO(RAD_E_SHAPE);
    if (x->stride[1] != 1 || x->stride[0] < x->shape[1]) return CDNA_NO(RAD_E_STRIDE);
    const long long H = x->shape[0], W = x->shape[1] / C;
    if (H <= 0 || W <= 0 || H % r || W % r) return CDNA_NO(RAD_E_SHAPE);
    const long long Ho = H / r, Wo = W / r, Co = C * r * r;
    long long ry = 0, yl = 0;
    if (!rows_of(y, Wo * Co, &ry, &yl)) return CDNA_NO(RAD_E_STRIDE);
    if (ry != Ho) return CDNA_NO(RAD_E_SHAPE);
    const long long total = Ho * Wo * Co;
#define CDNA_PU(TX, TY)                                                                            \
    CDNA_KLAUNCH((pixel_unshuffle_kernel<TX, TY>), dim3(blocks_for(total)), dim3(kAT), hs(s),    \
                 (const TX*)x->data, (TY*)y->data, (int)C, (int)r, (int)Wo, total, x->stride[0], yl)
    if (is_bf16(x)) { if (is_bf16(y)) CDNA_PU(uint16_t, uint16_t); else CDNA_PU(uint16_t, float); }
    else            { if (is_bf16(y)) CDNA_PU(float, uint16_t);    else CDNA_PU(float, float); }
#undef CDNA_PU
    return st_of(hipGetLastError());
}

/* pixel_shuffle: x [H, W * C r r], res [H, W * C]?, y [H r, W r C]; bf16 or f32 each. */
extern "C" int cdna_rad_pixel_shuffle(const RadArgs* a, RadStream s)
{
    if (a->n_t < 3) return CDNA_NO(RAD_E_INVAL);
    const RadTensor *x = cdna_opt(a, 0), *res = cdna_opt(a, 1), *y = cdna_opt(a, 2);
    if (!x || !y) return CDNA_NO(RAD_E_INVAL);
    if (!is_fl(x) || !is_fl(y) || (res && !is_fl(res))) return CDNA_NO(RAD_E_DTYPE);
    const long long C = cdna_geti_or(a, "C", 0), r = cdna_geti_or(a, "r", 0);
    if (C <= 0 || r <= 0 || x->rank != 2 || x->shape[1] % (C * r * r)) return CDNA_NO(RAD_E_SHAPE);
    if (x->stride[1] != 1 || (res && (res->rank != 2 || res->stride[1] != 1)))
        return CDNA_NO(RAD_E_STRIDE);
    const long long H = x->shape[0], W = x->shape[1] / (C * r * r);
    if (H <= 0 || W <= 0) return CDNA_NO(RAD_E_SHAPE);
    if (res && (res->shape[0] < H || res->shape[1] < W * C)) return CDNA_NO(RAD_E_SHAPE);
    long long ry = 0, yl = 0;
    if (!rows_of(y, W * r * C, &ry, &yl)) return CDNA_NO(RAD_E_STRIDE);
    if (ry != H * r) return CDNA_NO(RAD_E_SHAPE);
    const long long total = H * r * W * r * C;
    const long long rl = res ? res->stride[0] : 0;
    const dim3 grid(blocks_for(total));
#define CDNA_PS(TX, TR, TY)                                                                        \
    CDNA_KLAUNCH((pixel_shuffle_kernel<TX, TR, TY>), grid, dim3(kAT), hs(s), (const TX*)x->data,  \
                 res ? (const TR*)res->data : nullptr, (TY*)y->data, (int)C, (int)r, (int)W,      \
                 total, x->stride[0], rl, yl)
    const bool rb = res ? is_bf16(res) : is_bf16(x);
    if (is_bf16(x)) {
        if (rb) { if (is_bf16(y)) CDNA_PS(uint16_t, uint16_t, uint16_t); else CDNA_PS(uint16_t, uint16_t, float); }
        else    { if (is_bf16(y)) CDNA_PS(uint16_t, float, uint16_t);    else CDNA_PS(uint16_t, float, float); }
    } else {
        if (rb) { if (is_bf16(y)) CDNA_PS(float, uint16_t, uint16_t);    else CDNA_PS(float, uint16_t, float); }
        else    { if (is_bf16(y)) CDNA_PS(float, float, uint16_t);       else CDNA_PS(float, float, float); }
    }
#undef CDNA_PS
    return st_of(hipGetLastError());
}
