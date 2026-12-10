/* gen_vision_cold.hip -- hardware-neutral vision tower non-WMMA ops:
 * layernorm, grid_embed, grid_embed_aa, grid_embed_cpe, grid_embed_hw, posemb_resample.
 * Shared across gfx9/gfx11/gfx12. */
#include "gen_common.h"
#include <cmath>
#include <cstdint>

namespace {

constexpr int kThr = 256;

template <uint32_t NW>
__device__ __forceinline__ float block_sum(float v, float* lds) {
    v = gen_wave_sum32(v);
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    if (lane == 0) lds[wave] = v;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t w = 0; w < NW; ++w) s += lds[w];
    __syncthreads();
    return s;
}

template <bool F32>
__device__ __forceinline__ float ldw(const void* p, uint32_t i) {
    return F32 ? ((const float*)p)[i] : bf16_to_f32(((const unsigned short*)p)[i]);
}

__device__ __forceinline__ float ldx(const unsigned short* p, uint32_t i) { return bf16_to_f32(p[i]); }
__device__ __forceinline__ float ldx(const float* p, uint32_t i) { return p[i]; }

template <bool WF32, typename TX>
__global__ __launch_bounds__(kThr) void layernorm_kernel(
    const TX* __restrict__ x, const void* __restrict__ w, const void* __restrict__ b,
    unsigned short* __restrict__ y, uint32_t n, float eps, uint32_t x_ld, uint32_t y_ld) {
    __shared__ float lds[kThr / 32];
    const uint32_t m = blockIdx.x;
    const TX* __restrict__ xr = x + (size_t)m * x_ld;
    unsigned short* __restrict__ yr = y + (size_t)m * y_ld;
    float s = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += kThr) s += ldx(xr, i);
    const float mean = block_sum<kThr / 32>(s, lds) / (float)n;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < n; i += kThr) {
        const float d = ldx(xr, i) - mean;
        ss += d * d;
    }
    const float r = rsqrtf(block_sum<kThr / 32>(ss, lds) / (float)n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += kThr) {
        float v = (ldx(xr, i) - mean) * r * ldw<WF32>(w, i);
        if (b) v += ldw<WF32>(b, i);
        yr[i] = f32_to_bf16(v);
    }
}

template <bool TF32>
__global__ __launch_bounds__(kThr) void grid_embed_kernel(
    unsigned short* __restrict__ x, const void* __restrict__ tab, const int32_t* __restrict__ crd,
    uint32_t n, int side, uint32_t x_ld, uint32_t plane) {
    const uint32_t m = blockIdx.x;
    const int g[4] = { crd[m], crd[plane + m], crd[2 * plane + m], crd[3 * plane + m] };
    int th[2], tw[2];
    float wh[2], ww[2];
    auto axis = [&](int idx, int size, int* t, float* wt) {
        const float src = (float)idx * (float)(side - 1) / (float)(size - 1 > 1 ? size - 1 : 1);
        const float fl = floorf(src);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int tap = (int)fl + k;
            t[k] = tap < 0 ? 0 : (tap > side - 1 ? side - 1 : tap);
            const float d = fabsf(src - fl - (float)k);
            wt[k] = 1.0f - d > 0.0f ? 1.0f - d : 0.0f;
        }
    };
    axis(g[0], g[2], th, wh);
    axis(g[1], g[3], tw, ww);
    unsigned short* __restrict__ xr = x + (size_t)m * x_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThr) {
        float acc = 0.0f;
#pragma unroll
        for (int ki = 0; ki < 2; ++ki)
#pragma unroll
            for (int kj = 0; kj < 2; ++kj)
                acc += ldw<TF32>(tab, (uint32_t)(th[ki] * side + tw[kj]) * n + i) *
                       (wh[ki] * ww[kj]);
        const float pe = bf16_to_f32(f32_to_bf16(acc));
        xr[i] = f32_to_bf16(bf16_to_f32(xr[i]) + pe);
    }
}

__device__ __forceinline__ int aa_taps(int at, int size, int side, float* w, int* lo) {
    size = size < 1 ? 1 : size;
    at = at < 0 ? 0 : (at >= size ? size - 1 : at);
    const float scale = (float)side / (float)size;
    const float support = scale > 1.0f ? scale : 1.0f, inv = 1.0f / support;
    const float center = scale * ((float)at + 0.5f);
    int a = (int)(center - support + 0.5f), b = (int)(center + support + 0.5f);
    a = a < 0 ? 0 : a;
    b = b > side ? side : b;
    float total = 0.0f;
    for (int j = a; j < b; ++j) {
        const float d = fabsf(((float)j - center + 0.5f) * inv);
        w[j - a] = d < 1.0f ? 1.0f - d : 0.0f;
        total += w[j - a];
    }
    for (int j = a; j < b; ++j) w[j - a] = total != 0.0f ? w[j - a] / total : 0.0f;
    *lo = a;
    return b > a ? b - a : 0;
}

__device__ __forceinline__ void sf_taps(int at, int size, int side, double offset, int* t,
                                        float* w) {
    size = size < 1 ? 1 : size;
    at = at < 0 ? 0 : (at >= size ? size - 1 : at);
    /* An axis that keeps its size is torch's identity (scale 1), whatever the stated factor. */
    const float inv = size == side ? 1.0f : (float)(1.0 / (((double)size + offset) / (double)side));
    float src = inv * ((float)at + 0.5f) - 0.5f;
    src = src < 0.0f ? 0.0f : src;
    int i0 = (int)src;
    i0 = i0 > side - 1 ? side - 1 : i0;
    t[0] = i0;
    t[1] = i0 < side - 1 ? i0 + 1 : i0;
    float l = src - (float)i0;
    l = l < 0.0f ? 0.0f : (l > 1.0f ? 1.0f : l);
    w[1] = l;
    w[0] = 1.0f - l;
}

template <bool TF32>
__global__ __launch_bounds__(kThr) void grid_embed_sf_kernel(
    unsigned short* __restrict__ x, const void* __restrict__ tab, const int32_t* __restrict__ crd,
    uint32_t n, int side, uint32_t x_ld, uint32_t plane, double offset) {
    const uint32_t m = blockIdx.x;
    const int g[4] = { crd[m], crd[plane + m], crd[2 * plane + m], crd[3 * plane + m] };
    unsigned short* __restrict__ xr = x + (size_t)m * x_ld;
    int th[2], tw[2];
    float wh[2], ww[2];
    sf_taps(g[0], g[2], side, offset, th, wh);
    sf_taps(g[1], g[3], side, offset, tw, ww);
    for (uint32_t i = threadIdx.x; i < n; i += kThr) {
        const float r0 = __fadd_rn(__fmul_rn(ww[0], ldw<TF32>(tab, (uint32_t)(th[0] * side + tw[0]) * n + i)),
                                   __fmul_rn(ww[1], ldw<TF32>(tab, (uint32_t)(th[0] * side + tw[1]) * n + i)));
        const float r1 = __fadd_rn(__fmul_rn(ww[0], ldw<TF32>(tab, (uint32_t)(th[1] * side + tw[0]) * n + i)),
                                   __fmul_rn(ww[1], ldw<TF32>(tab, (uint32_t)(th[1] * side + tw[1]) * n + i)));
        const float pe = bf16_to_f32(f32_to_bf16(__fadd_rn(__fmul_rn(wh[0], r0), __fmul_rn(wh[1], r1))));
        xr[i] = f32_to_bf16(bf16_to_f32(xr[i]) + pe);
    }
}

template <bool TF32>
__global__ __launch_bounds__(kThr) void grid_embed_aa_kernel(
    unsigned short* __restrict__ x, const void* __restrict__ tab, const int32_t* __restrict__ crd,
    uint32_t n, int side, uint32_t x_ld, uint32_t plane) {
    GEN_DYN_LDS(float, aa_w);
    __shared__ int aa_span[4];
    const uint32_t m = blockIdx.x;
    if (threadIdx.x == 0) {
        aa_span[1] = aa_taps(crd[m], crd[2 * plane + m], side, aa_w, &aa_span[0]);
        aa_span[3] = aa_taps(crd[plane + m], crd[3 * plane + m], side, aa_w + side, &aa_span[2]);
    }
    __syncthreads();
    const int h0 = aa_span[0], nh = aa_span[1], w0 = aa_span[2], nw = aa_span[3];
    unsigned short* __restrict__ xr = x + (size_t)m * x_ld;
    for (uint32_t i = threadIdx.x; i < n; i += kThr) {
        float acc = 0.0f;
        for (int y = 0; y < nh; ++y) {
            float row = 0.0f;
            for (int c = 0; c < nw; ++c)
                row += ldw<TF32>(tab, (uint32_t)((h0 + y) * side + w0 + c) * n + i) * aa_w[side + c];
            acc += row * aa_w[y];
        }
        const float pe = bf16_to_f32(f32_to_bf16(acc));
        xr[i] = f32_to_bf16(bf16_to_f32(xr[i]) + pe);
    }
}

__device__ __forceinline__ void cpe_taps(int at, int d, int side, int* t, float* w) {
    d = d < 1 ? 1 : d;
    at = at < 0 ? 0 : (at >= d ? d - 1 : at);
    float src = (float)side / (float)d * ((float)at + 0.5f) - 0.5f;
    src = src < 0.0f ? 0.0f : src;
    int i0 = (int)src;
    i0 = i0 > side - 1 ? side - 1 : i0;
    t[0] = i0;
    t[1] = i0 < side - 1 ? i0 + 1 : i0;
    w[1] = src - (float)i0;
    w[0] = 1.0f - w[1];
}

template <bool TF32, bool SQUARE = true>
__global__ __launch_bounds__(kThr) void grid_embed_cpe_kernel(
    unsigned short* __restrict__ x, const void* __restrict__ tab, const int32_t* __restrict__ crd,
    uint32_t n, int side, uint32_t x_ld, uint32_t plane, const unsigned short* __restrict__ pre,
    int npre) {
    const uint32_t m = blockIdx.x;
    const int g[4] = { crd[m], crd[plane + m], crd[2 * plane + m], crd[3 * plane + m] };
    unsigned short* __restrict__ xr = x + (size_t)m * x_ld;
    if (g[0] < 0) {
        if (!pre || npre <= 0) return;
        const int k = g[1] < 0 ? 0 : (g[1] >= npre ? npre - 1 : g[1]);
        for (uint32_t i = threadIdx.x; i < n; i += kThr)
            xr[i] = f32_to_bf16(bf2f(xr[i]) + bf2f(pre[(size_t)k * n + i]));
        return;
    }
    const int d = g[2] > g[3] ? g[2] : g[3];
    int th[2], tw[2];
    float wh[2], ww[2];
    cpe_taps(g[0], SQUARE ? d : g[2], side, th, wh);
    cpe_taps(g[1], SQUARE ? d : g[3], side, tw, ww);
    for (uint32_t i = threadIdx.x; i < n; i += kThr) {
        const float r0 = ww[0] * ldw<TF32>(tab, (uint32_t)(th[0] * side + tw[0]) * n + i) +
                         ww[1] * ldw<TF32>(tab, (uint32_t)(th[0] * side + tw[1]) * n + i);
        const float r1 = ww[0] * ldw<TF32>(tab, (uint32_t)(th[1] * side + tw[0]) * n + i) +
                         ww[1] * ldw<TF32>(tab, (uint32_t)(th[1] * side + tw[1]) * n + i);
        const float pe = bf2f(f32_to_bf16(wh[0] * r0 + wh[1] * r1));
        xr[i] = f32_to_bf16(bf2f(xr[i]) + pe);
    }
}

__device__ __forceinline__ void posemb_axis(int i, int S, int T, int* lo, int* hi, float* frac) {
    const float c = (float)S * ((float)i + 0.5f) / (float)T - 0.5f;
    const float cc = c < 0.0f ? 0.0f : (c > (float)(S - 1) ? (float)(S - 1) : c);
    const int f = (int)floorf(cc);
    *lo = f;
    *hi = f + 1 < S ? f + 1 : S - 1;
    *frac = cc - (float)f;
}

template <bool TF32, bool YF32>
__global__ __launch_bounds__(kThr) void posemb_resample_kernel(
    void* __restrict__ y, const void* __restrict__ tab, int Sh, int Sw, int Th, int Tw,
    uint32_t n) {
    const uint32_t r = blockIdx.x;
    int h[2], w[2];
    float fh, fw;
    posemb_axis((int)(r / (uint32_t)Tw), Sh, Th, &h[0], &h[1], &fh);
    posemb_axis((int)(r % (uint32_t)Tw), Sw, Tw, &w[0], &w[1], &fw);
    const float wh[2] = { 1.0f - fh, fh }, ww[2] = { 1.0f - fw, fw };
    for (uint32_t i = threadIdx.x; i < n; i += kThr) {
        float acc = 0.0f;
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int q = 0; q < 2; ++q)
                acc += ldw<TF32>(tab, (uint32_t)(h[p] * Sw + w[q]) * n + i) * (wh[p] * ww[q]);
        if (YF32)
            ((float*)y)[(size_t)r * n + i] = acc;
        else
            ((unsigned short*)y)[(size_t)r * n + i] = f32_to_bf16(acc);
    }
}

template <bool TF32, bool YF32>
int launch_posemb(RadStream stream, void* y, const void* tab, int Sh, int Sw, int Th, int Tw,
                  uint32_t n) {
    auto k = posemb_resample_kernel<TF32, YF32>;
    return GEN_EMIT(stream, k, dim3((uint32_t)(Th * Tw)), dim3(kThr), 0, y, tab, Sh, Sw, Th, Tw, n);
}

enum { LN_X = 0, LN_W, LN_B, LN_Y };
enum { GE_X = 0, GE_TAB, GE_CRD };
enum { PR_TAB = 0, PR_Y };

template <bool SQUARE>
int grid_embed_bilinear(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = gen_opt(a, GE_X);
    const RadTensor* tab = gen_opt(a, GE_TAB);
    const RadTensor* crd = gen_opt(a, GE_CRD);
    if (!x || !tab || !crd) return GEN_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || crd->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);
    if (tab->dtype != RAD_BF16 && tab->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(tab)) return GEN_NO(RAD_E_STRIDE);
    const long long n = gen_geti_or(a, "n", gen_dim(tab, (int)tab->rank - 1));
    const long long side = gen_geti_or(a, "side", 0);
    if (n <= 0 || side <= 0 || gen_numel(tab) < side * side * n) return GEN_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long x_ld = gen_rows_pitch(x, n, &M);
    if (x_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (crd->rank != 2 || crd->shape[0] < 4 || crd->shape[1] < M || !gen_contig(crd))
        return GEN_NO(RAD_E_SHAPE);
    if (M <= 0) return GEN_NO(RAD_E_SHAPE);
    const uint32_t plane = (uint32_t)crd->shape[1];
    const long long npre = gen_geti_or(a, "n_prefix", 0);
    const RadTensor* pre = npre > 0 ? gen_opt(a, 3) : nullptr;
    if (npre > 0 && (!pre || pre->dtype != RAD_BF16 || !gen_contig(pre) ||
                     gen_numel(pre) < npre * n))
        return GEN_NO(pre && pre->dtype != RAD_BF16 ? RAD_E_DTYPE : RAD_E_SHAPE);
    const unsigned short* pp = pre ? (const unsigned short*)gen_p(pre) : nullptr;
    if (tab->dtype == RAD_F32)
        return GEN_EMIT(stream, (grid_embed_cpe_kernel<true, SQUARE>), dim3((uint32_t)M), dim3(kThr), 0,
                        (unsigned short*)gen_wp(x), gen_p(tab), (const int32_t*)gen_p(crd),
                        (uint32_t)n, (int)side, (uint32_t)x_ld, plane, pp, (int)npre);
    return GEN_EMIT(stream, (grid_embed_cpe_kernel<false, SQUARE>), dim3((uint32_t)M), dim3(kThr), 0,
                    (unsigned short*)gen_wp(x), gen_p(tab), (const int32_t*)gen_p(crd),
                    (uint32_t)n, (int)side, (uint32_t)x_ld, plane, pp, (int)npre);
}

}  // namespace

extern "C" int gen_rad_layernorm(const RadArgs* a, RadStream stream) {
    const RadTensor* x = gen_opt(a, LN_X);
    const RadTensor* w = gen_opt(a, LN_W);
    const RadTensor* b = gen_opt(a, LN_B);
    const RadTensor* y = gen_opt(a, LN_Y);
    if (!x || !w || !y) return GEN_NO(RAD_E_INVAL);
    if ((x->dtype != RAD_BF16 && x->dtype != RAD_F32) || y->dtype != RAD_BF16)
        return GEN_NO(RAD_E_DTYPE);
    if (w->dtype != RAD_F32 && w->dtype != RAD_BF16) return GEN_NO(RAD_E_DTYPE);
    if (b && b->dtype != w->dtype) return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(w) || (b && !gen_contig(b))) return GEN_NO(RAD_E_STRIDE);

    const long long n = gen_geti_or(a, "n", gen_dim(w, (int)w->rank - 1));
    if (n <= 0 || gen_numel(w) < n || (b && gen_numel(b) < n)) return GEN_NO(RAD_E_SHAPE);
    long long M = 0, My = 0;
    const long long x_ld = gen_rows_pitch(x, n, &M);
    const long long y_ld = gen_rows_pitch(y, n, &My);
    if (x_ld < 0 || y_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (M <= 0 || My < M) return GEN_NO(RAD_E_SHAPE);
    const float eps = (float)gen_getf(a, "eps", 1e-5);
#define GEN_LN(WF, TX)                                                                             \
    return GEN_EMIT(stream, (layernorm_kernel<WF, TX>), dim3((uint32_t)M), dim3(kThr), 0,          \
                    (const TX*)gen_p(x), gen_p(w), gen_p(b), (unsigned short*)gen_wp(y),           \
                    (uint32_t)n, eps, (uint32_t)x_ld, (uint32_t)y_ld)
    if (x->dtype == RAD_F32) {
        if (w->dtype == RAD_F32) GEN_LN(true, float);
        GEN_LN(false, float);
    }
    if (w->dtype == RAD_F32) GEN_LN(true, unsigned short);
    GEN_LN(false, unsigned short);
#undef GEN_LN
}

extern "C" int gen_rad_grid_embed(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = gen_opt(a, GE_X);
    const RadTensor* tab = gen_opt(a, GE_TAB);
    const RadTensor* crd = gen_opt(a, GE_CRD);
    if (!x || !tab || !crd) return GEN_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || crd->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);
    if (tab->dtype != RAD_BF16 && tab->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(tab)) return GEN_NO(RAD_E_STRIDE);
    const long long n = gen_geti_or(a, "n", gen_dim(tab, (int)tab->rank - 1));
    const long long side = gen_geti_or(a, "side", 0);
    if (n <= 0 || side <= 0 || gen_numel(tab) < side * side * n) return GEN_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long x_ld = gen_rows_pitch(x, n, &M);
    if (x_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (crd->rank != 2 || crd->shape[0] < 4 || crd->shape[1] < M || !gen_contig(crd))
        return GEN_NO(RAD_E_SHAPE);
    if (M <= 0) return GEN_NO(RAD_E_SHAPE);
    const uint32_t plane = (uint32_t)crd->shape[1];
    if (tab->dtype == RAD_F32)
        return GEN_EMIT(stream, grid_embed_kernel<true>, dim3((uint32_t)M), dim3(kThr), 0,
                        (unsigned short*)gen_wp(x), gen_p(tab), (const int32_t*)gen_p(crd),
                        (uint32_t)n, (int)side, (uint32_t)x_ld, plane);
    return GEN_EMIT(stream, grid_embed_kernel<false>, dim3((uint32_t)M), dim3(kThr), 0,
                    (unsigned short*)gen_wp(x), gen_p(tab), (const int32_t*)gen_p(crd),
                    (uint32_t)n, (int)side, (uint32_t)x_ld, plane);
}

extern "C" int gen_rad_grid_embed_aa(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = gen_opt(a, GE_X);
    const RadTensor* tab = gen_opt(a, GE_TAB);
    const RadTensor* crd = gen_opt(a, GE_CRD);
    if (!x || !tab || !crd) return GEN_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || crd->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);
    if (tab->dtype != RAD_BF16 && tab->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(tab)) return GEN_NO(RAD_E_STRIDE);
    const long long n = gen_geti_or(a, "n", gen_dim(tab, (int)tab->rank - 1));
    const long long side = gen_geti_or(a, "side", 0);
    if (n <= 0 || side <= 0 || side > 1024 || gen_numel(tab) < side * side * n)
        return GEN_NO(RAD_E_SHAPE);
    long long M = 0;
    const long long x_ld = gen_rows_pitch(x, n, &M);
    if (x_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (crd->rank != 2 || crd->shape[0] < 4 || crd->shape[1] < M || !gen_contig(crd))
        return GEN_NO(RAD_E_SHAPE);
    if (M <= 0) return GEN_NO(RAD_E_SHAPE);
    const uint32_t plane = (uint32_t)crd->shape[1];
    const size_t lds = (size_t)(2 * side) * sizeof(float);
    if (tab->dtype == RAD_F32)
        return GEN_EMIT(stream, grid_embed_aa_kernel<true>, dim3((uint32_t)M), dim3(kThr), lds,
                        (unsigned short*)gen_wp(x), gen_p(tab), (const int32_t*)gen_p(crd),
                        (uint32_t)n, (int)side, (uint32_t)x_ld, plane);
    return GEN_EMIT(stream, grid_embed_aa_kernel<false>, dim3((uint32_t)M), dim3(kThr), lds,
                    (unsigned short*)gen_wp(x), gen_p(tab), (const int32_t*)gen_p(crd),
                    (uint32_t)n, (int)side, (uint32_t)x_ld, plane);
}

extern "C" int gen_rad_grid_embed_cpe(const RadArgs* a, RadStream stream) {
    return grid_embed_bilinear<true>(a, stream);
}

extern "C" int gen_rad_grid_embed_hw(const RadArgs* a, RadStream stream) {
    return grid_embed_bilinear<false>(a, stream);
}

extern "C" int gen_rad_grid_embed_sf(const RadArgs* a, RadStream stream) {
    const RadTensor* x   = gen_opt(a, GE_X);
    const RadTensor* tab = gen_opt(a, GE_TAB);
    const RadTensor* crd = gen_opt(a, GE_CRD);
    if (!x || !tab || !crd) return GEN_NO(RAD_E_INVAL);
    if (x->dtype != RAD_BF16 || crd->dtype != RAD_I32) return GEN_NO(RAD_E_DTYPE);
    if (tab->dtype != RAD_BF16 && tab->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(tab)) return GEN_NO(RAD_E_STRIDE);
    const long long n = gen_geti_or(a, "n", gen_dim(tab, (int)tab->rank - 1));
    const long long side = gen_geti_or(a, "side", 0);
    const double offset = rad_param_getf(a->p, a->n_p, "offset", 0.0);
    if (n <= 0 || side <= 0 || side > INT32_MAX || n > (long long)UINT32_MAX)
        return GEN_NO(RAD_E_SHAPE);
    const unsigned long long ss = (unsigned long long)side * (unsigned long long)side;
    if (ss == 0 || ss - 1 > (unsigned long long)INT32_MAX ||
        ss > (unsigned long long)UINT32_MAX / (unsigned long long)n ||
        (unsigned long long)gen_numel(tab) < ss * (unsigned long long)n)
        return GEN_NO(RAD_E_SHAPE);
    if (!(offset > -1.0)) return GEN_NO(RAD_E_INVAL);
    long long M = 0;
    const long long x_ld = gen_rows_pitch(x, n, &M);
    if (x_ld < 0) return GEN_NO(RAD_E_STRIDE);
    if (crd->rank != 2 || crd->shape[0] < 4 || crd->shape[1] < M || !gen_contig(crd))
        return GEN_NO(RAD_E_SHAPE);
    if (M <= 0 || M > (long long)UINT32_MAX || x_ld > (long long)UINT32_MAX ||
        crd->shape[1] > (long long)(UINT32_MAX / 4u))
        return GEN_NO(RAD_E_SHAPE);
    const uint32_t plane = (uint32_t)crd->shape[1];
    if (tab->dtype == RAD_F32)
        return GEN_EMIT(stream, grid_embed_sf_kernel<true>, dim3((uint32_t)M), dim3(kThr), 0,
                        (unsigned short*)gen_wp(x), gen_p(tab), (const int32_t*)gen_p(crd),
                        (uint32_t)n, (int)side, (uint32_t)x_ld, plane, offset);
    return GEN_EMIT(stream, grid_embed_sf_kernel<false>, dim3((uint32_t)M), dim3(kThr), 0,
                    (unsigned short*)gen_wp(x), gen_p(tab), (const int32_t*)gen_p(crd),
                    (uint32_t)n, (int)side, (uint32_t)x_ld, plane, offset);
}

extern "C" int gen_rad_posemb_resample(const RadArgs* a, RadStream stream) {
    const RadTensor* tab = gen_opt(a, PR_TAB);
    const RadTensor* y   = gen_opt(a, PR_Y);
    if (!tab || !y) return GEN_NO(RAD_E_INVAL);
    if (tab->dtype != RAD_BF16 && tab->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (y->dtype != RAD_BF16 && y->dtype != RAD_F32) return GEN_NO(RAD_E_DTYPE);
    if (!gen_contig(tab) || !gen_contig(y)) return GEN_NO(RAD_E_STRIDE);
    const long long Sh = gen_geti_or(a, "S_h", 0), Sw = gen_geti_or(a, "S_w", 0);
    const long long Th = gen_geti_or(a, "T_h", 0), Tw = gen_geti_or(a, "T_w", 0);
    const long long n = gen_geti_or(a, "n", 0);
    if (Sh <= 0 || Sw <= 0 || Th < 1 || Tw < 1 || n <= 0) return GEN_NO(RAD_E_SHAPE);
    if (tab->rank != 2 || tab->shape[0] != Sh * Sw || tab->shape[1] != n) return GEN_NO(RAD_E_SHAPE);
    if (gen_numel(y) < Th * Tw * n) return GEN_NO(RAD_E_SHAPE);
    const bool tf = tab->dtype == RAD_F32, yf = y->dtype == RAD_F32;
    void* yp = gen_wp(y);
    const void* tp = gen_p(tab);
    const int sh = (int)Sh, sw = (int)Sw, th = (int)Th, tw = (int)Tw;
    const uint32_t nn = (uint32_t)n;
    if (tf && yf) return launch_posemb<true, true>(stream, yp, tp, sh, sw, th, tw, nn);
    if (tf)       return launch_posemb<true, false>(stream, yp, tp, sh, sw, th, tw, nn);
    if (yf)       return launch_posemb<false, true>(stream, yp, tp, sh, sw, th, tw, nn);
    return launch_posemb<false, false>(stream, yp, tp, sh, sw, th, tw, nn);
}
