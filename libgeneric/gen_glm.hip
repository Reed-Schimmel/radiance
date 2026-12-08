/* gen_glm.hip -- hardware-neutral gemm_nt_f32 and clamped/step SwiGLU (+ fp8 quant) kernels.
 * Shared across gfx9/gfx11/gfx12 with portable __shfl_xor and software E4M3 conversion. */
#include "gen_common.h"
#include "gen_chain.h"
#include <climits>
#include <cmath>
#include <cstring>

namespace {

template <bool WBF16>
struct GemmF32W {
    using val_t = float;
    static __device__ __forceinline__ float decode(float v) { return v; }
};
template <>
struct GemmF32W<true> {
    using val_t = uint16_t;
    static __device__ __forceinline__ float decode(uint16_t v) { return bf16_to_f32(v); }
};

template <int R, int C, int U, bool WBF16 = false>
__device__ __forceinline__ void
    gemm_nt_f32_tile_body(const uint16_t* x, const void* w_raw, float* y, long xp, long wp,
                          long yp, int m, int n, int k) {
    using W = GemmF32W<WBF16>;
    using w_t = typename W::val_t;
    const int lane = threadIdx.x & 31, c0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * C,
              r0 = blockIdx.y * R;
    if (c0 >= n) return;
    const uint16_t* xr[R];
    const w_t* w = (const w_t*)w_raw;
    const w_t* wc[C];
#pragma unroll
    for (int q = 0; q < R; ++q) xr[q] = x + (long)(r0 + q < m ? r0 + q : m - 1) * xp;
#pragma unroll
    for (int c = 0; c < C; ++c) wc[c] = w + (long)(c0 + c < n ? c0 + c : n - 1) * wp;
    float sum[R][C];
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int c = 0; c < C; ++c) sum[q][c] = 0;
    int j = lane;
    for (; j + 32 * (U - 1) < k; j += 32 * U) {
        w_t weight[U][C];
        uint16_t in[U][R];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int c = 0; c < C; ++c) weight[u][c] = wc[c][j + 32 * u];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int q = 0; q < R; ++q) in[u][q] = xr[q][j + 32 * u];
#pragma unroll
        for (int u = 0; u < U; ++u)
#pragma unroll
            for (int q = 0; q < R; ++q) {
                const float v = bf16_to_f32(in[u][q]);
#pragma unroll
                for (int c = 0; c < C; ++c) sum[q][c] = fmaf(v, W::decode(weight[u][c]), sum[q][c]);
            }
    }
    for (; j < k; j += 32) {
#pragma unroll
        for (int q = 0; q < R; ++q) {
            const float v = bf16_to_f32(xr[q][j]);
#pragma unroll
            for (int c = 0; c < C; ++c) sum[q][c] = fmaf(v, W::decode(wc[c][j]), sum[q][c]);
        }
    }
#pragma unroll
    for (int q = 0; q < R; ++q)
#pragma unroll
        for (int c = 0; c < C; ++c)
            sum[q][c] = gen_wave_sum32(sum[q][c]);
    if (lane) return;
#pragma unroll
    for (int q = 0; q < R; ++q)
        if (r0 + q < m)
#pragma unroll
            for (int c = 0; c < C; ++c)
                if (c0 + c < n) y[(long)(r0 + q) * yp + c0 + c] = sum[q][c];
}

template <int R, int C, int U, class CH = GenUnchained, bool WBF16 = false>
__global__ void __launch_bounds__(128)
    gemm_nt_f32_tile_kernel(const uint16_t* x, const void* w, float* y, long xp, long wp, long yp,
                            int m, int n, int k) {
    if (CH::on) gen_chain_wait();
    gemm_nt_f32_tile_body<R, C, U, WBF16>(x, w, y, xp, wp, yp, m, n, k);
    if (CH::on) gen_chain_done();
}

template <int R, int C, int U = 1, bool WBF16 = false>
int gemm_f32_tile(RadStream stream, const RadTensor& x, const RadTensor& w, const RadTensor& y,
                  long n, long k, bool chain) {
    const long m = x.shape[0];
    return GEN_EMIT(stream,
                    (chain ? gemm_nt_f32_tile_kernel<R, C, U, r4dchain, WBF16>
                           : gemm_nt_f32_tile_kernel<R, C, U, GenUnchained, WBF16>),
                    dim3((unsigned)((n + 4 * C - 1) / (4 * C)), (unsigned)((m + R - 1) / R)),
                    dim3(128), 0, (const uint16_t*)x.data, w.data, (float*)y.data, x.stride[0],
                    w.stride[0], y.stride[0], (int)m, (int)n, (int)k);
}

int gemm_f32_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const auto &x = a->t[0], &w = a->t[1], &y = a->t[2];
    const long n = gen_geti_or(a, "N", 0), k = gen_geti_or(a, "K", 0);
    const char* wd = gen_gets(a, "w_dtype");
    bool w_bf16 = false;
    if (wd && std::strcmp(wd, "f32") != 0) {
        if (std::strcmp(wd, "bf16") == 0) w_bf16 = true;
        else return RAD_E_DTYPE;
    }
    const uint32_t wdt = w_bf16 ? RAD_BF16 : RAD_F32;
    if (x.dtype != RAD_BF16 || w.dtype != wdt || y.dtype != RAD_F32) return RAD_E_DTYPE;
    if (!x.data || !w.data || !y.data) return RAD_E_INVAL;
    if (n < 1 || n > 65536 || k < 1 || k > 16384 || x.rank != 2 || w.rank != 2 || y.rank != 2 ||
        x.shape[0] < 1 || x.shape[0] > 65535 || x.shape[1] != k || w.shape[0] != n ||
        w.shape[1] != k || y.shape[0] != x.shape[0] || y.shape[1] != n || x.stride[1] != 1 ||
        w.stride[1] != 1 || y.stride[1] != 1 || x.stride[0] < k || w.stride[0] < k ||
        y.stride[0] < n)
        return RAD_E_SHAPE;
    const long rows = x.shape[0];
    const bool chain = gen_geti_or(a, "chain", 0) != 0;
    if (w_bf16) {
        if (n <= 8) return gemm_f32_tile<4, 1, 1, true>(stream, x, w, y, n, k, chain);
        if (rows <= 16 || (rows < 64 && n < 128))
            return gemm_f32_tile<2, 2, 16, true>(stream, x, w, y, n, k, chain);
        if (rows < 64) return gemm_f32_tile<8, 1, 8, true>(stream, x, w, y, n, k, chain);
        return gemm_f32_tile<8, 4, 1, true>(stream, x, w, y, n, k, chain);
    }
    if (n <= 8) return gemm_f32_tile<4, 1>(stream, x, w, y, n, k, chain);
    if (rows <= 16 || (rows < 64 && n < 128))
        return gemm_f32_tile<2, 2, 16>(stream, x, w, y, n, k, chain);
    if (rows < 64) return gemm_f32_tile<8, 1, 8>(stream, x, w, y, n, k, chain);
    return gemm_f32_tile<8, 4>(stream, x, w, y, n, k, chain);
}

constexpr long kSwiRowsGrid = 65535;
__device__ __forceinline__ void swiglu_clamped_rows(const uint16_t* gu, uint16_t* y, long gp, long yp,
                                                    int n, float limit, long rows) {
    const int i = blockIdx.y * 256 + threadIdx.x;
    if (i >= n) return;
    for (long r = blockIdx.x; r < rows; r += gridDim.x) {
        const float g = fminf(bf16_to_f32(gu[r * gp + i]), limit);
        const float u = fminf(fmaxf(bf16_to_f32(gu[r * gp + n + i]), -limit), limit);
        y[r * yp + i] = f32_to_bf16((g / (1.0f + expf(-g))) * u);
    }
}

/* Chained form (gen_chain.h): per-lane reads allow the vector acquire; the body is a device helper
 * so every block reaches gen_chain_done(). */
template <class CH = GenUnchained>
__global__ void swiglu_clamped_kernel(const uint16_t* gu, uint16_t* y, long gp, long yp, int n,
                                      float limit, long rows) {
    if constexpr (CH::on) gen_chain_wait_vec();
    swiglu_clamped_rows(gu, y, gp, yp, n, limit, rows);
    if constexpr (CH::on) gen_chain_done();
}

__global__ void swiglu_step_kernel(const uint16_t* gu, uint16_t* y, long gp, long yp, int n,
                                   float limit, long rows) {
    const int i = blockIdx.y * 256 + threadIdx.x;
    if (i >= n) return;
    for (long r = blockIdx.x; r < rows; r += gridDim.x) {
        const float x = bf16_to_f32(gu[r * gp + i]);
        const float g = fminf(x / (1.0f + expf(-x)), limit);
        const float u = fminf(fmaxf(bf16_to_f32(gu[r * gp + n + i]), -limit), limit);
        y[r * yp + i] = f32_to_bf16(g * u);
    }
}

int clamped_body(const RadArgs* a, RadStream stream, bool step = false) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const auto &gu = a->t[0], &y = a->t[1];
    const long n = gen_geti_or(a, "n", 0);
    const float limit = (float)gen_getf(a, "limit", 0);
    if (gu.dtype != RAD_BF16 || y.dtype != RAD_BF16) return RAD_E_DTYPE;
    if (n < 1 || n > INT_MAX / 2 || !std::isfinite(limit) || limit <= 0 || !gu.data || !y.data ||
        gu.rank != 2 || y.rank != 2 || y.shape[0] < 1 || y.shape[0] > INT_MAX ||
        gu.shape[0] != y.shape[0] || gu.shape[1] != 2 * n || y.shape[1] != n || gu.stride[1] != 1 ||
        y.stride[1] != 1 || gu.stride[0] < 2 * n || y.stride[0] < n || (n + 255) / 256 > 65535)
        return RAD_E_SHAPE;
    const long rows = y.shape[0];
    const dim3 grid((unsigned)(rows < kSwiRowsGrid ? rows : kSwiRowsGrid),
                    (unsigned)((n + 255) / 256));
    if (step)
        return GEN_EMIT(stream, swiglu_step_kernel, grid, dim3(256), 0, (const uint16_t*)gu.data,
                        (uint16_t*)y.data, gu.stride[0], y.stride[0], (int)n, limit, rows);
    if (gen_geti_or(a, "chain", 0) != 0 && gen_chain_rows_ok(rows))
        return GEN_EMIT(stream, swiglu_clamped_kernel<r4dchain>, grid, dim3(256), 0,
                        (const uint16_t*)gu.data, (uint16_t*)y.data, gu.stride[0], y.stride[0], (int)n,
                        limit, rows);
    return GEN_EMIT(stream, swiglu_clamped_kernel<GenUnchained>, grid, dim3(256), 0,
                    (const uint16_t*)gu.data, (uint16_t*)y.data, gu.stride[0], y.stride[0], (int)n,
                    limit, rows);
}

__global__ void __launch_bounds__(256)
    swiglu_clamped_quant_kernel(const uint16_t* gu, uint16_t* y, uint8_t* q, float* s, long gp,
                                long yp, long qp, long sp, int n, int nkb, float limit) {
    const long r = blockIdx.x;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    for (int kb = wave; kb < nkb; kb += (int)(blockDim.x >> 5)) {
        const int c0 = kb * 128 + lane * 4;
        float v[4], m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + j;
            v[j] = 0.0f;
            if (c < n) {
                const float g = fminf(bf16_to_f32(gu[r * gp + c]), limit);
                const float u = fminf(fmaxf(bf16_to_f32(gu[r * gp + n + c]), -limit), limit);
                const uint16_t h = f32_to_bf16((g / (1.0f + expf(-g))) * u);
                if (y) y[r * yp + c] = h;
                v[j] = bf16_to_f32(h);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
        m = gen_wave_max32(m);
        const float sc = m > 0.0f ? m * (1.0f / 448.0f) : 1.0f;
        if (!lane) s[r * sp + kb] = sc;
        const float inv = 1.0f / sc;
        const uint32_t pk = gen_q8_pack4<false>(v[0], v[1], v[2], v[3], inv);
        if (c0 < n) *(uint32_t*)(q + r * qp + c0) = pk;
    }
}

int clamped_quant_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const auto &gu = a->t[0], &q = a->t[1], &sc = a->t[2];
    const RadTensor* y = a->n_t > 3 ? gen_opt(a, 3) : nullptr;
    const long n = gen_geti_or(a, "n", 0), nkb = (n + 127) / 128;
    const float limit = (float)gen_getf(a, "limit", 0);
    if (gu.dtype != RAD_BF16 || q.dtype != RAD_F8E4M3 || sc.dtype != RAD_F32 ||
        (y && y->dtype != RAD_BF16))
        return RAD_E_DTYPE;
    if (gen_geti_or(a, "group", 128) != 128 || n < 4 || n % 4 || n > INT_MAX / 2 ||
        !std::isfinite(limit) || limit <= 0 || !gu.data || !q.data || !sc.data || gu.rank != 2 ||
        q.rank != 2 || sc.rank != 2 || gu.shape[0] < 1 || gu.shape[0] > 65535 ||
        gu.shape[1] != 2 * n || q.shape[0] != gu.shape[0] || q.shape[1] != n ||
        sc.shape[0] != gu.shape[0] || sc.shape[1] != nkb || gu.stride[1] != 1 || q.stride[1] != 1 ||
        sc.stride[1] != 1 || gu.stride[0] < 2 * n || q.stride[0] < n || sc.stride[0] < nkb ||
        (y && (y->rank != 2 || y->shape[0] != gu.shape[0] || y->shape[1] != n ||
               y->stride[1] != 1 || y->stride[0] < n)))
        return RAD_E_SHAPE;
    const unsigned thr = (unsigned)(nkb < 8 ? nkb : 8) * 32u;
    return GEN_EMIT(stream, swiglu_clamped_quant_kernel, dim3((unsigned)gu.shape[0]), dim3(thr), 0,
                    (const uint16_t*)gu.data, y ? (uint16_t*)y->data : (uint16_t*)nullptr,
                    (uint8_t*)q.data, (float*)sc.data, gu.stride[0], y ? (long)y->stride[0] : 0L,
                    q.stride[0], sc.stride[0], (int)n, (int)nkb, limit);
}

__global__ void swiglu_oss_kernel(const uint16_t* gu, uint16_t* y, long gp, long yp, int n,
                                  float alpha, float limit, long rows) {
    const int i = blockIdx.y * 256 + threadIdx.x;
    if (i >= n) return;
    for (long r = blockIdx.x; r < rows; r += gridDim.x) {
        const float g = fminf(bf16_to_f32(gu[r * gp + i]), limit);
        const float u = fminf(fmaxf(bf16_to_f32(gu[r * gp + n + i]), -limit), limit);
        y[r * yp + i] = f32_to_bf16((g / (1.0f + expf(-alpha * g))) * (u + 1.0f));
    }
}

__device__ __forceinline__ float bias_f32(float v)    { return v; }
__device__ __forceinline__ float bias_f32(uint16_t v) { return bf16_to_f32(v); }

template <typename BiasT>
__global__ void moe_bias_add_kernel(uint16_t* y, const BiasT* bias, const int32_t* off,
                                    long yp, long bp, int N, int ne, long rows) {
    const int j = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (j >= N) return;
    const int off0 = off[0], offN = off[ne];
    for (long r = blockIdx.x; r < rows; r += gridDim.x) {
        if (r < off0 || r >= offN) continue;
        int lo = 0, hi = ne;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (off[mid] <= r) lo = mid;
            else hi = mid;
        }
        y[r * yp + j] = f32_to_bf16(bf16_to_f32(y[r * yp + j]) + bias_f32(bias[(long)lo * bp + j]));
    }
}

int swiglu_oss_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 2) return RAD_E_INVAL;
    const auto &gu = a->t[0], &y = a->t[1];
    const long n = gen_geti_or(a, "n", 0);
    const float alpha = (float)gen_getf(a, "alpha", 0);
    const float limit = (float)gen_getf(a, "limit", 0);
    if (gu.dtype != RAD_BF16 || y.dtype != RAD_BF16) return RAD_E_DTYPE;
    if (n < 1 || n > INT_MAX / 2 || !std::isfinite(alpha) || alpha <= 0 || !std::isfinite(limit) ||
        limit <= 0 || !gu.data || !y.data || gu.rank != 2 || y.rank != 2 || y.shape[0] < 1 ||
        y.shape[0] > INT_MAX || gu.shape[0] != y.shape[0] || gu.shape[1] != 2 * n ||
        y.shape[1] != n || gu.stride[1] != 1 || y.stride[1] != 1 || gu.stride[0] < 2 * n ||
        y.stride[0] < n || (n + 255) / 256 > 65535)
        return RAD_E_SHAPE;
    const long rows = y.shape[0];
    const dim3 grid((unsigned)(rows < kSwiRowsGrid ? rows : kSwiRowsGrid), (unsigned)((n + 255) / 256));
    return GEN_EMIT(stream, swiglu_oss_kernel, grid, dim3(256), 0, (const uint16_t*)gu.data,
                    (uint16_t*)y.data, gu.stride[0], y.stride[0], (int)n, alpha, limit, rows);
}

int moe_bias_add_body(const RadArgs* a, RadStream stream) {
    if (!a || a->n_t < 3) return RAD_E_INVAL;
    const auto &y = a->t[0], &bias = a->t[1], &off = a->t[2];
    const long N = gen_geti_or(a, "N", 0), ne = gen_geti_or(a, "n_expert", 0);
    if (y.dtype != RAD_BF16 || (bias.dtype != RAD_F32 && bias.dtype != RAD_BF16) ||
        off.dtype != RAD_I32)
        return RAD_E_DTYPE;
    if (N < 1 || N > INT_MAX || ne < 1 || ne > 65536 || !y.data || !bias.data || !off.data ||
        y.rank != 2 || bias.rank != 2 || y.shape[0] < 1 || y.shape[0] > INT_MAX ||
        y.shape[1] != N || bias.shape[0] != ne || bias.shape[1] != N || y.stride[1] != 1 ||
        bias.stride[1] != 1 || y.stride[0] < N || bias.stride[0] < N || off.rank != 1 ||
        off.shape[0] < ne + 1 || (N + 255) / 256 > 65535)
        return RAD_E_SHAPE;
    const long rows = y.shape[0];
    const dim3 grid((unsigned)(rows < kSwiRowsGrid ? rows : kSwiRowsGrid), (unsigned)((N + 255) / 256));
    if (bias.dtype == RAD_F32)
        return GEN_EMIT(stream, moe_bias_add_kernel<float>, grid, dim3(256), 0, (uint16_t*)y.data,
                        (const float*)bias.data, (const int32_t*)off.data, y.stride[0],
                        bias.stride[0], (int)N, (int)ne, rows);
    return GEN_EMIT(stream, moe_bias_add_kernel<uint16_t>, grid, dim3(256), 0, (uint16_t*)y.data,
                    (const uint16_t*)bias.data, (const int32_t*)off.data, y.stride[0],
                    bias.stride[0], (int)N, (int)ne, rows);
}

}  // namespace

extern "C" int gen_rad_gemm_nt_f32(const RadArgs* a, RadStream stream) {
    return gemm_f32_body(a, stream);
}
extern "C" int gen_rad_swiglu_clamped(const RadArgs* a, RadStream stream) {
    return clamped_body(a, stream);
}
extern "C" int gen_rad_swiglu_step(const RadArgs* a, RadStream stream) {
    return clamped_body(a, stream, true);
}
extern "C" int gen_rad_swiglu_oss(const RadArgs* a, RadStream stream) {
    return swiglu_oss_body(a, stream);
}
extern "C" int gen_rad_moe_bias_add(const RadArgs* a, RadStream stream) {
    return moe_bias_add_body(a, stream);
}
extern "C" int gen_rad_swiglu_clamped_quant_fp8(const RadArgs* a, RadStream stream) {
    return clamped_quant_body(a, stream);
}
