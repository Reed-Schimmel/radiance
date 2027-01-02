// r2d_gemm_nt_f32.hip - gemm_nt_f32_bf16: the F32 routing and index gate projection.
// C[M, N] f32 = X[M, K] bf16 @ W[N, K]^T, pitched rows on both sides.
// Weights are f32 by default. BF16 compressor/router weights widen exactly to f32 on load.
//
// The accumulation order is part of the row's contract (the selftest compares byte for byte
// with the host arithmetic): lane l folds k = l, l + 32, ... with fmaf, then an xor butterfly
// over 16, 8, 4, 2, 1 (r2d_wave_sum) closes the wave. Every kernel below preserves that exact
// per-lane fmaf order and wave fold with zero ds_bpermute_b32, VGPR <= 128, and PRIV = 0.
#include "r2d.h"
#include "r2d_args.h"
#include "r2d_chain.h"
#include "r2d_common.h"
#include "r2d_emit.h"

#include <cstdint>

namespace {

template <bool W_BF16>
__device__ __forceinline__ float load_w_f32(const void* wr, int idx) {
    if constexpr (W_BF16)
        return bf16_to_f32(((const uint16_t*)wr)[idx]);
    else
        return ((const float*)wr)[idx];
}

/* Decode kernel (M=1..8, any N): 4 waves/block (128 threads), 1 output column per wave, ZERO LDS,
 * ZERO __syncthreads(), coalesced 32-lane stripes, exact k = lane, lane+32, ... fmaf order, and
 * DPP r2d_wave_sum. For M=1 uses kU=8 (VGPR ~28, ~241 GB/s); for M=2..8 software-pipelines W loads
 * and issues all MT X rows in parallel per u step (~1.8x faster than decode8x8). */
template <bool W_BF16, int MT, class CH = R2dUnchained>
__global__ void __launch_bounds__(128) gemm_nt_f32_decode_kernel(const uint16_t* __restrict__ x,
                                                                 const void* __restrict__ w,
                                                                 float* __restrict__ y,
                                                                 int M, int N, int K,
                                                                 long ldx, long ldw, long ldy) {
    if constexpr (CH::on) r2d_chain_wait_vec();
    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int col  = (int)blockIdx.x * 4 + wave;
    if (col < N) {
        const void* wr = W_BF16
            ? (const void*)((const uint16_t*)w + (long)col * ldw)
            : (const void*)((const float*)w + (long)col * ldw);
        if constexpr (MT == 1) {
            constexpr int kU = 8;
            float acc = 0.0f;
            int k = lane;
            for (; k + 32 * (kU - 1) < K; k += 32 * kU) {
                float xv[kU], wv[kU];
                #pragma unroll
                for (int u = 0; u < kU; ++u) {
                    xv[u] = bf16_to_f32(x[k + 32 * u]);
                    wv[u] = load_w_f32<W_BF16>(wr, k + 32 * u);
                }
                #pragma unroll
                for (int u = 0; u < kU; ++u) acc = fmaf(xv[u], wv[u], acc);
            }
            for (; k < K; k += 32)
                acc = fmaf(bf16_to_f32(x[k]), load_w_f32<W_BF16>(wr, k), acc);
            acc = r2d_wave_sum(acc);
            if (lane == 0) y[col] = acc;
        } else {
            const uint16_t* xr[MT];
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                xr[i] = x + (long)(i < M ? i : M - 1) * ldx;
            float acc[MT];
            #pragma unroll
            for (int i = 0; i < MT; ++i) acc[i] = 0.0f;

            constexpr int kU = (MT <= 4) ? 8 : 4;
            int k = lane;
            if (k + 32 * (kU - 1) < K) {
                float wv[kU];
                #pragma unroll
                for (int u = 0; u < kU; ++u) wv[u] = load_w_f32<W_BF16>(wr, k + 32 * u);
                for (; k + 32 * (2 * kU - 1) < K; k += 32 * kU) {
                    float wv_next[kU];
                    #pragma unroll
                    for (int u = 0; u < kU; ++u)
                        wv_next[u] = load_w_f32<W_BF16>(wr, k + 32 * (kU + u));
                    #pragma unroll
                    for (int u = 0; u < kU; ++u) {
                        float xv[MT];
                        #pragma unroll
                        for (int i = 0; i < MT; ++i) xv[i] = bf16_to_f32(xr[i][k + 32 * u]);
                        #pragma unroll
                        for (int i = 0; i < MT; ++i) acc[i] = fmaf(xv[i], wv[u], acc[i]);
                    }
                    #pragma unroll
                    for (int u = 0; u < kU; ++u) wv[u] = wv_next[u];
                }
                #pragma unroll
                for (int u = 0; u < kU; ++u) {
                    float xv[MT];
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) xv[i] = bf16_to_f32(xr[i][k + 32 * u]);
                    #pragma unroll
                    for (int i = 0; i < MT; ++i) acc[i] = fmaf(xv[i], wv[u], acc[i]);
                }
                k += 32 * kU;
            }
            for (; k < K; k += 32) {
                const float wv = load_w_f32<W_BF16>(wr, k);
                float xv[MT];
                #pragma unroll
                for (int i = 0; i < MT; ++i) xv[i] = bf16_to_f32(xr[i][k]);
                #pragma unroll
                for (int i = 0; i < MT; ++i) acc[i] = fmaf(xv[i], wv, acc[i]);
            }
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                if (i < M) {
                    const float v = r2d_wave_sum(acc[i]);
                    if (lane == 0) y[(long)i * ldy + col] = v;
                }
            }
        }
    }
    if constexpr (CH::on) r2d_chain_done();
}

__device__ __forceinline__ uint4 gnf32_pack_k32(uint2 lo, uint2 hi) {
#ifdef __HIP_DEVICE_COMPILE__
    return make_uint4(
        __builtin_amdgcn_perm(hi.x, lo.x, 0x05040100u),
        __builtin_amdgcn_perm(hi.x, lo.x, 0x07060302u),
        __builtin_amdgcn_perm(hi.y, lo.y, 0x05040100u),
        __builtin_amdgcn_perm(hi.y, lo.y, 0x07060302u));
#else
    return make_uint4(
        (lo.x & 0xFFFFu) | ((hi.x & 0xFFFFu) << 16),
        (lo.x >> 16)     | (hi.x & 0xFFFF0000u),
        (lo.y & 0xFFFFu) | ((hi.y & 0xFFFFu) << 16),
        (lo.y >> 16)     | (hi.y & 0xFFFF0000u));
#endif
}

/* High-throughput prefill tiled kernel for bf16 weights (M >= 32, N >= 32, K % 8 == 0, 8B aligned):
 * 32x32 output tile, BK=128, 512 threads (16 waves = 4x4 of 8x8 outputs), 32 KiB packed LDS.
 * Packs (k, k + 32) bf16 pairs into 32-bit LDS dwords so lane l reads bank l via conflict-free
 * ds_read_b32 (4x lower DS bank cycles vs ds_read_u16), uses lds_barrier() to keep L0 vector
 * cache hot, and preserves exact k = lane, lane+32, ... fmaf order (byte-identical to reference). */
__global__ void __launch_bounds__(512, 2)
gemm_nt_f32_tiled32_bf16_kernel(const uint16_t* __restrict__ x,
                                const uint16_t* __restrict__ w,
                                float* __restrict__ y,
                                int M, int N, int K,
                                long ldx, long ldw, long ldy) {
    __shared__ __align__(16) uint32_t sx[2][32][64];
    __shared__ __align__(16) uint32_t sw[2][32][64];

    const int tid    = (int)threadIdx.x;
    const int wave   = tid >> 5;
    const int lane   = tid & 31;
    const int m0     = (int)blockIdx.y * 32;
    const int n0     = (int)blockIdx.x * 32;
    const int wm     = (wave >> 2) * 8;
    const int wn     = (wave & 3) * 8;
    const int lr     = tid >> 4;                              /* 0..31 */
    const int c      = tid & 15;                              /* 0..15 */
    const int k_lo   = ((c >> 3) << 6) + ((c & 7) << 2);      /* 0..28 or 64..92 */
    const int pk_col = ((c >> 3) << 5) + ((c & 7) << 2);      /* 0..28 or 32..60 */
    const bool x_in  = (m0 + lr) < M;
    const bool w_in  = (n0 + lr) < N;
    const uint16_t* xr = x + (long)(m0 + lr) * ldx;
    const uint16_t* wr = w + (long)(n0 + lr) * ldw;

    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    const int n_full = K / 128;
    if (n_full > 0) {
        if (x_in) {
            const uint2 xlo = *(const uint2*)(xr + k_lo);
            const uint2 xhi = *(const uint2*)(xr + k_lo + 32);
            *(uint4*)&sx[0][lr][pk_col] = gnf32_pack_k32(xlo, xhi);
        }
        if (w_in) {
            const uint2 wlo = *(const uint2*)(wr + k_lo);
            const uint2 whi = *(const uint2*)(wr + k_lo + 32);
            *(uint4*)&sw[0][lr][pk_col] = gnf32_pack_k32(wlo, whi);
        }
        lds_barrier();
    }
    int buf = 0;
    for (int kt = 0; kt < n_full; ++kt) {
        const int nxt = buf ^ 1;
        const bool has_nxt = (kt + 1 < n_full);
        uint2 rx_lo{}, rx_hi{}, rw_lo{}, rw_hi{};
        if (has_nxt) {
            const int kn = (kt + 1) * 128 + k_lo;
            if (x_in) {
                rx_lo = *(const uint2*)(xr + kn);
                rx_hi = *(const uint2*)(xr + kn + 32);
            }
            if (w_in) {
                rw_lo = *(const uint2*)(wr + kn);
                rw_hi = *(const uint2*)(wr + kn + 32);
            }
        }
        #pragma unroll 2
        for (int pair = 0; pair < 2; ++pair) {
            const int poff = pair * 32 + lane;
            uint32_t xp[8], wp[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) xp[i] = sx[buf][wm + i][poff];
            #pragma unroll
            for (int j = 0; j < 8; ++j) wp[j] = sw[buf][wn + j][poff];

            float xv0[8], wv0[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) xv0[i] = __uint_as_float(xp[i] << 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) wv0[j] = __uint_as_float(wp[j] << 16);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(xv0[i], wv0[j], acc[i][j]);

            float xv1[8], wv1[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) xv1[i] = __uint_as_float(xp[i] & 0xFFFF0000u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) wv1[j] = __uint_as_float(wp[j] & 0xFFFF0000u);
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(xv1[i], wv1[j], acc[i][j]);
        }
        if (has_nxt) {
            if (x_in) *(uint4*)&sx[nxt][lr][pk_col] = gnf32_pack_k32(rx_lo, rx_hi);
            if (w_in) *(uint4*)&sw[nxt][lr][pk_col] = gnf32_pack_k32(rw_lo, rw_hi);
            lds_barrier();
            buf = nxt;
        }
    }
    const int k0 = n_full * 128;
    if (k0 < K) {
        const int tbuf = buf ^ 1;
        if (x_in) {
            const uint2 xlo = (k0 + k_lo < K)      ? *(const uint2*)(xr + k0 + k_lo)      : make_uint2(0u, 0u);
            const uint2 xhi = (k0 + k_lo + 32 < K) ? *(const uint2*)(xr + k0 + k_lo + 32) : make_uint2(0u, 0u);
            *(uint4*)&sx[tbuf][lr][pk_col] = gnf32_pack_k32(xlo, xhi);
        }
        if (w_in) {
            const uint2 wlo = (k0 + k_lo < K)      ? *(const uint2*)(wr + k0 + k_lo)      : make_uint2(0u, 0u);
            const uint2 whi = (k0 + k_lo + 32 < K) ? *(const uint2*)(wr + k0 + k_lo + 32) : make_uint2(0u, 0u);
            *(uint4*)&sw[tbuf][lr][pk_col] = gnf32_pack_k32(wlo, whi);
        }
        lds_barrier();
        for (int pair = 0; pair < 2; ++pair) {
            const int poff = pair * 32 + lane;
            const int kg0 = k0 + pair * 64 + lane;
            if (kg0 < K) {
                uint32_t xp[8], wp[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) xp[i] = sx[tbuf][wm + i][poff];
                #pragma unroll
                for (int j = 0; j < 8; ++j) wp[j] = sw[tbuf][wn + j][poff];
                float xv0[8], wv0[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) xv0[i] = __uint_as_float(xp[i] << 16);
                #pragma unroll
                for (int j = 0; j < 8; ++j) wv0[j] = __uint_as_float(wp[j] << 16);
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(xv0[i], wv0[j], acc[i][j]);
                if (kg0 + 32 < K) {
                    float xv1[8], wv1[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) xv1[i] = __uint_as_float(xp[i] & 0xFFFF0000u);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) wv1[j] = __uint_as_float(wp[j] & 0xFFFF0000u);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(xv1[i], wv1[j], acc[i][j]);
                }
            }
        }
    }

    auto flush_half_4x8 = [&](int i0) __attribute__((always_inline)) {
        float v1[16];
        const bool hi16 = (lane & 16) != 0;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            const float a = acc[i0 + (m >> 3)][m & 7];
            const float b = acc[i0 + 2 + (m >> 3)][m & 7];
            const float keep = hi16 ? b : a;
            const float send = hi16 ? a : b;
            v1[m] = keep + swap16(send);
        }
        float v2[8];
        const bool hi8 = (lane & 8) != 0;
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float keep = hi8 ? v1[m + 8] : v1[m];
            const float send = hi8 ? v1[m]     : v1[m + 8];
            v2[m] = keep + r2d_xor_lane<8>(send);
        }
        float v3[4];
        const bool hi4 = (lane & 4) != 0;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float keep = hi4 ? v2[m + 4] : v2[m];
            const float send = hi4 ? v2[m]     : v2[m + 4];
            v3[m] = keep + r2d_xor_lane<4>(send);
        }
        float v4[2];
        const bool hi2 = (lane & 2) != 0;
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const float keep = hi2 ? v3[m + 2] : v3[m];
            const float send = hi2 ? v3[m]     : v3[m + 2];
            v4[m] = keep + r2d_xor_lane<2>(send);
        }
        const bool hi1 = (lane & 1) != 0;
        const float out = (hi1 ? v4[1] : v4[0]) + r2d_xor_lane<1>(hi1 ? v4[0] : v4[1]);
        const int r = m0 + wm + i0 + (lane >> 3);
        const int col = n0 + wn + (lane & 7);
        if (r < M && col < N) y[(long)r * ldy + col] = out;
    };
    flush_half_4x8(0);
    flush_half_4x8(4);
}

/* Prefill tiled kernel (M > 8, N >= 8): 16x16 output tile across 8 waves (256 threads), BK=64.
 * Each wave owns 4x8 outputs (VGPR <= 96, 8 KiB LDS -> max occupancy, PRIV=0), exact
 * k = lane, lane+32, ... fmaf order, and DPP r2d_wave_sum (zero ds_bpermute_b32). */
template <bool W_BF16, bool ALIGNED>
__global__ void __launch_bounds__(256)
gemm_nt_f32_tiled_kernel(const uint16_t* __restrict__ x,
                         const void* __restrict__ w,
                         float* __restrict__ y,
                         int M, int N, int K,
                         long ldx, long ldw, long ldy) {
    __shared__ __align__(16) float sx[16][64];
    __shared__ __align__(16) float sw[16][64];

    const int tid  = (int)threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int m0   = (int)blockIdx.y * 16;
    const int n0   = (int)blockIdx.x * 16;
    const int wm   = (wave >> 1) * 4;
    const int wn   = (wave & 1) * 8;
    const int lr   = tid >> 4;         /* 0..15 */
    const int lc   = (tid & 15) << 2;  /* 0, 4, ..., 60 */
    const bool x_in = m0 + lr < M;
    const bool w_in = n0 + lr < N;
    const uint16_t* xr = x + (long)(m0 + lr) * ldx;
    const void*     wr = W_BF16 ? (const void*)((const uint16_t*)w + (long)(n0 + lr) * ldw)
                                : (const void*)((const float*)w + (long)(n0 + lr) * ldw);

    float acc[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 64) {
        if (k0 + 64 <= K) {
            if (x_in) {
                const uint16_t* xp = xr + k0 + lc;
                if constexpr (ALIGNED) {
                    const uint2 v = *(const uint2*)xp;
                    sx[lr][lc + 0] = bf16_to_f32((uint16_t)(v.x & 0xffffu));
                    sx[lr][lc + 1] = bf16_to_f32((uint16_t)(v.x >> 16));
                    sx[lr][lc + 2] = bf16_to_f32((uint16_t)(v.y & 0xffffu));
                    sx[lr][lc + 3] = bf16_to_f32((uint16_t)(v.y >> 16));
                } else {
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) sx[lr][lc + u] = bf16_to_f32(xp[u]);
                }
            }
            if (w_in) {
                if constexpr (W_BF16) {
                    const uint16_t* wp = (const uint16_t*)wr + k0 + lc;
                    if constexpr (ALIGNED) {
                        const uint2 v = *(const uint2*)wp;
                        sw[lr][lc + 0] = bf16_to_f32((uint16_t)(v.x & 0xffffu));
                        sw[lr][lc + 1] = bf16_to_f32((uint16_t)(v.x >> 16));
                        sw[lr][lc + 2] = bf16_to_f32((uint16_t)(v.y & 0xffffu));
                        sw[lr][lc + 3] = bf16_to_f32((uint16_t)(v.y >> 16));
                    } else {
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) sw[lr][lc + u] = bf16_to_f32(wp[u]);
                    }
                } else {
                    const float* wp = (const float*)wr + k0 + lc;
                    if constexpr (ALIGNED) {
                        *(float4*)&sw[lr][lc] = *(const float4*)wp;
                    } else {
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) sw[lr][lc + u] = wp[u];
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int koff = step * 32 + lane;
                float xv[4], wv[8];
                #pragma unroll
                for (int i = 0; i < 4; ++i) xv[i] = sx[wm + i][koff];
                #pragma unroll
                for (int j = 0; j < 8; ++j) wv[j] = sw[wn + j][koff];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(xv[i], wv[j], acc[i][j]);
            }
        } else {
            if (x_in) {
                const uint16_t* xp = xr + k0 + lc;
                #pragma unroll
                for (int u = 0; u < 4; ++u)
                    if (k0 + lc + u < K) sx[lr][lc + u] = bf16_to_f32(xp[u]);
            }
            if (w_in) {
                #pragma unroll
                for (int u = 0; u < 4; ++u)
                    if (k0 + lc + u < K) sw[lr][lc + u] = load_w_f32<W_BF16>(wr, k0 + lc + u);
            }
            __syncthreads();
            for (int step = 0; step < 2; ++step) {
                const int koff = step * 32 + lane;
                if (k0 + koff < K) {
                    float xv[4], wv[8];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) xv[i] = sx[wm + i][koff];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) wv[j] = sw[wn + j][koff];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(xv[i], wv[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = m0 + wm + i;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c = n0 + wn + j;
            const float v = r2d_wave_sum(acc[i][j]);
            if (lane == 0 && r < M && c < N) y[(long)r * ldy + c] = v;
        }
    }
}

/* Fallback narrow-N kernel (M > 8 and N < 8): 1 wave per (m, n), DPP wave sum. */
template <bool W_BF16>
__global__ void __launch_bounds__(32) gemm_nt_f32_kernel(const uint16_t* __restrict__ x,
                                                         const void* __restrict__ w,
                                                         float* __restrict__ y,
                                                         int K, long ldx, long ldw, long ldy) {
    const int m = (int)blockIdx.y;
    const int n = (int)blockIdx.x;
    const int lane = (int)threadIdx.x;
    const uint16_t* xr = x + (long)m * ldx;
    const void* wr = W_BF16 ? (const void*)((const uint16_t*)w + (long)n * ldw)
                            : (const void*)((const float*)w + (long)n * ldw);
    constexpr int kU = 8;
    float acc = 0.0f;
    int k = lane;
    for (; k + 32 * (kU - 1) < K; k += 32 * kU) {
        float xv[kU], wv[kU];
#pragma unroll
        for (int u = 0; u < kU; ++u) {
            xv[u] = bf16_to_f32(xr[k + 32 * u]);
            wv[u] = load_w_f32<W_BF16>(wr, k + 32 * u);
        }
#pragma unroll
        for (int u = 0; u < kU; ++u) acc = fmaf(xv[u], wv[u], acc);
    }
    for (; k < K; k += 32)
        acc = fmaf(bf16_to_f32(xr[k]), load_w_f32<W_BF16>(wr, k), acc);
    acc = r2d_wave_sum(acc);
    if (lane == 0) y[(long)m * ldy + n] = acc;
}

}  /* namespace */

extern "C" int r2d_rad_gemm_nt_f32(const RadArgs* a, RadStream stream) {
    const RadTensor* X = r2d_opt(a, 0);
    const RadTensor* W = r2d_opt(a, 1);
    const RadTensor* Y = r2d_opt(a, 2);
    if (!X || !W || !Y) return R2D_NO(RAD_E_INVAL);
    bool w_bf16 = false;
    if (const char* wd = r2d_gets(a, "w_dtype")) {
        if (std::strcmp(wd, "bf16") == 0) w_bf16 = true;
        else if (std::strcmp(wd, "f32") != 0) return R2D_NO(RAD_E_UNSUPPORTED);
    }
    const uint32_t expected_wdt = w_bf16 ? RAD_BF16 : RAD_F32;
    if (X->dtype != RAD_BF16 || W->dtype != expected_wdt || Y->dtype != RAD_F32)
        return R2D_NO(RAD_E_DTYPE);
    const char* dt = r2d_gets(a, "dtype");
    if (dt && *dt && std::strcmp(dt, "bf16")) return R2D_NO(RAD_E_DTYPE);

    const long long K = r2d_geti_or(a, "K", r2d_dim(W, (int)W->rank - 1));
    const long long N = r2d_geti_or(a, "N", K > 0 ? r2d_numel(W) / K : 0);
    if (K <= 0 || N <= 0 || r2d_numel(W) < N * K) return R2D_NO(RAD_E_SHAPE);
    long long M = 0, Mx = 0;
    const long long ldy = r2d_rows_pitch(Y, N, &M);
    const long long ldx = r2d_rows_pitch(X, K, &Mx);
    long long Mw = 0;
    const long long ldw = r2d_rows_pitch(W, K, &Mw);
    if (ldy < 0 || ldx < 0 || ldw < 0) return R2D_NO(RAD_E_STRIDE);
    if (M <= 0 || Mx < M || Mw < N) return R2D_NO(RAD_E_SHAPE);
    if (M > 65535 || N > 0x7fffffffll) return R2D_NO(RAD_E_SHAPE);

    const bool chain = r2d_geti_or(a, "chain", 0) != 0 && M <= 64;
    if (M <= 8 && K <= 0x7fffffffll) {
        dim3 grid((unsigned)((N + 3) / 4), 1);
        int rc = RAD_OK;
#define R2D_GNF32_DEC(WB, MTV)                                                                   \
        rc = chain ? R2D_EMIT(stream, (gemm_nt_f32_decode_kernel<WB, MTV, r4dchain>), grid,      \
                              dim3(128), 0, (const uint16_t*)r2d_p(X), r2d_p(W),                 \
                              (float*)r2d_p(Y), (int)M, (int)N, (int)K, ldx, ldw, ldy)           \
                   : R2D_EMIT(stream, (gemm_nt_f32_decode_kernel<WB, MTV, R2dUnchained>), grid,  \
                              dim3(128), 0, (const uint16_t*)r2d_p(X), r2d_p(W),                 \
                              (float*)r2d_p(Y), (int)M, (int)N, (int)K, ldx, ldw, ldy)
        if (w_bf16) {
            if (M == 1)      R2D_GNF32_DEC(true, 1);
            else if (M <= 4) R2D_GNF32_DEC(true, 4);
            else             R2D_GNF32_DEC(true, 8);
        } else {
            if (M == 1)      R2D_GNF32_DEC(false, 1);
            else if (M <= 4) R2D_GNF32_DEC(false, 4);
            else             R2D_GNF32_DEC(false, 8);
        }
#undef R2D_GNF32_DEC
        if (rc != RAD_OK) return rc;
    } else if (w_bf16 && M >= 32 && N >= 32 && K <= 0x7fffffffll && (K & 7) == 0 &&
               (((uintptr_t)r2d_p(X) & 15u) == 0) && (((uintptr_t)r2d_p(W) & 15u) == 0) &&
               ((ldx & 7) == 0) && ((ldw & 7) == 0)) {
        dim3 grid((unsigned)((N + 31) / 32), (unsigned)((M + 31) / 32));
        hipLaunchKernelGGL(gemm_nt_f32_tiled32_bf16_kernel, grid, 512, 0,
            (hipStream_t)stream, (const uint16_t*)r2d_p(X), (const uint16_t*)r2d_p(W),
            (float*)r2d_p(Y), (int)M, (int)N, (int)K, ldx, ldw, ldy);
    } else if (M > 8 && N >= 8 && K <= 0x7fffffffll) {
        dim3 grid((unsigned)((N + 15) / 16), (unsigned)((M + 15) / 16));
        const bool aligned = ((((uintptr_t)r2d_p(X) & 7u) == 0) && ((ldx & 3) == 0)) &&
                             (w_bf16 ? ((((uintptr_t)r2d_p(W) & 7u) == 0) && ((ldw & 3) == 0))
                                     : ((((uintptr_t)r2d_p(W) & 15u) == 0) && ((ldw & 3) == 0)));
        if (w_bf16) {
            if (aligned)
                hipLaunchKernelGGL((gemm_nt_f32_tiled_kernel<true, true>), grid, 256, 0,
                    (hipStream_t)stream, (const uint16_t*)r2d_p(X), r2d_p(W), (float*)r2d_p(Y),
                    (int)M, (int)N, (int)K, ldx, ldw, ldy);
            else
                hipLaunchKernelGGL((gemm_nt_f32_tiled_kernel<true, false>), grid, 256, 0,
                    (hipStream_t)stream, (const uint16_t*)r2d_p(X), r2d_p(W), (float*)r2d_p(Y),
                    (int)M, (int)N, (int)K, ldx, ldw, ldy);
        } else {
            if (aligned)
                hipLaunchKernelGGL((gemm_nt_f32_tiled_kernel<false, true>), grid, 256, 0,
                    (hipStream_t)stream, (const uint16_t*)r2d_p(X), r2d_p(W), (float*)r2d_p(Y),
                    (int)M, (int)N, (int)K, ldx, ldw, ldy);
            else
                hipLaunchKernelGGL((gemm_nt_f32_tiled_kernel<false, false>), grid, 256, 0,
                    (hipStream_t)stream, (const uint16_t*)r2d_p(X), r2d_p(W), (float*)r2d_p(Y),
                    (int)M, (int)N, (int)K, ldx, ldw, ldy);
        }
    } else {
        dim3 grid((unsigned)N, (unsigned)M);
        if (w_bf16)
            hipLaunchKernelGGL((gemm_nt_f32_kernel<true>), grid, 32, 0, (hipStream_t)stream,
                (const uint16_t*)r2d_p(X), r2d_p(W), (float*)r2d_p(Y), (int)K, ldx, ldw, ldy);
        else
            hipLaunchKernelGGL((gemm_nt_f32_kernel<false>), grid, 32, 0, (hipStream_t)stream,
                (const uint16_t*)r2d_p(X), r2d_p(W), (float*)r2d_p(Y), (int)K, ldx, ldw, ldy);
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
