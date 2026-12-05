/* cdna_gemm_bf16.hip -- skinny bf16/f16 GEMM (`gemm_nt`, M <= 16) and f32 GEMM (`gemm_nt_f32`)
 * for AMD CDNA (gfx908, Instinct MI100, Wave64).
 */

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <cstring>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_tiling.h"
#include "cdna_args.h"
#include "cdna_launch.h"

namespace {

constexpr int kBlockThreads = 256;
constexpr int kChunkK       = 128;

#if defined(__has_builtin)
#  if __has_builtin(__builtin_nontemporal_load)
#    define CDNA_HAS_NT 1
#  endif
#endif
#ifndef CDNA_HAS_NT
#  define CDNA_HAS_NT 0
#endif

__device__ __forceinline__ uint4 widen8_bf16(uint4 w)
{
    return make_uint4(bf16x2_to_f16x2(w.x), bf16x2_to_f16x2(w.y),
                      bf16x2_to_f16x2(w.z), bf16x2_to_f16x2(w.w));
}

template <int NT>
__device__ __forceinline__ uint4 loadw8(const uint16_t* p)
{
#if CDNA_HAS_NT
    if (NT) {
        typedef unsigned int v4u __attribute__((ext_vector_type(4)));
        const v4u t = __builtin_nontemporal_load((const v4u*)p);
        uint4 r;
        __builtin_memcpy(&r, &t, 16);
        return r;
    }
#else
    (void)NT;
#endif
    return *(const uint4*)p;
}

template <int MT, int F16, int NT>
__global__ void __launch_bounds__(kBlockThreads) CDNA_WAVES(4)
gemm_skinny_bf16_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
                        uint16_t* __restrict__ y, int M, int N, int K,
                        long long a_ld, long long y_ld)
{
    constexpr int STEPS = MT * (kChunkK / 8);

    __shared__ __align__(16) uint16_t sA[MT * kChunkK];

    const int lane   = (int)threadIdx.x & (kWave - 1);
    const int warp   = (int)threadIdx.x / kWave;
    const int subrow = lane >> 4;
    const int klane  = lane & 15;
    const int n      = (int)blockIdx.x * 16 + warp * 4 + subrow;
    const bool live  = n < N;

    const uint16_t* brow = b + (long long)(live ? n : N - 1) * K;
    const int nsteps = M < MT ? M : MT;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    const int kc = klane * 8;
    for (int k0 = 0; k0 < K; k0 += kChunkK) {
        for (int j = (int)threadIdx.x; j < STEPS; j += kBlockThreads) {
            const int r = j / (kChunkK / 8), c8 = j % (kChunkK / 8);
            const int k = k0 + c8 * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < nsteps && k < K) v = *(const uint4*)(a + (long long)r * a_ld + k);
            *(uint4*)&sA[srow(r, c8, kChunkK)] = F16 ? v : widen8_bf16(v);
        }
        __syncthreads();

        if (live && k0 + kc < K) {
            const uint4 wv = loadw8<NT>(brow + k0 + kc);
            const uint32_t w0 = F16 ? wv.x : bf16x2_to_f16x2(wv.x);
            const uint32_t w1 = F16 ? wv.y : bf16x2_to_f16x2(wv.y);
            const uint32_t w2 = F16 ? wv.z : bf16x2_to_f16x2(wv.z);
            const uint32_t w3 = F16 ? wv.w : bf16x2_to_f16x2(wv.w);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < nsteps) {
                    const int s = srow_pair(m, kc, kChunkK);
                    acc[m] = dot2_f16x2(*(const uint32_t*)&sA[s],     w0, acc[m]);
                    acc[m] = dot2_f16x2(*(const uint32_t*)&sA[s + 2], w1, acc[m]);
                    acc[m] = dot2_f16x2(*(const uint32_t*)&sA[s + 4], w2, acc[m]);
                    acc[m] = dot2_f16x2(*(const uint32_t*)&sA[s + 6], w3, acc[m]);
                }
            }
        }
        __syncthreads();
    }

    if (live) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < nsteps) {
                const float v = cdna_xor_sum<16>(acc[m]);
                if (klane == 0)
                    y[(long long)m * y_ld + n] = F16 ? f32_to_f16(v) : f32_to_bf16(v);
            }
        }
    }
}

/* ---- narrow N (a delta net's a|b projection: N = 96): the 16-row skinny kernel would launch N/16
 * blocks that each walk all of K. Here a block takes one output row, its 256 threads split K by 8
 * columns, and the block reduces each token's partial sum. f32 arithmetic on the 16-bit operands. */
__device__ __forceinline__ float h2f_lo(uint32_t w, int f16)
{
    return f16 ? (float)__builtin_bit_cast(_Float16, (uint16_t)(w & 0xffffu)) : __uint_as_float(w << 16);
}
__device__ __forceinline__ float h2f_hi(uint32_t w, int f16)
{
    return f16 ? (float)__builtin_bit_cast(_Float16, (uint16_t)(w >> 16)) : __uint_as_float(w & 0xffff0000u);
}

template <int MT, int F16>
__global__ void __launch_bounds__(256)
gemm_rowsplit_kernel(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b,
                     uint16_t* __restrict__ y, int M, int N, int K, long long a_ld, long long y_ld)
{
    __shared__ float red[4][MT];
    const int tid = (int)threadIdx.x, n = (int)blockIdx.x;
    const uint16_t* brow = b + (long long)n * K;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int k = tid * 8; k < K; k += 256 * 8) {
        const uint4 wv = *(const uint4*)(brow + k);
        const uint32_t w[4] = { wv.x, wv.y, wv.z, wv.w };
        float wf[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) { wf[2 * i] = h2f_lo(w[i], F16); wf[2 * i + 1] = h2f_hi(w[i], F16); }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint4 av = *(const uint4*)(a + (long long)m * a_ld + k);
                const uint32_t x[4] = { av.x, av.y, av.z, av.w };
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[m] = fmaf(h2f_lo(x[i], F16), wf[2 * i], acc[m]);
                    acc[m] = fmaf(h2f_hi(x[i], F16), wf[2 * i + 1], acc[m]);
                }
            }
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = cdna_xor_sum<64>(acc[m]);
    if ((tid & 63) == 0)
#pragma unroll
        for (int m = 0; m < MT; ++m) red[tid >> 6][m] = acc[m];
    __syncthreads();
    if (tid < MT && tid < M) {
        const float v = red[0][tid] + red[1][tid] + red[2][tid] + red[3][tid];
        y[(long long)tid * y_ld + n] = F16 ? f32_to_f16(v) : f32_to_bf16(v);
    }
}

/* ---- gemm_nt_bias: CDNA1 MFMA 16x16x8bf16 64x64 tiled GEMM with bias + act + res epilogue --- */
__device__ __forceinline__ float nb_act_eval(int act, float t)
{
    if (act == 1) return 0.5f * t * (1.0f + erff(t * 0.70710678118654752f));
    if (act == 2) {
        const float u = 0.7978845608028654f * (t + 0.044715f * t * t * t);
        return 0.5f * t * (1.0f + tanhf(u));
    }
    return t;
}

__global__ void __launch_bounds__(kBlockThreads)
gemm_nt_bias_mfma_kernel(const uint16_t* __restrict__ A, const uint16_t* __restrict__ W,
                         const void* __restrict__ Bias, const uint16_t* __restrict__ Res,
                         uint16_t* __restrict__ C, int M, int N, int K,
                         long long lda, long long ldw, long long ldc, long long ldr,
                         int act, int bias_f32, int has_res)
{
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int wid  = (int)threadIdx.x / kWave;
    const int wm   = wid >> 1;    /* 0..1 */
    const int wn   = wid & 1;     /* 0..1 */
    const int r    = lane & 15;
    const int g    = lane >> 4;   /* 0..3 */

    const int m0 = (int)blockIdx.y * 64 + wm * 32;
    const int n0 = (int)blockIdx.x * 64 + wn * 32;

    v4float acc[2][2];
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn)
            acc[tm][tn] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int k0 = 0; k0 < K; k0 += 8) {
        const int k = k0 + 2 * g;
        v2short af[2], bf[2];
#pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int m_a = m0 + tm * 16 + r;
            uint16_t tmp[2] = {0, 0};
            if (m_a < M) {
                for (int j = 0; j < 2; ++j)
                    if (k + j < K) tmp[j] = A[(long long)m_a * lda + k + j];
            }
            __builtin_memcpy(&af[tm], tmp, 4);
        }
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n_b = n0 + tn * 16 + r;
            uint16_t tmp[2] = {0, 0};
            if (n_b < N) {
                for (int j = 0; j < 2; ++j)
                    if (k + j < K) tmp[j] = W[(long long)n_b * ldw + k + j];
            }
            __builtin_memcpy(&bf[tn], tmp, 4);
        }
#pragma unroll
        for (int tm = 0; tm < 2; ++tm)
#pragma unroll
            for (int tn = 0; tn < 2; ++tn)
                acc[tm][tn] = mfma_bf16(af[tm], bf[tn], acc[tm][tn]);
    }

#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            const int n = n0 + tn * 16 + r;
            if (n >= N) continue;
            const float bv = bias_f32 ? ((const float*)Bias)[n]
                                      : bf16_to_f32(((const uint16_t*)Bias)[n]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int m = m0 + tm * 16 + 4 * g + e;
                if (m < M) {
                    float t = bf16_to_f32(f32_to_bf16(acc[tm][tn][e] + bv));
                    if (act) t = bf16_to_f32(f32_to_bf16(nb_act_eval(act, t)));
                    if (has_res)
                        t = bf16_to_f32(f32_to_bf16(bf16_to_f32(Res[(long long)m * ldr + n]) + t));
                    C[(long long)m * ldc + n] = f32_to_bf16(t);
                }
            }
        }
    }
}

}  // namespace

extern "C" int64_t cdna_rad_gemm_nt_bf16_m16_scratch(const RadArgs* a)
{
    (void)a;
    return 0;
}

extern "C" int cdna_rad_gemm_nt_bf16_m16(const RadArgs* a, RadStream stream)
{
    const RadTensor* A = cdna_opt(a, 0);
    const RadTensor* B = cdna_opt(a, 1);
    const RadTensor* Y = cdna_opt(a, 2);
    if (!A || !B || !Y) return CDNA_NO(RAD_E_INVAL);
    if (A->dtype != B->dtype || A->dtype != Y->dtype ||
        (A->dtype != RAD_BF16 && A->dtype != RAD_F16))
        return CDNA_NO(RAD_E_DTYPE);

    long long N = cdna_geti_or(a, "N", cdna_dim(B, 0));
    long long K = cdna_geti_or(a, "K", cdna_dim(B, 1));
    if (N <= 0 || K <= 0 || (K % 8) != 0) return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(B) < N * K || !cdna_contig(B)) return CDNA_NO(RAD_E_STRIDE);

    long long M = 0, ma = 0;
    const long long y_ld = cdna_rows_pitch(Y, N, &M);
    const long long a_ld = cdna_rows_pitch(A, K, &ma);
    if (y_ld < 0 || a_ld < 0 || (a_ld % 8) != 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || M > 16 || ma < M) return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_aligned(cdna_p(A), 16) || !cdna_aligned(cdna_p(B), 16)) return CDNA_NO(RAD_E_ALIGN);

    CdnaGemmCfg cfg;
    cdna_cfg_gemm(a, &cfg);
    const int f16 = (A->dtype == RAD_F16);
    const int nt  = cfg.nt ? 1 : 0;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;

    if (N < 512) {
#define LAUNCH_RS(MTV)                                                                       \
    do {                                                                                     \
        if (!f16) CDNA_KLAUNCH(CDNA_KNAME((gemm_rowsplit_kernel<MTV, 0>)), dim3((unsigned)N), dim3(256), s, \
                               (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B),       \
                               (uint16_t*)cdna_p(Y), (int)M, (int)N, (int)K, a_ld, y_ld);    \
        else      CDNA_KLAUNCH(CDNA_KNAME((gemm_rowsplit_kernel<MTV, 1>)), dim3((unsigned)N), dim3(256), s, \
                               (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B),       \
                               (uint16_t*)cdna_p(Y), (int)M, (int)N, (int)K, a_ld, y_ld);    \
    } while (0)
        if      (M == 1) LAUNCH_RS(1);
        else if (M <= 2) LAUNCH_RS(2);
        else if (M <= 4) LAUNCH_RS(4);
        else if (M <= 8) LAUNCH_RS(8);
        else             LAUNCH_RS(16);
#undef LAUNCH_RS
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }

#define LAUNCH_M16(MTV, F16V, NTV)                                                           \
    do {                                                                                     \
        const dim3 grid((unsigned)((N + 15) / 16)), block(kBlockThreads);                    \
        CDNA_KLAUNCH(CDNA_KNAME((gemm_skinny_bf16_kernel<MTV, F16V, NTV>)), grid, block, s,  \
                     (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(B),                 \
                     (uint16_t*)cdna_p(Y), (int)M, (int)N, (int)K, a_ld, y_ld);              \
    } while (0)
#define LAUNCH_M16_MT(MTV)                                                                   \
    do {                                                                                     \
        if (!f16) { if (nt) LAUNCH_M16(MTV, 0, 1); else LAUNCH_M16(MTV, 0, 0); }             \
        else      { if (nt) LAUNCH_M16(MTV, 1, 1); else LAUNCH_M16(MTV, 1, 0); }             \
    } while (0)
    if      (M == 1) LAUNCH_M16_MT(1);
    else if (M <= 2) LAUNCH_M16_MT(2);
    else if (M <= 4) LAUNCH_M16_MT(4);
    else if (M <= 8) LAUNCH_M16_MT(8);
    else             LAUNCH_M16_MT(16);
#undef LAUNCH_M16_MT
#undef LAUNCH_M16
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int cdna_rad_gemm_nt_bias(const RadArgs* a, RadStream stream)
{
    const RadTensor* A = cdna_opt(a, 0);
    const RadTensor* W = cdna_opt(a, 1);
    const RadTensor* B = cdna_opt(a, 2);
    const RadTensor* R = cdna_opt(a, 3);
    const RadTensor* Y = cdna_opt(a, 4);
    if (!A || !W || !B || !Y) return CDNA_NO(RAD_E_INVAL);
    if (A->dtype != RAD_BF16 || W->dtype != RAD_BF16 || Y->dtype != RAD_BF16)
        return CDNA_NO(RAD_E_DTYPE);
    if (B->dtype != RAD_F32 && B->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    const bool has_res = (R && R->data != nullptr);
    if (has_res && R->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (!cdna_contig(W) || !cdna_contig(B)) return CDNA_NO(RAD_E_STRIDE);

    const char* act_s = cdna_gets(a, "act");
    int act = 0;
    if (act_s && *act_s) {
        if      (!std::strcmp(act_s, "gelu"))      act = 1;
        else if (!std::strcmp(act_s, "gelu_tanh")) act = 2;
        else if (std::strcmp(act_s, "none") != 0)  return CDNA_NO(RAD_E_SCHEMA);
    }
    const char* dt = cdna_gets(a, "dtype");
    if (dt && *dt && std::strcmp(dt, "bf16") != 0) return CDNA_NO(RAD_E_DTYPE);

    const long long K = cdna_geti_or(a, "K", cdna_dim(W, (int)W->rank - 1));
    const long long N = cdna_geti_or(a, "N", K > 0 ? cdna_numel(W) / K : 0);
    if (K <= 0 || N <= 0 || cdna_numel(W) < N * K || cdna_numel(B) < N)
        return CDNA_NO(RAD_E_SHAPE);
    long long M = 0, ma = 0, mw = 0, mr = 0;
    const long long ldc = cdna_rows_pitch(Y, N, &M);
    const long long lda = cdna_rows_pitch(A, K, &ma);
    const long long ldw = cdna_rows_pitch(W, K, &mw);
    const long long ldr = has_res ? cdna_rows_pitch(R, N, &mr) : 0;
    if (ldc < 0 || lda < 0 || ldw < 0 || ldr < 0) return CDNA_NO(RAD_E_STRIDE);
    if (M <= 0 || ma < M || mw < N || (has_res && mr < M)) return CDNA_NO(RAD_E_SHAPE);

    const dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64)), block(kBlockThreads);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    CDNA_KLAUNCH(gemm_nt_bias_mfma_kernel, grid, block, s,
                 (const uint16_t*)cdna_p(A), (const uint16_t*)cdna_p(W), cdna_p(B),
                 has_res ? (const uint16_t*)cdna_p(R) : nullptr, (uint16_t*)cdna_p(Y),
                 (int)M, (int)N, (int)K, lda, ldw, ldc, ldr,
                 act, (B->dtype == RAD_F32) ? 1 : 0, has_res ? 1 : 0);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
