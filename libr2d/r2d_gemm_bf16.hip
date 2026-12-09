/* r2d_gemm_bf16.hip -- the bf16 trunk GEMM on RDNA2 (gemm_nt, dtype="bf16").
 *
 *   y[M, N] = a[M, K] @ b[N, K]^T, f32 accumulation, one bf16 narrowing on the store.
 *
 * Serves every M >= 1, N >= 1, K >= 1, in two arms:
 *
 *   decode (M <= 16): the weight rows stream through the lanes and the activation tile is staged
 *     in LDS once per K chunk, so the 2 to 32 MiB a decode step reads are read once each, at 128 B
 *     a weight row a step (KL = 8 lanes x 16 B), which is what a decode spends its time on: at
 *     M = 1 this kernel moves b's bytes and nothing else.
 *
 *   tiled (M > 17): a 64 x 64 tile of the output, four waves (128 threads), each wave a 32 x 32
 *     quarter, 4 x 8 outputs a lane. Both operands are staged in LDS per 32-element K stage and
 *     the lane reuses its 4 activation dwords across 8 weight columns and its 8 weight dwords
 *     across 4 rows: 256 MACs for 48 LDS dwords.
 *
 * Numerics: every product is an f32 MAC, added one rounding at a time, with no FMA contraction
 * (rad_hipify compiles this file -ffp-contract=off) and no reassociation across k. That is
 * libref's definition, with one qualification: the tiled arm carries each output through the
 * whole K in one lane, so its answer is libref's bit for bit, while the decode arm splits K over
 * KL = 8 lanes and sums the eight partials in a lane tree, which is a different order of the same
 * arithmetic -- 4e-5 rel_l2 at M <= 16 and up to one bf16 step on an element where that moves it
 * across a rounding boundary. bf16 is widened by a 16-bit shift, so no f16 range limit applies.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_plugin.h"
#include "r2d_tile64.h"

namespace {

/* ================================================================== decode arm (M <= 16)
 *
 * KL lanes walk one weight row: lane kl holds the 8 bf16 at k = s*KL*8 + kl*8. All MT activation
 * rows are read from LDS, so the weight dword is reused MT times and each block covers
 * (NTHR/32) * (32/KL) weight rows.
 */
template <int MT, int KL, int NTHR, bool ALIGNED16>
__global__ __launch_bounds__(NTHR) void gemm_bf16_decode_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y, int M, int N, int K, int a_ld, int b_ld, int y_ld) {
    constexpr int kWaves    = NTHR / kWave;
    constexpr int kRowsWave = kWave / KL;
    constexpr int kRowsBlk  = kWaves * kRowsWave;
    constexpr int kSteps    = 2;
    constexpr int kChunkK   = kSteps * KL * 8;      /* 8-heavy enough to hide the barriers */
    constexpr int kUnitsRow = kChunkK / 8;
    constexpr int kChunkW   = kChunkK / 2;          /* dwords of one staged activation row */

    __shared__ __align__(16) uint32_t sA[MT][kChunkW];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int wr   = lane / KL;                     /* weight row inside the wave */
    const int kl   = lane & (KL - 1);

    const int n = (int)blockIdx.x * kRowsBlk + wave * kRowsWave + wr;
    const bool live = n < N;
    const uint16_t* __restrict__ b_row = live ? (B + (size_t)n * b_ld) : B;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kChunkK) {
        constexpr int kTotal = MT * kUnitsRow;
        for (int idx = tid; idx < kTotal; idx += NTHR) {
            const int r  = idx / kUnitsRow;
            const int c8 = idx % kUnitsRow;
            const int rr = (r < M) ? r : (M - 1);
            const int k  = k0 + c8 * 8;
            uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
            if (k + 8 <= K && ALIGNED16) {
                const r2d_u32x4 v =
                    *(const __attribute__((address_space(1))) r2d_u32x4*)(A + (size_t)rr * a_ld + k);
                d0 = v.x; d1 = v.y; d2 = v.z; d3 = v.w;
            } else {
                const uint16_t* __restrict__ a_row = A + (size_t)rr * a_ld;
                const uint32_t e0 = (k + 0 < K) ? ldg_u16(a_row + k + 0) : 0u;
                const uint32_t o0 = (k + 1 < K) ? ldg_u16(a_row + k + 1) : 0u;
                const uint32_t e1 = (k + 2 < K) ? ldg_u16(a_row + k + 2) : 0u;
                const uint32_t o1 = (k + 3 < K) ? ldg_u16(a_row + k + 3) : 0u;
                const uint32_t e2 = (k + 4 < K) ? ldg_u16(a_row + k + 4) : 0u;
                const uint32_t o2 = (k + 5 < K) ? ldg_u16(a_row + k + 5) : 0u;
                const uint32_t e3 = (k + 6 < K) ? ldg_u16(a_row + k + 6) : 0u;
                const uint32_t o3 = (k + 7 < K) ? ldg_u16(a_row + k + 7) : 0u;
                d0 = e0 | (o0 << 16);
                d1 = e1 | (o1 << 16);
                d2 = e2 | (o2 << 16);
                d3 = e3 | (o3 << 16);
            }
            *(r2d_u32x4*)(&sA[r][c8 * 4]) = r2d_u32x4{ d0, d1, d2, d3 };
        }
        __syncthreads();

        if (live) {
#pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                const int k = k0 + s * (KL * 8) + kl * 8;
                uint32_t bw[4] = { 0u, 0u, 0u, 0u };
                if (k < K) {
                    const uint16_t* __restrict__ bp = b_row + k;
                    if (k + 8 <= K && ALIGNED16) {
                        const r2d_u32x4 v =
                            *(const __attribute__((address_space(1))) r2d_u32x4*)bp;
                        bw[0] = v.x; bw[1] = v.y; bw[2] = v.z; bw[3] = v.w;
                    } else {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const uint32_t lo = (k + 2 * i < K) ? ldg_u16(bp + 2 * i) : 0u;
                            const uint32_t hi = (k + 2 * i + 1 < K) ? ldg_u16(bp + 2 * i + 1) : 0u;
                            bw[i] = lo | (hi << 16);
                        }
                    }
                }
                const int a_off = s * (KL * 4) + kl * 4;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const r2d_u32x4 aw = *(const r2d_u32x4*)(&sA[m][a_off]);
                    float v = acc[m];
                    v = v + bf16w_lo(aw.x) * bf16w_lo(bw[0]);
                    v = v + bf16w_hi(aw.x) * bf16w_hi(bw[0]);
                    v = v + bf16w_lo(aw.y) * bf16w_lo(bw[1]);
                    v = v + bf16w_hi(aw.y) * bf16w_hi(bw[1]);
                    v = v + bf16w_lo(aw.z) * bf16w_lo(bw[2]);
                    v = v + bf16w_hi(aw.z) * bf16w_hi(bw[2]);
                    v = v + bf16w_lo(aw.w) * bf16w_lo(bw[3]);
                    v = v + bf16w_hi(aw.w) * bf16w_hi(bw[3]);
                    acc[m] = v;
                }
            }
        }
        __syncthreads();
    }

    if (live) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float tot = r2d_xor_sum<KL>(acc[m]);
            if (kl == 0 && m < M) Y[(size_t)m * y_ld + n] = f32_to_bf16(tot);
        }
    }
}

/* ================================================================== tiled arm (M > 16)
 *
 * The 64 x 64 tile r2d_tile64.h holds: both bf16 GEMMs of this library are that kernel over a
 * different store, and its header states the geometry, the LDS layout and the summation order.
 */

}  /* namespace */

/* 3-operand gemm_nt schema: [a, b, y]. */
extern "C" int r2d_rad_gemm_bf16(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const char* dt = r2d_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return R2D_NO(RAD_E_DTYPE);

    const RadTensor* A = r2d_opt(a, 0);
    const RadTensor* B = r2d_opt(a, 1);
    const RadTensor* Y = r2d_opt(a, 2);
    if (!A || !B || !Y) return R2D_NO(RAD_E_INVAL);
    if (!r2d_is_bf16(A) || !r2d_is_bf16(B) || !r2d_is_bf16(Y)) return R2D_NO(RAD_E_DTYPE);

    const long long N = r2d_geti_or(a, "N", B->rank >= 2 ? r2d_dim(B, (int)B->rank - 2) : 0);
    const long long K = r2d_geti_or(a, "K", B->rank >= 2 ? r2d_dim(B, (int)B->rank - 1) : 0);
    if (N < 1 || K < 1 || N > 0x7fffffffLL || K > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);

    const long long ynel = r2d_numel(Y);
    if (ynel < N || (ynel % N) != 0) return R2D_NO(RAD_E_SHAPE);
    const long long M = ynel / N;
    if (M < 1 || M > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(A) < M * K || r2d_numel(B) < N * K) return R2D_NO(RAD_E_SHAPE);

    long long arows = 0, brows = 0, yrows = 0;
    const long long a_ld = r2d_rows_pitch(A, K, &arows);
    const long long b_ld = r2d_rows_pitch(B, K, &brows);
    const long long y_ld = r2d_rows_pitch(Y, N, &yrows);
    if (a_ld < K || b_ld < K || y_ld < N) return R2D_NO(RAD_E_STRIDE);
    if (arows < M || brows < N || yrows < M) return R2D_NO(RAD_E_SHAPE);

    const bool aligned16 = r2d_aligned(r2d_p(A), 16) && r2d_aligned(r2d_p(B), 16) &&
                           ((a_ld % 8) == 0) && ((b_ld % 8) == 0);
    const hipStream_t st = (hipStream_t)stream;

    const uint16_t* Ap = (const uint16_t*)r2d_p(A);
    const uint16_t* Bp = (const uint16_t*)r2d_p(B);
    uint16_t*       Yp = (uint16_t*)r2d_wp(Y);

    if (M <= 16) {
        /* 8 lanes a weight row, 4 rows a wave, 8 waves a block: 32 weight rows a block. Every
         * activation row rides along in LDS, so one weight dword serves all MT of them. */
        constexpr int kDecThreads = 256;
        constexpr int kDecKL      = 8;
        constexpr int kDecRowsBlk = (kDecThreads / kWave) * (kWave / kDecKL);
#define R2D_BF16_DEC(MTV)                                                                        \
        do {                                                                                     \
            const dim3 grid((unsigned)((N + kDecRowsBlk - 1) / kDecRowsBlk));                     \
            const dim3 block((unsigned)kDecThreads);                                             \
            if (aligned16) {                                                                     \
                gemm_bf16_decode_kernel<MTV, kDecKL, kDecThreads, true><<<grid, block, 0, st>>>(  \
                    Ap, Bp, Yp, (int)M, (int)N, (int)K, (int)a_ld, (int)b_ld, (int)y_ld);        \
            } else {                                                                             \
                gemm_bf16_decode_kernel<MTV, kDecKL, kDecThreads, false><<<grid, block, 0, st>>>( \
                    Ap, Bp, Yp, (int)M, (int)N, (int)K, (int)a_ld, (int)b_ld, (int)y_ld);        \
            }                                                                                    \
        } while (0)
        if (M <= 1)       R2D_BF16_DEC(1);
        else if (M <= 2)  R2D_BF16_DEC(2);
        else if (M <= 4)  R2D_BF16_DEC(4);
        else if (M <= 8)  R2D_BF16_DEC(8);
        else              R2D_BF16_DEC(16);
#undef R2D_BF16_DEC
    } else {
        const dim3 grid((unsigned)((N + r2d::kTileTN - 1) / r2d::kTileTN),
                        (unsigned)((M + r2d::kTileTM - 1) / r2d::kTileTM));
        const dim3 block((unsigned)r2d::kTileThreads);
        if (aligned16) {
            r2d::tile64_kernel<true, r2d::StorePlain><<<grid, block, 0, st>>>(
                Ap, Bp, Yp, (int)M, (int)N, (int)K, (int)a_ld, (int)b_ld, (int)y_ld,
                r2d::StorePlain{});
        } else {
            r2d::tile64_kernel<false, r2d::StorePlain><<<grid, block, 0, st>>>(
                Ap, Bp, Yp, (int)M, (int)N, (int)K, (int)a_ld, (int)b_ld, (int)y_ld,
                r2d::StorePlain{});
        }
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
