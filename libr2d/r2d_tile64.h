/* r2d_tile64.h -- the 64 x 64 output tile every bf16 GEMM in libr2d is built on.
 *
 *   y[M, N] = a[M, K] @ b[N, K]^T, f32 accumulation in ascending k, one narrowing per output
 *
 * 128 threads = 4 waves. Block tile 64 x 64, wave tile 32 x 32 (wave w: 32 rows at w>>1, 32
 * columns at w&1). Inside a wave the lanes are 8 rows x 4 columns, and a lane holds 4 rows
 * (lr + 8i) by 8 columns (lc + 4j) of that quarter: 32 f32 accumulators. Every output is owned by
 * one lane for the whole K, so the accumulation is a serial chain in ascending k -- libref's
 * definition -- with no cross-lane reduction anywhere.
 *
 * The stage stride is 20 dwords: 16 dwords of 32 bf16 plus 4 of padding. Rows land on banks
 * 20*i apart, whose low five bits are distinct for the 8 rows a lane group reads, so neither the
 * activation nor the weight fetch replays.
 *
 * A K tail stages zeros, and a zero product added to the chain is exact, so K need not be a
 * multiple of the tile.
 *
 * The tiling is three pieces so that a GEMM whose activation rows are gathered rather than strided
 * (moe_gemm) is the same tile over a different row source: `stage64` fills one LDS plane from a row
 * source, `tile64_mac` runs one K stage's products, `Ep` is the store. `tile64_kernel` is what the
 * three add up to for a dense operand, and it is what gemm_nt and gemm_nt_bias launch.
 *
 * Rows a source has no pointer for stage zeros, so a row outside the operand, or one the caller
 * says contributes nothing, costs the LDS traffic of a tile and no global read.
 *
 * `Ep` is the store: `uint16_t ep(int m, int n, float acc)` returns the bf16 the output holds, so
 * gemm_nt's store (one narrowing) and gemm_nt_bias's (bias, activation, residual, each rounded as
 * a separate tensor would be) are the same kernel over one arithmetic core. It runs in the thread
 * that owns the element, which is what lets a residual be the output's own memory.
 */
#ifndef R2D_TILE64_H
#define R2D_TILE64_H

#include "r2d_common.h"

namespace r2d {

constexpr int kTileThreads = 128;
constexpr int kTileKC        = 32;          /* bf16 per K stage */
constexpr int kTilePad       = kTileKC / 2 + 4;
constexpr int kTileTM        = 64;
constexpr int kTileTN        = 64;

/* One plane of a K stage: rows `k0 + 0 .. k0 + kTileKC` of the operand, from `row(i)` -- the base
 * of the stage's row i, or nullptr for a row of zeros. Sixteen-byte chunks where the geometry
 * allows one, else the scalar tail. */
template <bool ALIGNED16, int NROW, class RowFn>
__device__ __forceinline__ void stage64(uint32_t (&s)[NROW][kTilePad], RowFn row, int k0, int K,
                                       int tid) {
    constexpr int kUnits = kTileKC / 8;         /* 4 eight-element units a row */
    constexpr int kTotal = NROW * kUnits;
    for (int idx = tid; idx < kTotal; idx += kTileThreads) {
        const int r  = idx / kUnits;
        const int c8 = idx % kUnits;
        const int k  = k0 + c8 * 8;
        const uint16_t* __restrict__ p = row(r);
        uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u;
        if (p && k < K) {
            p += k;
            if (k + 8 <= K && ALIGNED16) {
                const r2d_u32x4 v = *(const __attribute__((address_space(1))) r2d_u32x4*)p;
                d0 = v.x; d1 = v.y; d2 = v.z; d3 = v.w;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t lo = (k + 2 * i < K) ? ldg_u16(p + 2 * i) : 0u;
                    const uint32_t hi = (k + 2 * i + 1 < K) ? ldg_u16(p + 2 * i + 1) : 0u;
                    const uint32_t d = lo | (hi << 16);
                    if (i == 0) d0 = d; else if (i == 1) d1 = d;
                    else if (i == 2) d2 = d; else d3 = d;
                }
            }
        }
        s[r][c8 * 4 + 0] = d0;
        s[r][c8 * 4 + 1] = d1;
        s[r][c8 * 4 + 2] = d2;
        s[r][c8 * 4 + 3] = d3;
    }
}

/* One K stage's products, into the lane's 4 x 8 quarter of the wave's 32 x 32: `qm`/`qn` are the
 * wave's corner in the tile and `lr`/`lc` the lane's in the wave. */
__device__ __forceinline__ void tile64_mac(const uint32_t (&sA)[kTileTM][kTilePad],
                                           const uint32_t (&sB)[kTileTN][kTilePad],
                                           int qm, int qn, int lr, int lc, float (&acc)[4][8]) {
#pragma unroll
    for (int s = 0; s < kTileKC / 8; ++s) {
        const int kc = s * 4;                   /* the stage's dword offset for this step */
        uint32_t aw[4][4];
        uint32_t bw[8][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const r2d_u32x4 v = *(const r2d_u32x4*)(&sA[qm + lr + 8 * i][kc]);
            aw[i][0] = v.x; aw[i][1] = v.y; aw[i][2] = v.z; aw[i][3] = v.w;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const r2d_u32x4 v = *(const r2d_u32x4*)(&sB[qn + lc + 4 * j][kc]);
            bw[j][0] = v.x; bw[j][1] = v.y; bw[j][2] = v.z; bw[j][3] = v.w;
        }
#pragma unroll
        for (int d = 0; d < 4; ++d) {
            float bv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) bv[j] = bf16w_lo(bw[j][d]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = bf16w_lo(aw[i][d]);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = acc[i][j] + a * bv[j];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) bv[j] = bf16w_hi(bw[j][d]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = bf16w_hi(aw[i][d]);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = acc[i][j] + a * bv[j];
            }
        }
    }
}

/* The dense operand: row i of the tile is row mblk + i, and columns past M/N are zeros. */
template <bool ALIGNED16, class Ep>
__global__ __launch_bounds__(kTileThreads) R2D_WAVES(2) void tile64_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    uint16_t* __restrict__ Y, int M, int N, int K, int a_ld, int b_ld, int y_ld, Ep ep) {
    __shared__ __align__(16) uint32_t sA[kTileTM][kTilePad];
    __shared__ __align__(16) uint32_t sB[kTileTN][kTilePad];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int lr   = lane & 7;                  /* 0..7  -- 4 rows each */
    const int lc   = lane >> 3;                 /* 0..3  -- 8 columns each */

    /* The tile's base, which the cooperatively loaded LDS planes are laid out from, and the wave's
     * own quarter of it, which this lane's accumulators cover. */
    const int mblk = (int)blockIdx.y * kTileTM;
    const int nblk = (int)blockIdx.x * kTileTN;
    const int qm   = (wave >> 1) * 32;          /* this wave's quarter, inside the tile */
    const int qn   = (wave & 1) * 32;
    const int m0   = mblk + qm;
    const int n0   = nblk + qn;

    float acc[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;

    auto row_a = [&](int r) -> const uint16_t* {
        const int m = mblk + r;
        return m < M ? A + (size_t)m * a_ld : nullptr;
    };
    auto row_b = [&](int r) -> const uint16_t* {
        const int n = nblk + r;
        return n < N ? B + (size_t)n * b_ld : nullptr;
    };

    for (int k0 = 0; k0 < K; k0 += kTileKC) {
        stage64<ALIGNED16, kTileTM>(sA, row_a, k0, K, tid);
        stage64<ALIGNED16, kTileTN>(sB, row_b, k0, K, tid);
        __syncthreads();
        tile64_mac(sA, sB, qm, qn, lr, lc, acc);
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + lr + 8 * i;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + lc + 4 * j;
            if (n < N) Y[(size_t)m * y_ld + n] = ep(m, n, acc[i][j]);
        }
    }
}

/* gemm_nt's store: the product alone. */
struct StorePlain {
    __device__ __forceinline__ uint16_t operator()(int, int, float acc) const {
        return f32_to_bf16(acc);
    }
};

}  /* namespace r2d */

#endif /* R2D_TILE64_H */
