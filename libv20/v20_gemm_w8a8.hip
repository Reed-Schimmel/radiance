/* v20_gemm_w8a8.hip -- hardware sdot4 (v_dot4_i32_i8) w8a8 GEMM for Vega 20 (MI60, gfx906, wave64).
 *
 *   y[M, N] = a[M, K] @ b[N, K]^T, symmetric int8 weights with f16 per-(row, 128) scales and
 *   per-row symmetric int8 activations in quant_act_i8's step order.
 *
 * Exact arithmetic (bit-identical to libref/ref_gemm.cpp for tiled path; fp32-reassoc for stream):
 *   For each group g = 0 .. K/128 - 1:
 *     int32_t sub = sum_{k=g*128 .. g*128+127} (int32_t)a_logical[m, k] * (int32_t)b[n, k]
 *     acc = acc + ((float)sub * a_scale[m]) * f16_to_f32(b_scale[n, g])
 *   y[m, n] = f32_to_bf16(acc)
 *
 * Operands (7-operand gemm_nt_q schema):
 *   0: a       [M, K]     RAD_I8   step-order activations (dwords 1 & 2 swapped per 16B chunk)
 *   1: a_scale [M, 1]/[M] RAD_F32  per-row activation scale
 *   2: b       [N, K]     RAD_I8   canonical row-major weights
 *   3: b_scale [N, K/128] RAD_F16  per-(row, 128) weight scales
 *   4: y       [M, N]     RAD_BF16 output (pitched rows supported)
 *   5: a_sum   (absent)
 *   6: b_ref   (absent)
 *
 * Kernel tiers (strictly wave64, 0 VGPR spills, size_t offsets for multi-GiB heads):
 *   - M <= 4:  wave64 NT streaming (1024B contiguous B/wave64, 2 rows/wave64); single-stage LDS
 *              cache of un-stepped A when A fits in <= 32 KiB (M = 2..4 or K >= 8192).
 *   - 5..16:   TM=16, TN=64, KC=64 tiled sdot4 with NT B loads, ds_read_b64, V20_WAVES(4).
 *   - M > 16:  TM=64, TN=64, KC=64 tiled sdot4 with ds_read_b64, V20_WAVES(2) (NT B when M <= 64).
 */

#include "v20_common.h"
#include "v20_args.h"
#include "v20_plugin.h"

namespace {

constexpr int kGroup = V20_ACT_GROUP; /* 128 weights per f16 scale */

/* Load 16 step-ordered int8 activations and restore logical column order (swap dwords 1 and 2). */
template <bool ALIGNED16>
__device__ __forceinline__ v20_u32x4 load_a_step16(const int8_t* __restrict__ p) {
    if constexpr (ALIGNED16) {
        const v20_u32x4 v = *(const __attribute__((address_space(1))) v20_u32x4*)p;
        return v20_u32x4{ v.x, v.z, v.y, v.w };
    } else {
        const uint32_t* q = (const uint32_t*)p;
        return v20_u32x4{ ldg_u32(q + 0), ldg_u32(q + 2), ldg_u32(q + 1), ldg_u32(q + 3) };
    }
}

/* Load 16 canonical row-major int8 weights (optional non-temporal load). */
template <bool ALIGNED16, bool NT_LOAD>
__device__ __forceinline__ v20_u32x4 load_b_i8x16(const int8_t* __restrict__ p) {
    if constexpr (ALIGNED16) {
        if constexpr (NT_LOAD)
            return __builtin_nontemporal_load((const v20_u32x4*)p);
        else
            return *(const __attribute__((address_space(1))) v20_u32x4*)p;
    } else {
        const uint32_t* q = (const uint32_t*)p;
        if constexpr (NT_LOAD) {
            return v20_u32x4{
                __builtin_nontemporal_load(q + 0), __builtin_nontemporal_load(q + 1),
                __builtin_nontemporal_load(q + 2), __builtin_nontemporal_load(q + 3)
            };
        } else {
            return v20_u32x4{ ldg_u32(q + 0), ldg_u32(q + 1), ldg_u32(q + 2), ldg_u32(q + 3) };
        }
    }
}

/* ================================================================== streaming decode (M <= 4)
 *
 * 8 lanes per 128B group (16B/lane) x 8 groups/wave64 = 1024B contiguous B per wave64 via NT loads,
 * NR = 2 consecutive weight rows per wave64. Zero barriers in the hot loop, zero VGPR spills.
 */
constexpr int kStreamThreads    = 256; /* 4 wave64s/block -> 8 weight rows/block */
constexpr int kStreamWaves      = kStreamThreads / kWave;
constexpr int kStreamNR         = 2;
constexpr int kStreamRowsBlk    = kStreamWaves * kStreamNR;

constexpr int kStreamLdsThreads = 512; /* 8 wave64s/block -> 16 weight rows/block, shared LDS A */
constexpr int kStreamLdsWaves   = kStreamLdsThreads / kWave;
constexpr int kStreamLdsNR      = 2;
constexpr int kStreamLdsRowsBlk = kStreamLdsWaves * kStreamLdsNR;

template <int MT, bool ALIGNED16>
__global__ __launch_bounds__(kStreamThreads) void w8a8_stream_nt_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int sb_ld, int y_ld) {
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;
    const int q    = lane >> 3; /* 0..7: group offset within 8-group stride */
    const int kl   = lane & 7;  /* 0..7: 16B word within 128B group */

    const int n0 = (int)blockIdx.x * kStreamRowsBlk + wave * kStreamNR;
    if (n0 >= N) return;
    const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

    float sa[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m)
        sa[m] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld) : 0.0f;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const int8_t*   b0_base  = B  + (size_t)n0 * b_ld + (size_t)kl * 16;
    const int8_t*   b1_base  = B  + (size_t)n1 * b_ld + (size_t)kl * 16;
    const uint16_t* bs0_base = BS + (size_t)n0 * sb_ld;
    const uint16_t* bs1_base = BS + (size_t)n1 * sb_ld;

    for (int g = q; g < G; g += 8) {
        const v20_u32x4 b0 = load_b_i8x16<ALIGNED16, true>(b0_base + (size_t)g * kGroup);
        const v20_u32x4 b1 = load_b_i8x16<ALIGNED16, true>(b1_base + (size_t)g * kGroup);
        const float sb0 = (kl == 0) ? f16_to_f32((uint16_t)ldg_u16(bs0_base + g)) : 0.0f;
        const float sb1 = (kl == 0) ? f16_to_f32((uint16_t)ldg_u16(bs1_base + g)) : 0.0f;
        const size_t k_off = (size_t)g * kGroup + (size_t)kl * 16;

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const v20_u32x4 av = load_a_step16<ALIGNED16>(A + (size_t)mr * a_ld + k_off);
            int32_t s0 = 0, s1 = 0;
            s0 = sdot4_i8x4(av.x, b0.x, s0);
            s0 = sdot4_i8x4(av.y, b0.y, s0);
            s0 = sdot4_i8x4(av.z, b0.z, s0);
            s0 = sdot4_i8x4(av.w, b0.w, s0);
            s1 = sdot4_i8x4(av.x, b1.x, s1);
            s1 = sdot4_i8x4(av.y, b1.y, s1);
            s1 = sdot4_i8x4(av.z, b1.z, s1);
            s1 = sdot4_i8x4(av.w, b1.w, s1);
            const int32_t tot0 = v20_xor_sum_i32<8>(s0);
            const int32_t tot1 = v20_xor_sum_i32<8>(s1);
            if (kl == 0) {
                acc0[m] = acc0[m] + ((float)tot0 * sa[m]) * sb0;
                acc1[m] = acc1[m] + ((float)tot1 * sa[m]) * sb1;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = (kl == 0) ? acc0[m] : 0.0f;
        v0 = v0 + v20_xor_lane<8>(v0);
        v0 = v0 + v20_xor_lane<16>(v0);
        v0 = v0 + v20_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(v0);

        float v1 = (kl == 0) ? acc1[m] : 0.0f;
        v1 = v1 + v20_xor_lane<8>(v1);
        v1 = v1 + v20_xor_lane<16>(v1);
        v1 = v1 + v20_xor_lane<32>(v1);
        if (lane == 0 && m < M && n0 + 1 < N) Y[(size_t)m * y_ld + n0 + 1] = f32_to_bf16(v1);
    }
}

/* Single-stage LDS-cached NT streaming kernel for M = 1..4 when MT * K <= 32 KiB:
 * Stages un-stepped A[MT, K] in LDS once at block entry across 8 wave64s (16 rows/block). */
template <int MT, bool ALIGNED16>
__global__ __launch_bounds__(kStreamLdsThreads) void w8a8_stream_nt_lds_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int sb_ld, int y_ld) {
    extern __shared__ __align__(16) v20_u32x4 sA4[];
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;
    const int q    = lane >> 3;
    const int kl   = lane & 7;
    const int K16  = G << 3; /* K / 16 (number of 16-byte steps per row) */

    const int total16 = MT * K16;
    for (int idx = tid; idx < total16; idx += kStreamLdsThreads) {
        const int r  = idx / K16;
        const int s  = idx - r * K16;
        const int rr = (r < M) ? r : (M - 1);
        sA4[idx] = load_a_step16<ALIGNED16>(A + (size_t)rr * a_ld + (size_t)s * 16);
    }
    __syncthreads();

    const int n0 = (int)blockIdx.x * kStreamLdsRowsBlk + wave * kStreamLdsNR;
    if (n0 >= N) return;
    const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

    float sa[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m)
        sa[m] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld) : 0.0f;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const int8_t*   b0_base  = B  + (size_t)n0 * b_ld + (size_t)kl * 16;
    const int8_t*   b1_base  = B  + (size_t)n1 * b_ld + (size_t)kl * 16;
    const uint16_t* bs0_base = BS + (size_t)n0 * sb_ld;
    const uint16_t* bs1_base = BS + (size_t)n1 * sb_ld;

    for (int g = q; g < G; g += 8) {
        const v20_u32x4 b0 = load_b_i8x16<ALIGNED16, true>(b0_base + (size_t)g * kGroup);
        const v20_u32x4 b1 = load_b_i8x16<ALIGNED16, true>(b1_base + (size_t)g * kGroup);
        const float sb0 = (kl == 0) ? f16_to_f32((uint16_t)ldg_u16(bs0_base + g)) : 0.0f;
        const float sb1 = (kl == 0) ? f16_to_f32((uint16_t)ldg_u16(bs1_base + g)) : 0.0f;
        const int s_off = (g << 3) + kl;

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const v20_u32x4 av = sA4[m * K16 + s_off];
            int32_t s0 = 0, s1 = 0;
            s0 = sdot4_i8x4(av.x, b0.x, s0);
            s0 = sdot4_i8x4(av.y, b0.y, s0);
            s0 = sdot4_i8x4(av.z, b0.z, s0);
            s0 = sdot4_i8x4(av.w, b0.w, s0);
            s1 = sdot4_i8x4(av.x, b1.x, s1);
            s1 = sdot4_i8x4(av.y, b1.y, s1);
            s1 = sdot4_i8x4(av.z, b1.z, s1);
            s1 = sdot4_i8x4(av.w, b1.w, s1);
            const int32_t tot0 = v20_xor_sum_i32<8>(s0);
            const int32_t tot1 = v20_xor_sum_i32<8>(s1);
            if (kl == 0) {
                acc0[m] = acc0[m] + ((float)tot0 * sa[m]) * sb0;
                acc1[m] = acc1[m] + ((float)tot1 * sa[m]) * sb1;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = (kl == 0) ? acc0[m] : 0.0f;
        v0 = v0 + v20_xor_lane<8>(v0);
        v0 = v0 + v20_xor_lane<16>(v0);
        v0 = v0 + v20_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(v0);

        float v1 = (kl == 0) ? acc1[m] : 0.0f;
        v1 = v1 + v20_xor_lane<8>(v1);
        v1 = v1 + v20_xor_lane<16>(v1);
        v1 = v1 + v20_xor_lane<32>(v1);
        if (lane == 0 && m < M && n0 + 1 < N) Y[(size_t)m * y_ld + n0 + 1] = f32_to_bf16(v1);
    }
}

/* ================================================================== tiled kernels (M >= 5)
 *
 * 256 threads = 4 wave64s arranged as 16x16 (tr = tid >> 4, tc = tid & 15).
 * Block tile: TM in {16, 64}, TN = 64, KC = 64 (two KC halves per group of 128).
 * Stride-18 dword LDS rows (72B, 8-byte aligned) enable bank-conflict-free ds_read_b64 (18 * (0..15)
 * mod 32 covers all 16 even banks; sA broadcasts across each 16-lane quarter).
 *   - TM = 16 (5 <= M <= 16): B_NT = true (1 M-tile -> B read once, keeps A hot in L2), V20_WAVES(4).
 *   - TM = 64 (M > 16):       B_NT = true when M <= 64, false when M > 64, V20_WAVES(2).
 * Exact ascending group order matching libref bit-for-bit, 0 VGPR spills.
 */
constexpr int kTileThreads = 256;
constexpr int kTN          = 64;
constexpr int kTilePad     = 18; /* 16 dwords (64B) + 2 dwords: 8B-aligned, 0-conflict ds_read_b64 */

template <int TM, bool ALIGNED16, bool B_NT>
__device__ __forceinline__ void w8a8_tiled_body(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int sb_ld, int y_ld) {
    static_assert(TM == 16 || TM == 64, "TM must be 16 or 64");
    constexpr int MI = TM / 16;

    __shared__ __align__(16) uint32_t sA[TM][kTilePad];
    __shared__ __align__(16) uint32_t sB[kTN][kTilePad];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4; /* 0..15 */
    const int tc     = tid & 15; /* 0..15 */
    const int m0     = (int)blockIdx.y * TM;
    const int n0     = (int)blockIdx.x * kTN;
    const int st_row = tid >> 2; /* 0..63 */
    const int st_stp = tid & 3;  /* 0..3 (four 16B steps across KC=64) */

    float sa[MI];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int m = m0 + tr + i * 16;
        sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld) : 0.0f;
    }

    float acc[MI][4];
    int32_t sub[MI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
            sub[i][j] = 0;
        }
    }

    for (int g = 0; g < G; ++g) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const size_t k_base = (size_t)g * kGroup + (size_t)half * 64;

            if (st_row < TM) {
                const int am = m0 + st_row;
                v20_u32x4 av{ 0u, 0u, 0u, 0u };
                if (am < M) {
                    av = load_a_step16<ALIGNED16>(
                        A + (size_t)am * a_ld + k_base + (size_t)st_stp * 16);
                }
                *(v20_u32x2*)(&sA[st_row][st_stp * 4 + 0]) = v20_u32x2{ av.x, av.y };
                *(v20_u32x2*)(&sA[st_row][st_stp * 4 + 2]) = v20_u32x2{ av.z, av.w };
            }

            const int bn = n0 + st_row;
            v20_u32x4 bv{ 0u, 0u, 0u, 0u };
            if (bn < N) {
                bv = load_b_i8x16<ALIGNED16, B_NT>(
                    B + (size_t)bn * b_ld + k_base + (size_t)st_stp * 16);
            }
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v20_u32x2{ bv.x, bv.y };
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v20_u32x2{ bv.z, bv.w };

            __syncthreads();

#pragma unroll 1
            for (int kc = 0; kc < 8; ++kc) {
                v20_u32x2 bf[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    bf[j] = *(const v20_u32x2*)(&sB[tc + j * 16][kc * 2]);
#pragma unroll
                for (int i = 0; i < MI; ++i) {
                    const v20_u32x2 af = *(const v20_u32x2*)(&sA[tr + i * 16][kc * 2]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        sub[i][j] = sdot4_i8x4(af.x, bf[j].x, sub[i][j]);
                        sub[i][j] = sdot4_i8x4(af.y, bf[j].y, sub[i][j]);
                    }
                }
            }
            __syncthreads();
        }

        float sb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            sb[j] = (n < N) ? f16_to_f32((uint16_t)ldg_u16(BS + (size_t)n * sb_ld + g)) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = acc[i][j] + ((float)sub[i][j] * sa[i]) * sb[j];
                sub[i][j] = 0;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int m = m0 + tr + i * 16;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[i][j]);
        }
    }
}

template <bool ALIGNED16>
__global__ __launch_bounds__(kTileThreads) V20_WAVES(4) void w8a8_tiled16_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int sb_ld, int y_ld) {
    w8a8_tiled_body<16, ALIGNED16, true>(A, AS, B, BS, Y, M, N, G, a_ld, sa_ld, b_ld, sb_ld, y_ld);
}

template <bool ALIGNED16, bool B_NT>
__global__ __launch_bounds__(kTileThreads) V20_WAVES(2) void w8a8_tiled64_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int sb_ld, int y_ld) {
    w8a8_tiled_body<64, ALIGNED16, B_NT>(A, AS, B, BS, Y, M, N, G, a_ld, sa_ld, b_ld, sb_ld, y_ld);
}

}  /* namespace */

/* 7-operand gemm_nt_q schema: [a, a_scale, b, b_scale, y, a_sum(opt), b_ref(opt)]. */
extern "C" int v20_rad_gemm_w8a8(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "w8a8") != 0) return V20_NO(RAD_E_DTYPE);

    const RadTensor* A    = v20_opt(a, 0);
    const RadTensor* AS   = v20_opt(a, 1);
    const RadTensor* B    = v20_opt(a, 2);
    const RadTensor* BS   = v20_opt(a, 3);
    const RadTensor* Y    = v20_opt(a, 4);
    const RadTensor* ASUM = v20_opt(a, 5);
    const RadTensor* BREF = v20_opt(a, 6);
    if (!A || !AS || !B || !BS || !Y) return V20_NO(RAD_E_INVAL);
    if (v20_has(ASUM) || v20_has(BREF)) return V20_NO(RAD_E_DTYPE);

    if (!v20_is_i8(A) || !v20_is_f32(AS) || !v20_is_i8(B) || !v20_is_f16(BS) || !v20_is_bf16(Y))
        return V20_NO(RAD_E_DTYPE);

    const long long N = v20_geti_or(a, "N", B->rank >= 2 ? v20_dim(B, (int)B->rank - 2) : 0);
    const long long K = v20_geti_or(a, "K", B->rank >= 2 ? v20_dim(B, (int)B->rank - 1) : 0);
    if (N < 1 || K < kGroup || (K % kGroup) != 0) return V20_NO(RAD_E_SHAPE);
    const long long gp = v20_geti_or(a, "group", 0);
    if (gp > 0 && gp != kGroup) return V20_NO(RAD_E_SHAPE);

    const long long ynel = v20_numel(Y);
    if (ynel < N || (ynel % N) != 0) return V20_NO(RAD_E_SHAPE);
    const long long M = ynel / N;
    const long long G = K / kGroup;
    if (M < 1 || M > 0x7fffffffLL || N > 0x7fffffffLL || K > 0x7fffffffLL)
        return V20_NO(RAD_E_SHAPE);
    if (v20_numel(A) < M * K || v20_numel(AS) < M || v20_numel(B) < N * K ||
        v20_numel(BS) < N * G)
        return V20_NO(RAD_E_SHAPE);

    long long arows = 0, sarows = 0, brows = 0, sbrows = 0, yrows = 0;
    const long long a_ld  = v20_rows_pitch(A, K, &arows);
    const long long sa_ld = v20_rows_pitch(AS, 1, &sarows);
    const long long b_ld  = v20_rows_pitch(B, K, &brows);
    const long long sb_ld = v20_rows_pitch(BS, G, &sbrows);
    const long long y_ld  = v20_rows_pitch(Y, N, &yrows);
    if (a_ld < K || (a_ld % 4) != 0 || sa_ld < 1 || b_ld < K || (b_ld % 4) != 0 ||
        sb_ld < G || y_ld < N)
        return V20_NO(RAD_E_STRIDE);
    if (arows < M || sarows < M || brows < N || sbrows < N || yrows < M)
        return V20_NO(RAD_E_SHAPE);
    if (!v20_aligned(v20_p(A), 4) || !v20_aligned(v20_p(B), 4)) return V20_NO(RAD_E_ALIGN);

    const bool aligned16 = v20_aligned(v20_p(A), 16) && ((a_ld % 16) == 0) &&
                           v20_aligned(v20_p(B), 16) && ((b_ld % 16) == 0);
    const hipStream_t st = (hipStream_t)stream;

    const int8_t*   Ap  = (const int8_t*)v20_p(A);
    const float*    ASp = (const float*)v20_p(AS);
    const int8_t*   Bp  = (const int8_t*)v20_p(B);
    const uint16_t* BSp = (const uint16_t*)v20_p(BS);
    uint16_t*       Yp  = (uint16_t*)v20_wp(Y);

    if (M <= 4) {
        const int mt = (M == 1) ? 1 : ((M <= 2) ? 2 : 4);
        const size_t a_bytes = (size_t)mt * (size_t)K;
        const bool use_lds = (G >= 8) && (a_bytes <= 32 * 1024) && (mt > 1 || K >= 8192);
        if (use_lds) {
            const dim3 grid((unsigned)((N + kStreamLdsRowsBlk - 1) / kStreamLdsRowsBlk));
            const dim3 block(kStreamLdsThreads);
#define V20_W8A8_SLDS(MTV)                                                                      \
            do {                                                                                \
                if (aligned16) {                                                                \
                    w8a8_stream_nt_lds_kernel<MTV, true><<<grid, block, a_bytes, st>>>(         \
                        Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                           \
                        (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld);               \
                } else {                                                                        \
                    w8a8_stream_nt_lds_kernel<MTV, false><<<grid, block, a_bytes, st>>>(        \
                        Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                           \
                        (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld);               \
                }                                                                               \
            } while (0)
            if (mt == 1)      V20_W8A8_SLDS(1);
            else if (mt == 2) V20_W8A8_SLDS(2);
            else              V20_W8A8_SLDS(4);
#undef V20_W8A8_SLDS
        } else {
            const dim3 grid((unsigned)((N + kStreamRowsBlk - 1) / kStreamRowsBlk));
            const dim3 block(kStreamThreads);
#define V20_W8A8_STRM(MTV)                                                                      \
            do {                                                                                \
                if (aligned16) {                                                                \
                    w8a8_stream_nt_kernel<MTV, true><<<grid, block, 0, st>>>(                   \
                        Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                           \
                        (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld);               \
                } else {                                                                        \
                    w8a8_stream_nt_kernel<MTV, false><<<grid, block, 0, st>>>(                  \
                        Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                           \
                        (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld);               \
                }                                                                               \
            } while (0)
            if (mt == 1)      V20_W8A8_STRM(1);
            else if (mt == 2) V20_W8A8_STRM(2);
            else              V20_W8A8_STRM(4);
#undef V20_W8A8_STRM
        }
    } else if (M <= 16) {
        const dim3 grid((unsigned)((N + kTN - 1) / kTN), 1u);
        const dim3 block(kTileThreads);
        if (aligned16) {
            w8a8_tiled16_kernel<true><<<grid, block, 0, st>>>(
                Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld);
        } else {
            w8a8_tiled16_kernel<false><<<grid, block, 0, st>>>(
                Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld);
        }
    } else {
        const dim3 grid((unsigned)((N + kTN - 1) / kTN), (unsigned)((M + 63) / 64));
        const dim3 block(kTileThreads);
        const bool b_nt = (M <= 64);
        if (aligned16 && b_nt) {
            w8a8_tiled64_kernel<true, true><<<grid, block, 0, st>>>(
                Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld);
        } else if (aligned16) {
            w8a8_tiled64_kernel<true, false><<<grid, block, 0, st>>>(
                Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld);
        } else if (b_nt) {
            w8a8_tiled64_kernel<false, true><<<grid, block, 0, st>>>(
                Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld);
        } else {
            w8a8_tiled64_kernel<false, false><<<grid, block, 0, st>>>(
                Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,
                (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld);
        }
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}
