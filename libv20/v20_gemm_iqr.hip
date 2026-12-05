/* v20_gemm_iqr.hip -- IQR-V4 (MAD Trellis), signed kSigned i2/i3/i4, and plain row-major
 * i8a8/i8a8h GEMMs for Vega 20 (MI60, gfx906, strictly wave64, 0 VGPR spills, -ffp-contract=off).
 *
 * Exports:
 *   - v20_rad_gemm_iqr       : MAD Trellis (kTrellisMad, L in {15,16}, B in {2..7}, any lrun >= 4,
 *                              scale in {kRowF32, kBf16, kE4m3Tensor}) AND signed rotated integer
 *                              quants (kSigned, B in {2, 3, 4}, scale = kBf16) with i8 [M, K] +
 *                              f32 [M, K/128] activations and bf16 [M, N] output.
 *   - v20_rad_gemm_iqr_gated : M <= 16 fused gate_up GEMM + SiLU + FWHT-128 + i8g quant for all
 *                              built IQR forms (both MAD Trellis and kSigned B in {2, 3, 4}).
 *   - v20_rad_gemm_i8a8      : plain row-major i8 [N, K] + bf16 [N, K/128] weights (e.g. MTP
 *                              blk.64.*) with plain row-major i8 [M, K] + f32 [M, K/128]
 *                              activations -> bf16 [M, N].
 *
 * Hardware instructions used on gfx906:
 *   - v_dot4_i32_i8 (__builtin_amdgcn_sdot4 via sdot4_i8x4)
 *   - v_mul_u32_u24 (__umul24)
 *   - v_alignbit_b32 (__builtin_amdgcn_alignbit), v_perm_b32 (__builtin_amdgcn_perm)
 *   - __builtin_nontemporal_load for weight streaming at decode (M <= 4)
 */

#include <map>
#include <mutex>
#include "v20_common.h"
#include "v20_args.h"
#include "v20_iqr.h"
#include "v20_fwht.h"

namespace {

using namespace v20_iqr;

constexpr uint32_t kBlock = V20_ACT_GROUP; /* 128 columns per scale group */

template <bool ALIGNED16, bool NT_LOAD>
__device__ __forceinline__ v20_u32x4 load_i8x16(const int8_t* __restrict__ p) {
    if constexpr (ALIGNED16) {
        if constexpr (NT_LOAD) return __builtin_nontemporal_load((const v20_u32x4*)p);
        else return *(const __attribute__((address_space(1))) v20_u32x4*)p;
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

/* ================================================================== bitfield & MAD helpers */

template <uint32_t KIND_, uint32_t B_, uint32_t LV_, uint32_t L_, uint32_t LRB_, uint32_t SC_>
struct IqrFormT {
    static constexpr uint32_t KIND = KIND_, B = B_, LV = LV_, L = L_, LRB = LRB_, SC = SC_;
    static constexpr uint32_t kWord =
        v20_iqr::word(Form{ KIND, B, LV, L, LRB, SC, 0, 0 });
    static constexpr Form kForm{ KIND, B, LV, L, LRB, SC, 0, 0 };
};

__device__ __forceinline__ uint32_t pack2(uint32_t lo, uint32_t hi) {
    return __builtin_amdgcn_perm(hi, lo, 0x0c0c0400u);
}

__device__ __forceinline__ uint32_t pack4(uint32_t p01, uint32_t p23) {
    return __builtin_amdgcn_perm(p23, p01, 0x05040100u);
}

/* Extract n <= 32 bits from bit offset o of little-endian dword array d[ND] (o, n compile-time). */
template <uint32_t ND>
__device__ __forceinline__ uint32_t field_bits(const uint32_t (&d)[ND], uint32_t o, uint32_t n) {
    const uint32_t q = o >> 5;
    const uint32_t s = o & 31u;
    const uint32_t m = (n == 32u) ? 0xFFFFFFFFu : ((1u << n) - 1u);
    if (s + n <= 32u) return (d[q] >> s) & m;
    const uint32_t hi = (q + 1u < ND) ? d[q + 1u] : 0u;
    return __builtin_amdgcn_alignbit(hi, d[q], s) & m;
}

/* Vectorised load of ND = 2*B dwords with strict natural alignment:
 *   - Even B (ND % 4 == 0, lane_bytes = 8*B is 16B-aligned): v20_u32x4 loads.
 *   - Odd  B (ND % 4 == 2, lane_bytes = 8*B is  8B-aligned): v20_u32x2 loads. */
template <uint32_t ND, bool NT_LOAD>
__device__ __forceinline__ void load_dw_aligned(uint32_t (&d)[ND], const uint8_t* p, bool live) {
    static_assert((ND % 2u) == 0u, "trellis lane segment is an even number of dwords");
    if (!live) {
#pragma unroll
        for (uint32_t i = 0; i < ND; ++i) d[i] = 0u;
        return;
    }
    if constexpr ((ND % 4u) == 0u) {
#pragma unroll
        for (uint32_t i = 0; i < ND; i += 4u) {
            const v20_u32x4 v = NT_LOAD
                ? __builtin_nontemporal_load((const v20_u32x4*)(p + 4u * i))
                : *(const __attribute__((address_space(1))) v20_u32x4*)(p + 4u * i);
            d[i + 0u] = v.x;
            d[i + 1u] = v.y;
            d[i + 2u] = v.z;
            d[i + 3u] = v.w;
        }
    } else {
#pragma unroll
        for (uint32_t i = 0; i < ND; i += 2u) {
            const v20_u32x2 v = NT_LOAD
                ? __builtin_nontemporal_load((const v20_u32x2*)(p + 4u * i))
                : *(const __attribute__((address_space(1))) v20_u32x2*)(p + 4u * i);
            d[i + 0u] = v.x;
            d[i + 1u] = v.y;
        }
    }
}

template <uint32_t B, uint32_t L>
struct MadDec {
    static constexpr uint32_t ND        = 2u * B;
    static constexpr uint32_t CB        = 16u * B;
    static constexpr uint32_t NC_D      = B / 2u;         /* full 16B code chunks per unit */
    static constexpr size_t   UNIT_B    = 256u * (B + 1u);

    struct Raw {
        uint32_t d[ND];
        uint32_t p[2]; /* p[0] = tail(0) | (tail(1) << 16), p[1] = tail(2) | (tail(3) << 16) */
    };

    /* Zero-LDS, zero-barrier coalesced 32-lane SOA load directly into registers. */
    template <bool NT_LOAD, bool NEED_P = true>
    __device__ __forceinline__ static Raw fetch_soa(
        const uint8_t* W, uint32_t nkb, uint32_t rt, uint32_t kb, uint32_t sub) {
        Raw r;
        const uint8_t* unit = W + ((size_t)rt * nkb + kb) * UNIT_B;
        const v20_u32x4* u4 = (const v20_u32x4*)unit;
#pragma unroll
        for (uint32_t c = 0; c < NC_D; ++c) {
            const v20_u32x4 v = NT_LOAD
                ? __builtin_nontemporal_load(u4 + c * 32u + sub)
                : *(const __attribute__((address_space(1))) v20_u32x4*)(u4 + c * 32u + sub);
            r.d[c * 4u + 0u] = v.x;
            r.d[c * 4u + 1u] = v.y;
            r.d[c * 4u + 2u] = v.z;
            r.d[c * 4u + 3u] = v.w;
        }
        if constexpr ((B & 1u) != 0u) {
            const v20_u32x4 v = NT_LOAD
                ? __builtin_nontemporal_load(u4 + NC_D * 32u + sub)
                : *(const __attribute__((address_space(1))) v20_u32x4*)(u4 + NC_D * 32u + sub);
            r.d[NC_D * 4u + 0u] = v.x;
            r.d[NC_D * 4u + 1u] = v.y;
            r.p[0] = NEED_P ? v.z : 0u;
            r.p[1] = NEED_P ? v.w : 0u;
        } else {
            if constexpr (NEED_P) {
                const v20_u32x2* u2 = (const v20_u32x2*)(unit + (size_t)NC_D * 512u);
                const v20_u32x2 pv = NT_LOAD
                    ? __builtin_nontemporal_load(u2 + sub)
                    : *(const __attribute__((address_space(1))) v20_u32x2*)(u2 + sub);
                r.p[0] = pv.x;
                r.p[1] = pv.y;
            } else {
                r.p[0] = 0u;
                r.p[1] = 0u;
            }
        }
        return r;
    }

    __device__ __forceinline__ static uint32_t state(const Raw& r, uint32_t q, uint32_t e) {
        const uint32_t pos = e * CB + q * B;
        const uint32_t own = CB - q * B;
        if (L <= own) return field_bits<ND>(r.d, pos, L);
        const uint32_t tail = (r.p[e >> 1] >> ((e & 1u) * 16u)) & ((1u << (L - own)) - 1u);
        return field_bits<ND>(r.d, pos, own) | (tail << own);
    }

    /* Decode row (15 - q)'s four columns into a packed signed int8x4 dword. */
    __device__ __forceinline__ static uint32_t row_i8x4(const Raw& r, uint32_t mA, uint32_t mB,
                                                        uint32_t q) {
        uint32_t t[4];
#pragma unroll
        for (uint32_t e = 0; e < 4u; ++e) {
            const uint32_t st = state(r, q, e);
            const uint32_t h  = (__umul24(st, mA) + mB) & 0x3F3F3F3Fu;
            t[e] = (uint32_t)sdot4_i8x4(h, 0x01010101u, -126);
        }
        return pack4(pack2(t[0], t[1]), pack2(t[2], t[3]));
    }
};

/* Scale lookup helpers matching libr4d/r4d_iqr_dec.h bit-for-bit. */
template <class F>
__device__ __forceinline__ float iqr_fold_f32(const uint8_t* S, uint32_t N, uint32_t nkb,
                                              uint32_t r, uint32_t kb) {
    if constexpr (F::SC == kRowF32) {
        (void)r;
        const float* cf = (const float*)(S + cf_off(F::kForm, N, (int64_t)nkb * kBlock));
        return ldg_f32(cf + kb);
    } else if constexpr (F::SC == kBf16) {
        const size_t idx = ((size_t)(r / 16u) * nkb + kb) * 16u + (r & 15u);
        return bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)S + idx));
    } else {
        const size_t idx = ((size_t)(r / 16u) * nkb + kb) * 16u + (r & 15u);
        const float* s2  = (const float*)(S + s2_off(F::kForm, N, (int64_t)nkb * kBlock));
        const float lv2  = ldg_f32(s2 + (F::SC == kE4m3Row ? r : 0u));
        return bf16_to_f32(f32_to_bf16(lv2 * e4m3_to_f32(S[idx])));
    }
}

template <class F>
__device__ __forceinline__ float iqr_row_scale(const uint8_t* S, uint32_t r) {
    if constexpr (F::SC == kRowF32) return ldg_f32((const float*)S + r);
    else { (void)S; (void)r; return 1.0f; }
}

/* ================================================================== IQR decode kernel (M <= 4)
 *
 * Wave64 dual-half NT streaming MAD trellis GEMV:
 *   - One block owns one 16-row tile (rt = blockIdx.x) with KW wave64s (2*KW halves across K).
 *   - Within each wave64: half = lane >> 5 (0 or 1), sub = lane & 31 (0..31 = 32 lane segments).
 *   - Two consecutive 128-K blocks are processed simultaneously per wave64 via NT vector loads.
 *   - MT == 1 uses the MAD hash-dot trick: broadcast each byte of xv with v_perm_b32 and run
 *     4 sdot4_i8x4(h, xs[e], d) directly against the masked hash (zero weight packing!).
 *   - MT in {2, 4} unpacks each row's 4 weights once into signed int8x4 and dots with all MT
 *     activations via sdot4_i8x4 (halves VALU work and keeps VGPRs well below 128 -> 0 spills).
 */
template <class F, uint32_t MT, uint32_t KW>
__global__ __launch_bounds__(KW * kWave) void iqr_decode_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t N, uint32_t nkb,
    uint32_t run_tiles, uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld) {
    (void)run_tiles;
    using D = MadDec<F::B, F::L>;
    __shared__ float s_red[KW][16u * MT];

    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = tid >> 6;
    const uint32_t half = lane >> 5;           /* 0 or 1: two kb blocks in parallel per wave64 */
    const uint32_t sub  = lane & 31u;          /* 0..31 : lane segment (4 columns of block kb) */
    const uint32_t rt   = (uint32_t)blockIdx.x;
    const uint32_t row0 = rt * 16u;

    const uint32_t* ab = (const uint32_t*)(W + aux_off(F::kForm, N, (int64_t)nkb * kBlock));
    const uint32_t mA  = ldg_u32(ab + 0u);
    const uint32_t mB  = ldg_u32(ab + 1u);

    float lv2_tensor = 1.0f;
    if constexpr (F::SC == kE4m3Tensor) {
        lv2_tensor = ldg_f32((const float*)(S + s2_off(F::kForm, N, (int64_t)nkb * kBlock)));
    }

    float acc[16][MT];
#pragma unroll
    for (uint32_t q = 0; q < 16u; ++q)
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) acc[q][m] = 0.0f;

    const uint32_t kb_init = wave * 2u + half;
    const uint32_t kb_step = KW * 2u;

    for (uint32_t kb = kb_init; kb < nkb; kb += kb_step) {
        const typename D::Raw cur = D::template fetch_soa<true, true>(W, nkb, rt, kb, sub);

        uint32_t xv[MT];
        float as[MT];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            const uint32_t mr = (m < M) ? m : (M - 1u);
            xv[m] = ldg_u32((const uint32_t*)(A + (size_t)mr * a_ld + (size_t)kb * kBlock + 4u * sub));
            as[m] = ldg_f32(AS + (size_t)mr * sa_ld + kb);
        }

        /* Vectorised tile-scale load (uniform across all 32 lanes of the half-wave). */
        float fs_shared = 1.0f;
        uint32_t sc_bf[8];
        uint32_t sc_e4[4];
        if constexpr (F::SC == kRowF32) {
            fs_shared = iqr_fold_f32<F>(S, N, nkb, row0, kb);
        } else if constexpr (F::SC == kBf16) {
            const v20_u32x4* sp = (const v20_u32x4*)(S + ((size_t)rt * nkb + kb) * 32u);
            const v20_u32x4 v0  = *(const __attribute__((address_space(1))) v20_u32x4*)(sp + 0u);
            const v20_u32x4 v1  = *(const __attribute__((address_space(1))) v20_u32x4*)(sp + 1u);
            sc_bf[0] = v0.x; sc_bf[1] = v0.y; sc_bf[2] = v0.z; sc_bf[3] = v0.w;
            sc_bf[4] = v1.x; sc_bf[5] = v1.y; sc_bf[6] = v1.z; sc_bf[7] = v1.w;
        } else {
            const v20_u32x4 v0 = *(const __attribute__((address_space(1))) v20_u32x4*)(
                S + ((size_t)rt * nkb + kb) * 16u);
            sc_e4[0] = v0.x; sc_e4[1] = v0.y; sc_e4[2] = v0.z; sc_e4[3] = v0.w;
        }

        auto tile_wscale = [&](uint32_t rq) -> float {
            if constexpr (F::SC == kRowF32) {
                return fs_shared;
            } else if constexpr (F::SC == kBf16) {
                const uint32_t dw = sc_bf[rq >> 1];
                return (rq & 1u) ? bf16w_hi(dw) : bf16w_lo(dw);
            } else {
                const uint8_t b = (uint8_t)((sc_e4[rq >> 2] >> (8u * (rq & 3u))) & 0xFFu);
                return bf16_to_f32(f32_to_bf16(lv2_tensor * e4m3_to_f32(b)));
            }
        };

        if constexpr (MT == 1u) {
            uint32_t xs[4];
#pragma unroll
            for (uint32_t e = 0; e < 4u; ++e)
                xs[e] = __builtin_amdgcn_perm(0u, xv[0], e * 0x01010101u);
            const int32_t xsum = sdot4_i8x4(xv[0], 0x7E7E7E7Eu, 0);
            const float sa_shared = fs_shared * as[0];

#pragma unroll
            for (uint32_t q = 0; q < 16u; ++q) {
                const uint32_t rq = 15u - q;
                int32_t d = -xsum;
#pragma unroll
                for (uint32_t e = 0; e < 4u; ++e) {
                    const uint32_t st = D::state(cur, q, e);
                    const uint32_t h  = (__umul24(st, mA) + mB) & 0x3F3F3F3Fu;
                    d = sdot4_i8x4(h, xs[e], d);
                }
                const float sf = (F::SC == kRowF32) ? sa_shared : (tile_wscale(rq) * as[0]);
                acc[rq][0] = __builtin_fmaf((float)d, sf, acc[rq][0]);
            }
        } else {
#pragma unroll
            for (uint32_t q = 0; q < 16u; ++q) {
                const uint32_t rq  = 15u - q;
                const uint32_t wq  = D::row_i8x4(cur, mA, mB, q);
                const float wscale = tile_wscale(rq);
#pragma unroll
                for (uint32_t m = 0; m < MT; ++m) {
                    const int32_t d = sdot4_i8x4(wq, xv[m], 0);
                    acc[rq][m] = __builtin_fmaf((float)d, wscale * as[m], acc[rq][m]);
                }
            }
        }
    }

    /* Sum all 64 lanes via zero-LDS DPP reduction (both 32-lane halves = both kb streams). */
#pragma unroll
    for (uint32_t q = 0; q < 16u; ++q) {
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            const float s = wave_sum_dpp(acc[q][m]);
            if (lane == 0u) s_red[wave][q * MT + m] = s;
        }
    }
    __syncthreads();

    if (tid < 16u * MT) {
        const uint32_t q = tid / MT;
        const uint32_t m = tid % MT;
        if (m < M) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) v = v + s_red[w][tid];
            v = v * iqr_row_scale<F>(S, row0 + q);
            Y[(size_t)m * y_ld + row0 + q] = f32_to_bf16(v);
        }
    }
}

/* ================================================================== IQR tiled kernel (M > 4)
 *
 * 256 threads = 4 wave64s arranged as 16x16 (tr = tid >> 4, tc = tid & 15).
 * Block tile: TM in {16, 64} tokens, TN = 64 weight rows (4 tiles of 16), K step = 128.
 *   - Decode phase: wave w (0..3) decodes tile rt0 + w (16 x 128) into sB[64][33].
 *     Half 0 (lanes 0..31) decodes q = 0..7 (no continuation needed!); Half 1 (lanes 32..63)
 *     decodes q = 8..15. Each q loop is 8 compile-time iterations -> 0 dynamic indexing -> 0 spills.
 *   - Compute phase: strided 16x16 threads compute (TM/16) x 4 outputs via sdot4_i8x4.
 *   - Peak VGPRs: ~56 (TM=64) / ~36 (TM=16) -> V20_WAVES(2), 0 spills.
 */
constexpr uint32_t kIqrTileThreads = 256;
constexpr uint32_t kIqrTN          = 64;
constexpr uint32_t kIqrPad         = 33; /* 32 dwords (128 bytes) + 1 dword bank pad */

template <class F, uint32_t TM>
__global__ __launch_bounds__(kIqrTileThreads) V20_WAVES(2) void iqr_tiled_kernel(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t N, uint32_t nkb,
    uint32_t run_tiles, uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld) {
    static_assert(TM == 16u || TM == 64u, "TM must be 16 or 64");
    constexpr uint32_t MI = TM / 16u;
    using D = MadDec<F::B, F::L>;

    __shared__ uint32_t sA[TM][kIqrPad];
    __shared__ uint32_t sB[kIqrTN][kIqrPad];

    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t tr   = tid >> 4;             /* 0..15 */
    const uint32_t tc   = tid & 15u;            /* 0..15 */
    const uint32_t wave = tid >> 6;             /* 0..3: which 16-row tile of sB */
    const uint32_t lane = tid & (kWave - 1u);   /* 0..63 */
    const uint32_t half = (tid >> 5) & 1u;      /* 0 -> q=0..7, 1 -> q=8..15 */
    const uint32_t sub  = tid & 31u;            /* 0..31: columns 4*sub..4*sub+3 */

    const uint32_t m0  = (uint32_t)blockIdx.y * TM;
    const uint32_t n0  = (uint32_t)blockIdx.x * kIqrTN;
    const uint32_t rt0 = n0 / 16u;

    const uint32_t* ab = (const uint32_t*)(W + aux_off(F::kForm, N, (int64_t)nkb * kBlock));
    const uint32_t mA  = ldg_u32(ab + 0u);
    const uint32_t mB  = ldg_u32(ab + 1u);

    float acc[MI][4];
    int32_t sub_i[MI][4];
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            acc[i][j]   = 0.0f;
            sub_i[i][j] = 0;
        }
    }

    const uint32_t a_row_base = tid >> 5;       /* 0..7 (8 rows staged per pass) */
    const uint32_t a_col_dw   = tid & 31u;      /* 0..31 (all 32 dwords of a 128B block) */
    const uint32_t rt         = rt0 + wave;
    const bool tile_live      = (rt * 16u < N);

    for (uint32_t kb = 0; kb < nkb; ++kb) {
        /* 1. Stage TM x 128 activation block into sA (coalesced 32-lane dword loads). */
#pragma unroll
        for (uint32_t r = a_row_base; r < TM; r += 8u) {
            const uint32_t am = m0 + r;
            sA[r][a_col_dw] = (am < M)
                ? ldg_u32((const uint32_t*)(A + (size_t)am * a_ld + (size_t)kb * kBlock + 4u * a_col_dw))
                : 0u;
        }

        /* 2. Decode 4 consecutive tiles of 16 x 128 MAD trellis weights into sB via zero-LDS
         *    coalesced 32-lane SOA loads (both halves of each wave hit L1 on the shared unit). */
        (void)run_tiles;
        (void)lane;
        if (tile_live) {
            if (half == 0u) {
                const typename D::Raw cur = D::template fetch_soa<false, false>(W, nkb, rt, kb, sub);
#pragma unroll
                for (uint32_t q = 0; q < 8u; ++q)
                    sB[wave * 16u + (15u - q)][sub] = D::row_i8x4(cur, mA, mB, q);
            } else {
                const typename D::Raw cur = D::template fetch_soa<false, true>(W, nkb, rt, kb, sub);
#pragma unroll
                for (uint32_t q = 8u; q < 16u; ++q)
                    sB[wave * 16u + (15u - q)][sub] = D::row_i8x4(cur, mA, mB, q);
            }
        } else {
#pragma unroll
            for (uint32_t q = 0; q < 8u; ++q)
                sB[wave * 16u + half * 8u + q][sub] = 0u;
        }
        __syncthreads();

        /* 3. Exact int32 sdot4 accumulation over 32 dwords (= 128 columns). */
#pragma unroll 1
        for (uint32_t kc = 0; kc < 32u; ++kc) {
            uint32_t af[MI], bf[4];
#pragma unroll
            for (uint32_t i = 0; i < MI; ++i) af[i] = sA[tr + i * 16u][kc];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) bf[j] = sB[tc + j * 16u][kc];
#pragma unroll
            for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j)
                    sub_i[i][j] = sdot4_i8x4(af[i], bf[j], sub_i[i][j]);
            }
        }

        /* 4. Close block kb: fold exact int32 sums into f32 with (token, kb) and (row, kb) scales. */
        float sa[MI], sb[4];
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const uint32_t m = m0 + tr + i * 16u;
            sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld + kb) : 0.0f;
        }
        if constexpr (F::SC == kRowF32) {
            const float f = iqr_fold_f32<F>(S, N, nkb, 0u, kb);
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) sb[j] = f;
        } else {
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t n = n0 + tc + j * 16u;
                sb[j] = (n < N) ? iqr_fold_f32<F>(S, N, nkb, n, kb) : 0.0f;
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                acc[i][j]   = acc[i][j] + (float)sub_i[i][j] * (sb[j] * sa[i]);
                sub_i[i][j] = 0;
            }
        }
        __syncthreads();
    }

    float rs[4];
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        const uint32_t n = n0 + tc + j * 16u;
        rs[j] = (n < N) ? iqr_row_scale<F>(S, n) : 0.0f;
    }

#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
        const uint32_t m = m0 + tr + i * 16u;
        if (m >= M) continue;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t n = n0 + tc + j * 16u;
            if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[i][j] * rs[j]);
        }
    }
}

/* ================================================================== kSigned i2 / i3 / i4 kernels
 *
 * Non-trellis rotated integer quants (codes=i2|i3|i4, group=128, scale=bf16, transform=fwht128):
 *   - Zero +1 bpw trellis tail overhead, low-VALU bias-encoded SWAR unpack (0.875..1.156 VALU/wt)
 *     into hardware v_dot4_i32_i8 (sdot4_i8x4).
 *   - Exact scale arithmetic matching libref and v20_gemm_i8a8 (-ffp-contract=off):
 *       acc = acc + ((float)dot_i32 * a_scale[m, g]) * bf16_to_f32(b_scale[n, g])
 *   - B=4 (i4): row-major [N, K/2] packed + row-major [N, nkb] bf16 scales
 *               (M<=4 1024B/wave64 NT streaming + optional single-stage LDS A for M=2..4;
 *                5<=M<=16 KW=4 K-strided zero-loop-barrier + prefetched TM=16 TN=16/32;
 *                M>16 TM=64 TN=64 tiled).
 *   - B=2 (i2): row-major [N, K/4] packed + row-major [N, nkb] bf16 scales
 *               (M<=4 1024B/wave64 NT streaming + optional single-stage LDS A for M=2..4;
 *                5<=M<=16 TM=16 TN=64 NT tiled; M>16 TM=64 TN=64 tiled).
 *   - B=3 (i3): 16x128 tile-SOA [N/16][nkb][3][64] u32 + tile-major [N/16][nkb][16] bf16 scales
 *               (M<=4 3x256B contiguous NT loads + optional LDS A for M=2..4;
 *                5<=M<=16 KW=4 K-strided zero-loop-barrier + prefetched TM=16 TN=16/32;
 *                M>16 TM=64 KC=128).
 */

/* Unpack 8 packed 4-bit weights into two signed int8x4 dwords:
 *   - IS_TABLE == false (kSigned i4): bias-subtract + sign flip (0.875 VALU/wt, 0 perm).
 *   - IS_TABLE == true  (kTable  t4): 16-entry int8 LUT via v_perm_b32 (1.375 VALU/wt, 4 words);
 *     relies on gfx906 v_perm_b32 returning 0xFF for selector bytes >= 13 so a single AND merges
 *     [0..7] and [8..15] LUT lookups with zero branches and zero extra masks. */
template <bool IS_TABLE = false>
__device__ __forceinline__ void unpack_i4x8_packed(uint32_t w, uint32_t& b_lo, uint32_t& b_hi,
                                                   uint32_t t0 = 0u, uint32_t t1 = 0u,
                                                   uint32_t t2 = 0u, uint32_t t3 = 0u) {
    if constexpr (IS_TABLE) {
        const uint32_t s0_lo =  w        & 0x47474747u;
        const uint32_t s0_hi =  s0_lo    ^ 0x40404040u;
        b_lo = __builtin_amdgcn_perm(t1, t0, s0_lo) & __builtin_amdgcn_perm(t3, t2, s0_hi);
        const uint32_t s1_lo = (w >> 3u) & 0x17171717u;
        const uint32_t s1_hi =  s1_lo    ^ 0x10101010u;
        b_hi = __builtin_amdgcn_perm(t1, t0, s1_lo) & __builtin_amdgcn_perm(t3, t2, s1_hi);
    } else {
        (void)t0; (void)t1; (void)t2; (void)t3;
        const uint32_t u0 =  w        & 0x0F0F0F0Fu;
        const uint32_t u1 = (w >> 4u) & 0x0F0F0F0Fu;
        b_lo = (u0 + 0x78787878u) ^ 0x80808080u;
        b_hi = (u1 + 0x78787878u) ^ 0x80808080u;
    }
}

/* Unpack 16 i2_pack16-encoded signed 2-bit weights (0.9375 VALU/wt, 0 perm, 0 cross-byte carry):
 *   d0..d3 = [c0..c3], [c4..c7], [c8..c11], [c12..c15] as exact signed int8x4. */
__device__ __forceinline__ void unpack_i2x16_packed(uint32_t w, uint32_t& d0, uint32_t& d1,
                                                    uint32_t& d2, uint32_t& d3) {
    constexpr uint32_t kM2 = 0x03030303u;
    constexpr uint32_t kB2 = 0x7E7E7E7Eu;
    constexpr uint32_t kS8 = 0x80808080u;
    d0 = (( w        & kM2) + kB2) ^ kS8;
    d1 = (((w >> 2u) & kM2) + kB2) ^ kS8;
    d2 = (((w >> 4u) & kM2) + kB2) ^ kS8;
    d3 = (((w >> 6u) & kM2) + kB2) ^ kS8;
}

/* Unpack 32 planar 3-bit weights from 3 dwords into 8 consecutive signed int8x4 dwords:
 *   - IS_TABLE == false (kSigned i3): bias-subtract + sign flip (1.156 VALU/wt, 0 perm).
 *   - IS_TABLE == true  (kTable  t3): single-op v_perm_b32 LUT lookup (0.906 VALU/wt, 8 entries). */
template <bool IS_TABLE = false>
__device__ __forceinline__ void unpack_i3x32_packed(uint32_t w0, uint32_t w1, uint32_t w2,
                                                    uint32_t (&d)[8],
                                                    uint32_t tbl_lo = 0u, uint32_t tbl_hi = 0u) {
    constexpr uint32_t kM3 = 0x07070707u;
    const uint32_t u0 =  w0        & kM3;
    const uint32_t u1 = (w0 >> 3u) & kM3;
    const uint32_t u2 = ((w0 >> 6u) & 0x03030303u) | ((w1 << 2u) & 0x04040404u);
    const uint32_t u3 = (w1 >> 1u) & kM3;
    const uint32_t u4 = (w1 >> 4u) & kM3;
    const uint32_t u5 = ((w1 >> 7u) & 0x01010101u) | ((w2 << 1u) & 0x06060606u);
    const uint32_t u6 = (w2 >> 2u) & kM3;
    const uint32_t u7 = (w2 >> 5u) & kM3;
    if constexpr (IS_TABLE) {
        d[0] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u0);
        d[1] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u1);
        d[2] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u2);
        d[3] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u3);
        d[4] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u4);
        d[5] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u5);
        d[6] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u6);
        d[7] = __builtin_amdgcn_perm(tbl_hi, tbl_lo, u7);
    } else {
        constexpr uint32_t kB3 = 0x7C7C7C7Cu;
        constexpr uint32_t kS8 = 0x80808080u;
        d[0] = (u0 + kB3) ^ kS8;
        d[1] = (u1 + kB3) ^ kS8;
        d[2] = (u2 + kB3) ^ kS8;
        d[3] = (u3 + kB3) ^ kS8;
        d[4] = (u4 + kB3) ^ kS8;
        d[5] = (u5 + kB3) ^ kS8;
        d[6] = (u6 + kB3) ^ kS8;
        d[7] = (u7 + kB3) ^ kS8;
    }
}


constexpr int kSgnStreamThreads    = 256; /* 4 wave64s */
constexpr int kSgnStreamWaves      = kSgnStreamThreads / kWave;
constexpr int kSgnStreamNR         = 2;
constexpr int kSgnStreamRowsBlk    = kSgnStreamWaves * kSgnStreamNR;       /* 8 rows/block */
constexpr int kSgnLdsThreads       = 512; /* 8 wave64s (M=2..4 full LDS A) */
constexpr int kSgnLdsWaves         = kSgnLdsThreads / kWave;
constexpr int kSgnLdsNR            = 2;
constexpr int kSgnLdsRowsBlk       = kSgnLdsWaves * kSgnLdsNR;             /* 16 rows/block */
constexpr int kSgnM16Pad           = 18;  /* 16 dwords + 2 pad: 8B-aligned, 0-conflict ds_read_b64 */
constexpr int kSgnTileThreads      = 256;
constexpr int kSgnTN               = 64;
constexpr int kSgnTilePad          = 18;  /* 16 dwords + 2 pad: 8B-aligned ds_read_b64 */

/* ---- B = 4 (kSigned i4) kernels ---- */

/* Zero-LDS, zero-barrier 2-row/wave64 NT streaming decode for kSigned i4 (M = 1, or MT*K > 32 KiB):
 * 1-step HBM2 weight prefetch + 16B load_i8x16 + linearity (zero inner-loop lane shuffles;
 * single 64-lane wave reduction at epilogue). 0 spills. */
template <int MT, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(kSgnStreamThreads) void iqr_s4_stream_nt_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ BS,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    const uint32_t t0 = IS_TABLE ? TBL[0] : 0u;
    const uint32_t t1 = IS_TABLE ? TBL[1] : 0u;
    const uint32_t t2 = IS_TABLE ? TBL[2] : 0u;
    const uint32_t t3 = IS_TABLE ? TBL[3] : 0u;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;
    const int q    = lane >> 2; /* 0..15: 16 groups in parallel */
    const int kl   = lane & 3;  /* 0..3 : 16B = 32 i4 weights within 64B group */

    const int n0 = (int)blockIdx.x * kSgnStreamRowsBlk + wave * kSgnStreamNR;
    if (n0 >= N) return;
    const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const size_t b_rb        = (size_t)G * 64u;
    const uint8_t*  b0_base  = W  + (size_t)n0 * b_rb + (size_t)kl * 16u;
    const uint8_t*  b1_base  = W  + (size_t)n1 * b_rb + (size_t)kl * 16u;
    const uint16_t* bs0_base = BS + (size_t)n0 * G;
    const uint16_t* bs1_base = BS + (size_t)n1 * G;

    v20_u32x4 bq0_nxt{ 0u, 0u, 0u, 0u }, bq1_nxt{ 0u, 0u, 0u, 0u };
    if (q < G) {
        bq0_nxt = __builtin_nontemporal_load((const v20_u32x4*)(b0_base + (size_t)q * 64u));
        bq1_nxt = __builtin_nontemporal_load((const v20_u32x4*)(b1_base + (size_t)q * 64u));
    }

    for (int g = q; g < G; g += 16) {
        const v20_u32x4 bq0 = bq0_nxt;
        const v20_u32x4 bq1 = bq1_nxt;
        const int gn = g + 16;
        if (gn < G) {
            bq0_nxt = __builtin_nontemporal_load((const v20_u32x4*)(b0_base + (size_t)gn * 64u));
            bq1_nxt = __builtin_nontemporal_load((const v20_u32x4*)(b1_base + (size_t)gn * 64u));
        }
        const float sb0 = bf16_to_f32((uint16_t)ldg_u16(bs0_base + g));
        const float sb1 = bf16_to_f32((uint16_t)ldg_u16(bs1_base + g));

        int32_t sub0[MT], sub1[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) { sub0[m] = 0; sub1[m] = 0; }

        const uint32_t bw0[4] = { bq0.x, bq0.y, bq0.z, bq0.w };
        const uint32_t bw1[4] = { bq1.x, bq1.y, bq1.z, bq1.w };
        const size_t k_off = (size_t)g * kBlock + (size_t)kl * 32u;

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t w00, w01, w02, w03;
            uint32_t w10, w11, w12, w13;
            unpack_i4x8_packed<IS_TABLE>(bw0[2 * h + 0], w00, w01, t0, t1, t2, t3);
            unpack_i4x8_packed<IS_TABLE>(bw0[2 * h + 1], w02, w03, t0, t1, t2, t3);
            unpack_i4x8_packed<IS_TABLE>(bw1[2 * h + 0], w10, w11, t0, t1, t2, t3);
            unpack_i4x8_packed<IS_TABLE>(bw1[2 * h + 1], w12, w13, t0, t1, t2, t3);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int mr = (m < M) ? m : (M - 1);
                const v20_u32x4 av = load_i8x16<A_ALIGN16, false>(
                    A + (size_t)mr * a_ld + k_off + (size_t)h * 16u);
                sub0[m] = sdot4_i8x4(av.x, w00, sub0[m]);
                sub0[m] = sdot4_i8x4(av.y, w01, sub0[m]);
                sub0[m] = sdot4_i8x4(av.z, w02, sub0[m]);
                sub0[m] = sdot4_i8x4(av.w, w03, sub0[m]);
                sub1[m] = sdot4_i8x4(av.x, w10, sub1[m]);
                sub1[m] = sdot4_i8x4(av.y, w11, sub1[m]);
                sub1[m] = sdot4_i8x4(av.z, w12, sub1[m]);
                sub1[m] = sdot4_i8x4(av.w, w13, sub1[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const float sa = ldg_f32(AS + (size_t)mr * sa_ld + g);
            acc0[m] = acc0[m] + ((float)sub0[m] * sa) * sb0;
            acc1[m] = acc1[m] + ((float)sub1[m] * sa) * sb1;
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = acc0[m];
        v0 = v0 + v20_xor_lane<1>(v0);
        v0 = v0 + v20_xor_lane<2>(v0);
        v0 = v0 + v20_xor_lane<4>(v0);
        v0 = v0 + v20_xor_lane<8>(v0);
        v0 = v0 + v20_xor_lane<16>(v0);
        v0 = v0 + v20_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(v0);

        float v1 = acc1[m];
        v1 = v1 + v20_xor_lane<1>(v1);
        v1 = v1 + v20_xor_lane<2>(v1);
        v1 = v1 + v20_xor_lane<4>(v1);
        v1 = v1 + v20_xor_lane<8>(v1);
        v1 = v1 + v20_xor_lane<16>(v1);
        v1 = v1 + v20_xor_lane<32>(v1);
        if (lane == 0 && m < M && n0 + 1 < N) Y[(size_t)m * y_ld + n1] = f32_to_bf16(v1);
    }
}

/* Single-stage LDS-cached NT streaming decode for kSigned i4 (M = 2..4, MT*K <= 32 KiB):
 * Caches A[MT, K] once per 16-row block (1 barrier), uses 16B ds_read_b128 + 1-step HBM2
 * weight prefetch + linearity (zero inner-loop lane shuffles) + <=64 VGPRs (0 spills). */
template <int MT, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(kSgnLdsThreads) void iqr_s4_stream_nt_lds_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ BS,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    extern __shared__ __align__(16) v20_u32x4 sA4[];
    const uint32_t t0 = IS_TABLE ? TBL[0] : 0u;
    const uint32_t t1 = IS_TABLE ? TBL[1] : 0u;
    const uint32_t t2 = IS_TABLE ? TBL[2] : 0u;
    const uint32_t t3 = IS_TABLE ? TBL[3] : 0u;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;
    const int q    = lane >> 2;
    const int kl   = lane & 3;
    const int K16  = G << 3;

    const int total16 = MT * K16;
    for (int idx = tid; idx < total16; idx += kSgnLdsThreads) {
        const int r  = idx / K16;
        const int s  = idx - r * K16;
        const int rr = (r < M) ? r : (M - 1);
        sA4[idx] = load_i8x16<A_ALIGN16, false>(A + (size_t)rr * a_ld + (size_t)s * 16u);
    }
    __syncthreads();

    const int n0 = (int)blockIdx.x * kSgnLdsRowsBlk + wave * kSgnLdsNR;
    if (n0 >= N) return;
    const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const size_t b_rb        = (size_t)G * 64u;
    const uint8_t*  b0_base  = W  + (size_t)n0 * b_rb + (size_t)kl * 16u;
    const uint8_t*  b1_base  = W  + (size_t)n1 * b_rb + (size_t)kl * 16u;
    const uint16_t* bs0_base = BS + (size_t)n0 * G;
    const uint16_t* bs1_base = BS + (size_t)n1 * G;

    v20_u32x4 bq0_nxt{ 0u, 0u, 0u, 0u }, bq1_nxt{ 0u, 0u, 0u, 0u };
    if (q < G) {
        bq0_nxt = __builtin_nontemporal_load((const v20_u32x4*)(b0_base + (size_t)q * 64u));
        bq1_nxt = __builtin_nontemporal_load((const v20_u32x4*)(b1_base + (size_t)q * 64u));
    }

    for (int g = q; g < G; g += 16) {
        const v20_u32x4 bq0 = bq0_nxt;
        const v20_u32x4 bq1 = bq1_nxt;
        const int gn = g + 16;
        if (gn < G) {
            bq0_nxt = __builtin_nontemporal_load((const v20_u32x4*)(b0_base + (size_t)gn * 64u));
            bq1_nxt = __builtin_nontemporal_load((const v20_u32x4*)(b1_base + (size_t)gn * 64u));
        }
        const float sb0 = bf16_to_f32((uint16_t)ldg_u16(bs0_base + g));
        const float sb1 = bf16_to_f32((uint16_t)ldg_u16(bs1_base + g));

        int32_t sub0[MT], sub1[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) { sub0[m] = 0; sub1[m] = 0; }

        const uint32_t bw0[4] = { bq0.x, bq0.y, bq0.z, bq0.w };
        const uint32_t bw1[4] = { bq1.x, bq1.y, bq1.z, bq1.w };
        const int s_off = (g << 3) + (kl << 1);

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t w00, w01, w02, w03;
            uint32_t w10, w11, w12, w13;
            unpack_i4x8_packed<IS_TABLE>(bw0[2 * h + 0], w00, w01, t0, t1, t2, t3);
            unpack_i4x8_packed<IS_TABLE>(bw0[2 * h + 1], w02, w03, t0, t1, t2, t3);
            unpack_i4x8_packed<IS_TABLE>(bw1[2 * h + 0], w10, w11, t0, t1, t2, t3);
            unpack_i4x8_packed<IS_TABLE>(bw1[2 * h + 1], w12, w13, t0, t1, t2, t3);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const v20_u32x4 av = sA4[m * K16 + s_off + h];
                sub0[m] = sdot4_i8x4(av.x, w00, sub0[m]);
                sub0[m] = sdot4_i8x4(av.y, w01, sub0[m]);
                sub0[m] = sdot4_i8x4(av.z, w02, sub0[m]);
                sub0[m] = sdot4_i8x4(av.w, w03, sub0[m]);
                sub1[m] = sdot4_i8x4(av.x, w10, sub1[m]);
                sub1[m] = sdot4_i8x4(av.y, w11, sub1[m]);
                sub1[m] = sdot4_i8x4(av.z, w12, sub1[m]);
                sub1[m] = sdot4_i8x4(av.w, w13, sub1[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const float sa = ldg_f32(AS + (size_t)mr * sa_ld + g);
            acc0[m] = acc0[m] + ((float)sub0[m] * sa) * sb0;
            acc1[m] = acc1[m] + ((float)sub1[m] * sa) * sb1;
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = acc0[m];
        v0 = v0 + v20_xor_lane<1>(v0);
        v0 = v0 + v20_xor_lane<2>(v0);
        v0 = v0 + v20_xor_lane<4>(v0);
        v0 = v0 + v20_xor_lane<8>(v0);
        v0 = v0 + v20_xor_lane<16>(v0);
        v0 = v0 + v20_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(v0);

        float v1 = acc1[m];
        v1 = v1 + v20_xor_lane<1>(v1);
        v1 = v1 + v20_xor_lane<2>(v1);
        v1 = v1 + v20_xor_lane<4>(v1);
        v1 = v1 + v20_xor_lane<8>(v1);
        v1 = v1 + v20_xor_lane<16>(v1);
        v1 = v1 + v20_xor_lane<32>(v1);
        if (lane == 0 && m < M && n0 + 1 < N) Y[(size_t)m * y_ld + n1] = f32_to_bf16(v1);
    }
}

/* Multi-wave K-strided zero-loop-barrier tiled kernel for kSigned i4 (5 <= M <= 32, or M <= 64 && N <= 2048):
 * KW wave64s/block stride g = wave; g < G; g += KW with private per-wave sA/sB (zero
 * __syncthreads inside the K loop!) and software-pipelined prefetch of the next half/group
 * overlapped with the sdot4 loop. One final __syncthreads reduces across KW waves in LDS.
 *   - TN = 16, KW = 4: 9.2 KiB LDS (6 blk/CU), 52 VGPRs, fills all 60 CUs even at N = 512.
 *   - TN = 32, KW = 4: 13.8 KiB LDS (4 blk/CU = 16 waves/CU), 63 VGPRs, 0 spills. */

template <int TM, int TN, int KW, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(KW * kWave) V20_WAVES(4) void iqr_s4_m16_kw_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ BS,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(TM == 8 || TM == 16, "TM must be 8 or 16");
    static_assert(TN == 16 || TN == 32, "TN must be 16 or 32");
    static_assert(KW == 2 || KW == 4, "KW must be 2 or 4");
    const uint32_t t0 = IS_TABLE ? TBL[0] : 0u;
    const uint32_t t1 = IS_TABLE ? TBL[1] : 0u;
    const uint32_t t2 = IS_TABLE ? TBL[2] : 0u;
    const uint32_t t3 = IS_TABLE ? TBL[3] : 0u;
    constexpr int MI = TM / 4;
    constexpr int NJ = TN / 16;

    union Shared {
        struct {
            uint32_t sA[KW][TM][kSgnM16Pad];
            uint32_t sB[KW][TN][kSgnM16Pad];
        } k;
        float sRed[KW][TM][TN];
    };
    __shared__ __align__(8) Shared smem;

    const int tid    = (int)threadIdx.x;
    const int wave   = tid >> 6;
    const int lane   = tid & (kWave - 1);
    const int tr     = lane >> 4;        /* 0..3 */
    const int tc     = lane & 15;        /* 0..15 */
    const int m0     = (int)blockIdx.y * TM;
    const int n0     = (int)blockIdx.x * TN;
    const int a_row  = lane >> 2;        /* 0..15 (only 0..TM-1 active) */
    const int a_stp  = lane & 3;         /* 0..3 */
    const size_t b_rb = (size_t)G * 64u;

    /* B load geometry: TN=32 -> b_r0=lane>>1 (0..31), b_part=lane&1 (16B/lane);
     *                  TN=16 -> b_r0=lane>>2 (0..15), b_part=lane&3 (8B/lane). */
    const int b_r0   = (TN == 32) ? (lane >> 1) : (lane >> 2);
    const int b_part = (TN == 32) ? (lane & 1)  : (lane & 3);
    const int bn     = n0 + b_r0;
    const bool bn_ok = (bn < N);
    const bool a_in  = (a_row < TM);
    const bool a_ok  = a_in && (m0 + a_row < M);
    const int8_t*  a_row_p = A + (size_t)(m0 + a_row) * a_ld + (size_t)a_stp * 16u;
    const uint8_t* b_row_p = W + (size_t)bn * b_rb + (size_t)b_part * ((TN == 32) ? 16u : 8u);

    float acc[MI][NJ];
    int32_t sub[MI][NJ];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) { acc[i][j] = 0.0f; sub[i][j] = 0; }
    }

    auto load_a = [&](int g, int half) -> v20_u32x4 {
        if (!a_ok) return v20_u32x4{ 0u, 0u, 0u, 0u };
        const size_t k_base = (size_t)g * kBlock + (size_t)half * 64u;
        return load_i8x16<A_ALIGN16, false>(a_row_p + k_base);
    };
    auto load_b32 = [&](int g, int half) -> v20_u32x4 {
        if (!bn_ok) return v20_u32x4{ 0u, 0u, 0u, 0u };
        const size_t kb = (size_t)g * 64u + (size_t)half * 32u;
        return __builtin_nontemporal_load((const v20_u32x4*)(b_row_p + kb));
    };
    auto load_b16 = [&](int g, int half) -> v20_u32x2 {
        if (!bn_ok) return v20_u32x2{ 0u, 0u };
        const size_t kb = (size_t)g * 64u + (size_t)half * 32u;
        return __builtin_nontemporal_load((const v20_u32x2*)(b_row_p + kb));
    };

    v20_u32x4 av_cur{ 0u, 0u, 0u, 0u };
    v20_u32x4 b32_cur{ 0u, 0u, 0u, 0u };
    v20_u32x2 b16_cur{ 0u, 0u };
    if (wave < G) {
        av_cur = load_a(wave, 0);
        if constexpr (TN == 32) b32_cur = load_b32(wave, 0);
        else                    b16_cur = load_b16(wave, 0);
    }

    for (int g = wave; g < G; g += KW) {
        const int gn = g + KW;
        /* --- half 0 --- */
        if (a_in) {
            *(v20_u32x2*)(&smem.k.sA[wave][a_row][a_stp * 4 + 0]) = v20_u32x2{ av_cur.x, av_cur.y };
            *(v20_u32x2*)(&smem.k.sA[wave][a_row][a_stp * 4 + 2]) = v20_u32x2{ av_cur.z, av_cur.w };
        }
        if constexpr (TN == 32) {
            uint32_t lo, hi;
            unpack_i4x8_packed<IS_TABLE>(b32_cur.x, lo, hi, t0, t1, t2, t3);
            *(v20_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 0]) = v20_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b32_cur.y, lo, hi, t0, t1, t2, t3);
            *(v20_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 2]) = v20_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b32_cur.z, lo, hi, t0, t1, t2, t3);
            *(v20_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 4]) = v20_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b32_cur.w, lo, hi, t0, t1, t2, t3);
            *(v20_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 6]) = v20_u32x2{ lo, hi };
        } else {
            uint32_t lo, hi;
            unpack_i4x8_packed<IS_TABLE>(b16_cur.x, lo, hi, t0, t1, t2, t3);
            *(v20_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 4 + 0]) = v20_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b16_cur.y, lo, hi, t0, t1, t2, t3);
            *(v20_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 4 + 2]) = v20_u32x2{ lo, hi };
        }
        /* Prefetch half 1 while waiting/computing half 0 */
        av_cur = load_a(g, 1);
        if constexpr (TN == 32) b32_cur = load_b32(g, 1);
        else                    b16_cur = load_b16(g, 1);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll 1
        for (int kc = 0; kc < 16; kc += 2) {
            v20_u32x2 bf[NJ];
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                bf[j] = *(const v20_u32x2*)(&smem.k.sB[wave][tc + j * 16][kc]);
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const v20_u32x2 af = *(const v20_u32x2*)(&smem.k.sA[wave][tr + i * 4][kc]);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    sub[i][j] = sdot4_i8x4(af.x, bf[j].x, sub[i][j]);
                    sub[i][j] = sdot4_i8x4(af.y, bf[j].y, sub[i][j]);
                }
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        /* --- half 1 --- */
        if (a_in) {
            *(v20_u32x2*)(&smem.k.sA[wave][a_row][a_stp * 4 + 0]) = v20_u32x2{ av_cur.x, av_cur.y };
            *(v20_u32x2*)(&smem.k.sA[wave][a_row][a_stp * 4 + 2]) = v20_u32x2{ av_cur.z, av_cur.w };
        }
        if constexpr (TN == 32) {
            uint32_t lo, hi;
            unpack_i4x8_packed<IS_TABLE>(b32_cur.x, lo, hi, t0, t1, t2, t3);
            *(v20_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 0]) = v20_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b32_cur.y, lo, hi, t0, t1, t2, t3);
            *(v20_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 2]) = v20_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b32_cur.z, lo, hi, t0, t1, t2, t3);
            *(v20_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 4]) = v20_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b32_cur.w, lo, hi, t0, t1, t2, t3);
            *(v20_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 8 + 6]) = v20_u32x2{ lo, hi };
        } else {
            uint32_t lo, hi;
            unpack_i4x8_packed<IS_TABLE>(b16_cur.x, lo, hi, t0, t1, t2, t3);
            *(v20_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 4 + 0]) = v20_u32x2{ lo, hi };
            unpack_i4x8_packed<IS_TABLE>(b16_cur.y, lo, hi, t0, t1, t2, t3);
            *(v20_u32x2*)(&smem.k.sB[wave][b_r0][b_part * 4 + 2]) = v20_u32x2{ lo, hi };
        }
        /* Prefetch next group (g + KW, half 0) before half 1 compute */
        if (gn < G) {
            av_cur = load_a(gn, 0);
            if constexpr (TN == 32) b32_cur = load_b32(gn, 0);
            else                    b16_cur = load_b16(gn, 0);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll 1
        for (int kc = 0; kc < 16; kc += 2) {
            v20_u32x2 bf[NJ];
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                bf[j] = *(const v20_u32x2*)(&smem.k.sB[wave][tc + j * 16][kc]);
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const v20_u32x2 af = *(const v20_u32x2*)(&smem.k.sA[wave][tr + i * 4][kc]);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    sub[i][j] = sdot4_i8x4(af.x, bf[j].x, sub[i][j]);
                    sub[i][j] = sdot4_i8x4(af.y, bf[j].y, sub[i][j]);
                }
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        float sa[MI], sb[NJ];
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int m = m0 + tr + i * 4;
            sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld + g) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const int n = n0 + tc + j * 16;
            sb[j] = (n < N) ? bf16_to_f32((uint16_t)ldg_u16(BS + (size_t)n * G + g)) : 0.0f;
        }
#pragma unroll
        for (int i = 0; i < MI; ++i) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                acc[i][j] = acc[i][j] + ((float)sub[i][j] * sa[i]) * sb[j];
                sub[i][j] = 0;
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            smem.sRed[wave][tr + i * 4][tc + j * 16] = acc[i][j];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < TM * TN; idx += KW * kWave) {
        const int ml = idx / TN;
        const int nl = idx - ml * TN;
        const int m  = m0 + ml;
        const int n  = n0 + nl;
        if (m < M && n < N) {
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < KW; ++w) v = v + smem.sRed[w][ml][nl];
            Y[(size_t)m * y_ld + n] = f32_to_bf16(v);
        }
    }
}

/* Prefill tiled kernel for kSigned i4 (M > 32): TM=64, TN=64, KC=64, 1-step software-pipelined
 * global prefetch overlapped with vectorized ds_read_b64 sdot4 compute, V20_WAVES(2), 0 spills. */
template <bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(kSgnTileThreads) V20_WAVES(2) void iqr_s4_tiled_m64_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ BS,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    __shared__ __align__(8) uint32_t sA[64][kSgnTilePad];
    __shared__ __align__(8) uint32_t sB[kSgnTN][kSgnTilePad];
    const uint32_t t0 = IS_TABLE ? TBL[0] : 0u;
    const uint32_t t1 = IS_TABLE ? TBL[1] : 0u;
    const uint32_t t2 = IS_TABLE ? TBL[2] : 0u;
    const uint32_t t3 = IS_TABLE ? TBL[3] : 0u;

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4;
    const int tc     = tid & 15;
    const int m0     = (int)blockIdx.y * 64;
    const int n0     = (int)blockIdx.x * kSgnTN;
    const int st_row = tid >> 2;
    const int st_stp = tid & 3;
    const size_t b_rb = (size_t)G * 64u;
    const int am     = m0 + st_row;
    const int bn     = n0 + st_row;
    const bool am_ok = (am < M);
    const bool bn_ok = (bn < N);
    const int8_t*  a_row_p = A + (size_t)am * a_ld + (size_t)st_stp * 16u;
    const uint8_t* b_row_p = W + (size_t)bn * b_rb + (size_t)st_stp * 8u;

    float acc[4][4];
    int32_t sub[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j] = 0.0f; sub[i][j] = 0; }
    }

    auto load_a = [&](int g, int half) -> v20_u32x4 {
        if (!am_ok) return v20_u32x4{ 0u, 0u, 0u, 0u };
        const size_t k_base = (size_t)g * kBlock + (size_t)half * 64u;
        return load_i8x16<A_ALIGN16, false>(a_row_p + k_base);
    };
    auto load_b = [&](int g, int half) -> v20_u32x2 {
        if (!bn_ok) return v20_u32x2{ 0u, 0u };
        const size_t kb = (size_t)g * 64u + (size_t)half * 32u;
        return *(const __attribute__((address_space(1))) v20_u32x2*)(b_row_p + kb);
    };

    v20_u32x4 av_cur = (G > 0) ? load_a(0, 0) : v20_u32x4{ 0u, 0u, 0u, 0u };
    v20_u32x2 bw_cur = (G > 0) ? load_b(0, 0) : v20_u32x2{ 0u, 0u };

    for (int g = 0; g < G; ++g) {
        /* --- half 0 --- */
        *(v20_u32x2*)(&sA[st_row][st_stp * 4 + 0]) = v20_u32x2{ av_cur.x, av_cur.y };
        *(v20_u32x2*)(&sA[st_row][st_stp * 4 + 2]) = v20_u32x2{ av_cur.z, av_cur.w };
        {
            uint32_t b0, b1, b2, b3;
            unpack_i4x8_packed<IS_TABLE>(bw_cur.x, b0, b1, t0, t1, t2, t3);
            unpack_i4x8_packed<IS_TABLE>(bw_cur.y, b2, b3, t0, t1, t2, t3);
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v20_u32x2{ b0, b1 };
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v20_u32x2{ b2, b3 };
        }
        av_cur = load_a(g, 1);
        bw_cur = load_b(g, 1);
        __syncthreads();

#pragma unroll 1
        for (int kc = 0; kc < 16; kc += 2) {
            v20_u32x2 af[4], bf[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) af[i] = *(const v20_u32x2*)(&sA[tr + i * 16][kc]);
#pragma unroll
            for (int j = 0; j < 4; ++j) bf[j] = *(const v20_u32x2*)(&sB[tc + j * 16][kc]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sub[i][j] = sdot4_i8x4(af[i].x, bf[j].x, sub[i][j]);
                    sub[i][j] = sdot4_i8x4(af[i].y, bf[j].y, sub[i][j]);
                }
            }
        }
        __syncthreads();

        /* --- half 1 --- */
        *(v20_u32x2*)(&sA[st_row][st_stp * 4 + 0]) = v20_u32x2{ av_cur.x, av_cur.y };
        *(v20_u32x2*)(&sA[st_row][st_stp * 4 + 2]) = v20_u32x2{ av_cur.z, av_cur.w };
        {
            uint32_t b0, b1, b2, b3;
            unpack_i4x8_packed<IS_TABLE>(bw_cur.x, b0, b1, t0, t1, t2, t3);
            unpack_i4x8_packed<IS_TABLE>(bw_cur.y, b2, b3, t0, t1, t2, t3);
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v20_u32x2{ b0, b1 };
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v20_u32x2{ b2, b3 };
        }
        if (g + 1 < G) {
            av_cur = load_a(g + 1, 0);
            bw_cur = load_b(g + 1, 0);
        }
        float sa[4], sb[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = m0 + tr + i * 16;
            sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld + g) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            sb[j] = (n < N) ? bf16_to_f32((uint16_t)ldg_u16(BS + (size_t)n * G + g)) : 0.0f;
        }
        __syncthreads();

#pragma unroll 1
        for (int kc = 0; kc < 16; kc += 2) {
            v20_u32x2 af[4], bf[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) af[i] = *(const v20_u32x2*)(&sA[tr + i * 16][kc]);
#pragma unroll
            for (int j = 0; j < 4; ++j) bf[j] = *(const v20_u32x2*)(&sB[tc + j * 16][kc]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sub[i][j] = sdot4_i8x4(af[i].x, bf[j].x, sub[i][j]);
                    sub[i][j] = sdot4_i8x4(af[i].y, bf[j].y, sub[i][j]);
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 4; ++i) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[i][j] = acc[i][j] + ((float)sub[i][j] * sa[i]) * sb[j];
                sub[i][j] = 0;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int m = m0 + tr + i * 16;
        if (m >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[i][j]);
        }
    }
}

/* ---- B = 2 (kSigned i2) kernels ---- */

/* Zero-LDS, zero-barrier 2-row/wave64 NT streaming decode for kSigned i2 (M <= 4):
 * 2 lanes/group x 32 groups/wave64 x 16B/lane = 1024B contiguous NT load per wave64. */
template <int MT, bool A_ALIGN16>
__global__ __launch_bounds__(kSgnStreamThreads) void iqr_s2_stream_nt_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ BS,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int y_ld) {
    const int tid    = (int)threadIdx.x;
    const int lane   = tid & (kWave - 1);
    const int wave   = tid >> 6;
    const int g_lane = lane >> 1; /* 0..31: 32 groups in parallel */
    const int hl     = lane & 1;  /* 0..1 : first/second 16B (64 weights) */

    const int n0 = (int)blockIdx.x * kSgnStreamRowsBlk + wave * kSgnStreamNR;
    if (n0 >= N) return;
    const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const size_t b_rb        = (size_t)G * 32u;
    const uint8_t*  b0_base  = W  + (size_t)n0 * b_rb + (size_t)hl * 16u;
    const uint8_t*  b1_base  = W  + (size_t)n1 * b_rb + (size_t)hl * 16u;
    const uint16_t* bs0_base = BS + (size_t)n0 * G;
    const uint16_t* bs1_base = BS + (size_t)n1 * G;

    for (int g = g_lane; g < G; g += 32) {
        const v20_u32x4 bq0 = __builtin_nontemporal_load((const v20_u32x4*)(b0_base + (size_t)g * 32u));
        const v20_u32x4 bq1 = __builtin_nontemporal_load((const v20_u32x4*)(b1_base + (size_t)g * 32u));
        const uint32_t bw0[4] = { bq0.x, bq0.y, bq0.z, bq0.w };
        const uint32_t bw1[4] = { bq1.x, bq1.y, bq1.z, bq1.w };

        const float sb0 = (hl == 0) ? bf16_to_f32((uint16_t)ldg_u16(bs0_base + g)) : 0.0f;
        const float sb1 = (hl == 0) ? bf16_to_f32((uint16_t)ldg_u16(bs1_base + g)) : 0.0f;

        int32_t sub0[MT], sub1[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) { sub0[m] = 0; sub1[m] = 0; }

        const size_t k_off = (size_t)g * kBlock + (size_t)hl * 64u;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t w00, w01, w02, w03;
            uint32_t w10, w11, w12, w13;
            unpack_i2x16_packed(bw0[u], w00, w01, w02, w03);
            unpack_i2x16_packed(bw1[u], w10, w11, w12, w13);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int mr = (m < M) ? m : (M - 1);
                const v20_u32x4 av = load_i8x16<A_ALIGN16, false>(
                    A + (size_t)mr * a_ld + k_off + (size_t)u * 16u);
                sub0[m] = sdot4_i8x4(av.x, w00, sub0[m]);
                sub0[m] = sdot4_i8x4(av.y, w01, sub0[m]);
                sub0[m] = sdot4_i8x4(av.z, w02, sub0[m]);
                sub0[m] = sdot4_i8x4(av.w, w03, sub0[m]);
                sub1[m] = sdot4_i8x4(av.x, w10, sub1[m]);
                sub1[m] = sdot4_i8x4(av.y, w11, sub1[m]);
                sub1[m] = sdot4_i8x4(av.z, w12, sub1[m]);
                sub1[m] = sdot4_i8x4(av.w, w13, sub1[m]);
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const int32_t tot0 = v20_xor_sum_i32<2>(sub0[m]);
            const int32_t tot1 = v20_xor_sum_i32<2>(sub1[m]);
            if (hl == 0) {
                const float sa = ldg_f32(AS + (size_t)mr * sa_ld + g);
                acc0[m] = acc0[m] + ((float)tot0 * sa) * sb0;
                acc1[m] = acc1[m] + ((float)tot1 * sa) * sb1;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = (hl == 0) ? acc0[m] : 0.0f;
        v0 = v0 + v20_xor_lane<2>(v0);
        v0 = v0 + v20_xor_lane<4>(v0);
        v0 = v0 + v20_xor_lane<8>(v0);
        v0 = v0 + v20_xor_lane<16>(v0);
        v0 = v0 + v20_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(v0);

        float v1 = (hl == 0) ? acc1[m] : 0.0f;
        v1 = v1 + v20_xor_lane<2>(v1);
        v1 = v1 + v20_xor_lane<4>(v1);
        v1 = v1 + v20_xor_lane<8>(v1);
        v1 = v1 + v20_xor_lane<16>(v1);
        v1 = v1 + v20_xor_lane<32>(v1);
        if (lane == 0 && m < M && n0 + 1 < N) Y[(size_t)m * y_ld + n1] = f32_to_bf16(v1);
    }
}

/* Single-stage LDS-cached NT streaming decode for kSigned i2 (M = 2..4, MT*K <= 32 KiB). */
template <int MT, bool A_ALIGN16>
__global__ __launch_bounds__(kSgnLdsThreads) void iqr_s2_stream_nt_lds_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ BS,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int y_ld) {
    extern __shared__ __align__(16) v20_u32x4 sA4[];
    const int tid    = (int)threadIdx.x;
    const int lane   = tid & (kWave - 1);
    const int wave   = tid >> 6;
    const int g_lane = lane >> 1;
    const int hl     = lane & 1;
    const int K16    = G << 3;

    const int total16 = MT * K16;
    for (int idx = tid; idx < total16; idx += kSgnLdsThreads) {
        const int r  = idx / K16;
        const int s  = idx - r * K16;
        const int rr = (r < M) ? r : (M - 1);
        sA4[idx] = load_i8x16<A_ALIGN16, false>(A + (size_t)rr * a_ld + (size_t)s * 16u);
    }
    __syncthreads();

    const int n0 = (int)blockIdx.x * kSgnLdsRowsBlk + wave * kSgnLdsNR;
    if (n0 >= N) return;
    const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const size_t b_rb        = (size_t)G * 32u;
    const uint8_t*  b0_base  = W  + (size_t)n0 * b_rb + (size_t)hl * 16u;
    const uint8_t*  b1_base  = W  + (size_t)n1 * b_rb + (size_t)hl * 16u;
    const uint16_t* bs0_base = BS + (size_t)n0 * G;
    const uint16_t* bs1_base = BS + (size_t)n1 * G;

    for (int g = g_lane; g < G; g += 32) {
        const v20_u32x4 bq0 = __builtin_nontemporal_load((const v20_u32x4*)(b0_base + (size_t)g * 32u));
        const v20_u32x4 bq1 = __builtin_nontemporal_load((const v20_u32x4*)(b1_base + (size_t)g * 32u));
        const uint32_t bw0[4] = { bq0.x, bq0.y, bq0.z, bq0.w };
        const uint32_t bw1[4] = { bq1.x, bq1.y, bq1.z, bq1.w };

        const float sb0 = (hl == 0) ? bf16_to_f32((uint16_t)ldg_u16(bs0_base + g)) : 0.0f;
        const float sb1 = (hl == 0) ? bf16_to_f32((uint16_t)ldg_u16(bs1_base + g)) : 0.0f;

        int32_t sub0[MT], sub1[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) { sub0[m] = 0; sub1[m] = 0; }

        const int s_off = (g << 3) + (hl << 2);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t w00, w01, w02, w03;
            uint32_t w10, w11, w12, w13;
            unpack_i2x16_packed(bw0[u], w00, w01, w02, w03);
            unpack_i2x16_packed(bw1[u], w10, w11, w12, w13);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const v20_u32x4 av = sA4[m * K16 + s_off + u];
                sub0[m] = sdot4_i8x4(av.x, w00, sub0[m]);
                sub0[m] = sdot4_i8x4(av.y, w01, sub0[m]);
                sub0[m] = sdot4_i8x4(av.z, w02, sub0[m]);
                sub0[m] = sdot4_i8x4(av.w, w03, sub0[m]);
                sub1[m] = sdot4_i8x4(av.x, w10, sub1[m]);
                sub1[m] = sdot4_i8x4(av.y, w11, sub1[m]);
                sub1[m] = sdot4_i8x4(av.z, w12, sub1[m]);
                sub1[m] = sdot4_i8x4(av.w, w13, sub1[m]);
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const int32_t tot0 = v20_xor_sum_i32<2>(sub0[m]);
            const int32_t tot1 = v20_xor_sum_i32<2>(sub1[m]);
            if (hl == 0) {
                const float sa = ldg_f32(AS + (size_t)mr * sa_ld + g);
                acc0[m] = acc0[m] + ((float)tot0 * sa) * sb0;
                acc1[m] = acc1[m] + ((float)tot1 * sa) * sb1;
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = (hl == 0) ? acc0[m] : 0.0f;
        v0 = v0 + v20_xor_lane<2>(v0);
        v0 = v0 + v20_xor_lane<4>(v0);
        v0 = v0 + v20_xor_lane<8>(v0);
        v0 = v0 + v20_xor_lane<16>(v0);
        v0 = v0 + v20_xor_lane<32>(v0);
        if (lane == 0 && m < M) Y[(size_t)m * y_ld + n0] = f32_to_bf16(v0);

        float v1 = (hl == 0) ? acc1[m] : 0.0f;
        v1 = v1 + v20_xor_lane<2>(v1);
        v1 = v1 + v20_xor_lane<4>(v1);
        v1 = v1 + v20_xor_lane<8>(v1);
        v1 = v1 + v20_xor_lane<16>(v1);
        v1 = v1 + v20_xor_lane<32>(v1);
        if (lane == 0 && m < M && n0 + 1 < N) Y[(size_t)m * y_ld + n1] = f32_to_bf16(v1);
    }
}

/* Tiled kernel for kSigned i2 (M > 4): TM in {16, 64}, TN=64, KC=64, V20_WAVES(2), 0 spills. */
template <int TM, bool A_ALIGN16, bool B_NT>
__global__ __launch_bounds__(kSgnTileThreads) V20_WAVES(2) void iqr_s2_tiled_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ BS,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int y_ld) {
    static_assert(TM == 16 || TM == 64, "TM must be 16 or 64");
    constexpr int MI = TM / 16;

    __shared__ uint32_t sA[TM][kSgnTilePad];
    __shared__ uint32_t sB[kSgnTN][kSgnTilePad];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4;
    const int tc     = tid & 15;
    const int m0     = (int)blockIdx.y * TM;
    const int n0     = (int)blockIdx.x * kSgnTN;
    const int st_row = tid >> 2;
    const int st_stp = tid & 3;
    const size_t b_rb = (size_t)G * 32u;

    float acc[MI][4];
    int32_t sub[MI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j] = 0.0f; sub[i][j] = 0; }
    }

    for (int g = 0; g < G; ++g) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const size_t k_base = (size_t)g * kBlock + (size_t)half * 64u;

            if (st_row < TM) {
                const int am = m0 + st_row;
                if (am < M) {
                    const v20_u32x4 av = load_i8x16<A_ALIGN16, false>(
                        A + (size_t)am * a_ld + k_base + (size_t)st_stp * 16u);
                    sA[st_row][st_stp * 4 + 0] = av.x;
                    sA[st_row][st_stp * 4 + 1] = av.y;
                    sA[st_row][st_stp * 4 + 2] = av.z;
                    sA[st_row][st_stp * 4 + 3] = av.w;
                } else {
                    sA[st_row][st_stp * 4 + 0] = 0u;
                    sA[st_row][st_stp * 4 + 1] = 0u;
                    sA[st_row][st_stp * 4 + 2] = 0u;
                    sA[st_row][st_stp * 4 + 3] = 0u;
                }
            }

            const int bn = n0 + st_row;
            if (bn < N) {
                const uint32_t* bp = (const uint32_t*)(W + (size_t)bn * b_rb + (k_base >> 2) +
                                                       (size_t)st_stp * 4u);
                const uint32_t w = B_NT ? __builtin_nontemporal_load(bp) : ldg_u32(bp);
                uint32_t b0, b1, b2, b3;
                unpack_i2x16_packed(w, b0, b1, b2, b3);
                sB[st_row][st_stp * 4 + 0] = b0;
                sB[st_row][st_stp * 4 + 1] = b1;
                sB[st_row][st_stp * 4 + 2] = b2;
                sB[st_row][st_stp * 4 + 3] = b3;
            } else {
                sB[st_row][st_stp * 4 + 0] = 0u;
                sB[st_row][st_stp * 4 + 1] = 0u;
                sB[st_row][st_stp * 4 + 2] = 0u;
                sB[st_row][st_stp * 4 + 3] = 0u;
            }
            __syncthreads();

#pragma unroll 1
            for (int kc = 0; kc < 16; ++kc) {
                uint32_t af[MI], bf[4];
#pragma unroll
                for (int i = 0; i < MI; ++i) af[i] = sA[tr + i * 16][kc];
#pragma unroll
                for (int j = 0; j < 4; ++j) bf[j] = sB[tc + j * 16][kc];
#pragma unroll
                for (int i = 0; i < MI; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) sub[i][j] = sdot4_i8x4(af[i], bf[j], sub[i][j]);
                }
            }
            __syncthreads();
        }

        float sa[MI], sb[4];
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int m = m0 + tr + i * 16;
            sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld + g) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            sb[j] = (n < N) ? bf16_to_f32((uint16_t)ldg_u16(BS + (size_t)n * G + g)) : 0.0f;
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

/* ---- B = 3 (kSigned i3, 16x128 tile-SOA) kernels ---- */

/* Tile-SOA NT streaming decode for kSigned i3 (M <= 4):
 * One block owns one 16-row tile (rt = blockIdx.x) with KW wave64s striding across kb.
 * Every weight load is a 100% contiguous 256B (4 exact 64B cache lines) NT transaction,
 * with 1-step software prefetch across kb + KW. */
template <uint32_t MT, uint32_t KW, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(KW * kWave) void iqr_s3_decode_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t nkb,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    __shared__ float s_red[KW][16u * MT];
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }

    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t lane = tid & (kWave - 1u);
    const uint32_t wave = tid >> 6;
    const uint32_t r    = lane >> 2;  /* 0..15: row within 16-row tile */
    const uint32_t kl   = lane & 3u;  /* 0..3 : 32-col chunk within 128-K group */
    const uint32_t rt   = (uint32_t)blockIdx.x;
    const uint32_t row0 = rt * 16u;

    float acc[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) acc[m] = 0.0f;

    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    if (wave < nkb) {
        const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt * nkb + wave) * 768u);
        w0 = __builtin_nontemporal_load(t0 +   0u + lane);
        w1 = __builtin_nontemporal_load(t0 +  64u + lane);
        w2 = __builtin_nontemporal_load(t0 + 128u + lane);
    }

    for (uint32_t kb = wave; kb < nkb; kb += KW) {
        const uint32_t cw0 = w0, cw1 = w1, cw2 = w2;
        const uint32_t kbn = kb + KW;
        if (kbn < nkb) {
            const uint32_t* tn = (const uint32_t*)(W + ((size_t)rt * nkb + kbn) * 768u);
            w0 = __builtin_nontemporal_load(tn +   0u + lane);
            w1 = __builtin_nontemporal_load(tn +  64u + lane);
            w2 = __builtin_nontemporal_load(tn + 128u + lane);
        }

        uint32_t wd[8];
        unpack_i3x32_packed<IS_TABLE>(cw0, cw1, cw2, wd, tbl_lo, tbl_hi);

        const float sb = (kl == 0u)
            ? bf16_to_f32((uint16_t)ldg_u16(S + ((size_t)rt * nkb + kb) * 16u + r))
            : 0.0f;
        const size_t k_off = (size_t)kb * kBlock + (size_t)kl * 32u;

#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            const uint32_t mr  = (m < M) ? m : (M - 1u);
            const int8_t* ap   = A + (size_t)mr * a_ld + k_off;
            const v20_u32x4 a0 = load_i8x16<A_ALIGN16, false>(ap);
            const v20_u32x4 a1 = load_i8x16<A_ALIGN16, false>(ap + 16);

            int32_t sub = 0;
            sub = sdot4_i8x4(a0.x, wd[0], sub);
            sub = sdot4_i8x4(a0.y, wd[1], sub);
            sub = sdot4_i8x4(a0.z, wd[2], sub);
            sub = sdot4_i8x4(a0.w, wd[3], sub);
            sub = sdot4_i8x4(a1.x, wd[4], sub);
            sub = sdot4_i8x4(a1.y, wd[5], sub);
            sub = sdot4_i8x4(a1.z, wd[6], sub);
            sub = sdot4_i8x4(a1.w, wd[7], sub);

            const int32_t tot = v20_xor_sum_i32<4>(sub);
            if (kl == 0u) {
                const float sa = ldg_f32(AS + (size_t)mr * sa_ld + kb);
                acc[m] = acc[m] + ((float)tot * sa) * sb;
            }
        }
    }

    if (kl == 0u) {
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) s_red[wave][r * MT + m] = acc[m];
    }
    __syncthreads();

    if (tid < 16u * MT) {
        const uint32_t q = tid / MT;
        const uint32_t m = tid % MT;
        if (m < M) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) v = v + s_red[w][tid];
            Y[(size_t)m * y_ld + row0 + q] = f32_to_bf16(v);
        }
    }
}

/* Zero-dynamic-LDS 2-tile/wave64 (32-row) decode for kSigned i3 (M = 2..4):
 * Each wave64 loads A[MT, 32] once from L1 (broadcast across 16 rows/tile x 2 tiles = 32-way
 * A reuse!), 1-step prefetches both 768B tiles, and eliminates inner-loop xor_sum via linearity. */
template <uint32_t MT, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(256) V20_WAVES(4) void iqr_s3_decode_nr2_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t N, uint32_t nkb,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    __shared__ float s_red[4][32u * MT];
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t lane  = tid & (kWave - 1u);
    const uint32_t kw    = tid >> 6;          /* 0..3: K-stride wave */
    const uint32_t r     = lane >> 2;         /* 0..15: row within 16-row tile */
    const uint32_t kl    = lane & 3u;         /* 0..3 : 32-col chunk within 128-K group */
    const uint32_t rt0   = (uint32_t)blockIdx.x * 2u;
    const uint32_t rt1   = rt0 + 1u;
    const bool ok0       = (rt0 * 16u < N);
    const bool ok1       = (rt1 * 16u < N);

    float acc0[MT], acc1[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    uint32_t w0a = 0u, w1a = 0u, w2a = 0u;
    uint32_t w0b = 0u, w1b = 0u, w2b = 0u;
    if (kw < nkb) {
        if (ok0) {
            const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt0 * nkb + kw) * 768u);
            w0a = __builtin_nontemporal_load(t0 +   0u + lane);
            w1a = __builtin_nontemporal_load(t0 +  64u + lane);
            w2a = __builtin_nontemporal_load(t0 + 128u + lane);
        }
        if (ok1) {
            const uint32_t* t1 = (const uint32_t*)(W + ((size_t)rt1 * nkb + kw) * 768u);
            w0b = __builtin_nontemporal_load(t1 +   0u + lane);
            w1b = __builtin_nontemporal_load(t1 +  64u + lane);
            w2b = __builtin_nontemporal_load(t1 + 128u + lane);
        }
    }

    for (uint32_t kb = kw; kb < nkb; kb += 4u) {
        const uint32_t cw0a = w0a, cw1a = w1a, cw2a = w2a;
        const uint32_t cw0b = w0b, cw1b = w1b, cw2b = w2b;
        const uint32_t kbn = kb + 4u;
        if (kbn < nkb) {
            if (ok0) {
                const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt0 * nkb + kbn) * 768u);
                w0a = __builtin_nontemporal_load(t0 +   0u + lane);
                w1a = __builtin_nontemporal_load(t0 +  64u + lane);
                w2a = __builtin_nontemporal_load(t0 + 128u + lane);
            }
            if (ok1) {
                const uint32_t* t1 = (const uint32_t*)(W + ((size_t)rt1 * nkb + kbn) * 768u);
                w0b = __builtin_nontemporal_load(t1 +   0u + lane);
                w1b = __builtin_nontemporal_load(t1 +  64u + lane);
                w2b = __builtin_nontemporal_load(t1 + 128u + lane);
            }
        }

        uint32_t wda[8], wdb[8];
        if constexpr (IS_TABLE) {
            uint32_t vlo = tbl_lo;
            asm volatile("" : "+v"(vlo));
            unpack_i3x32_packed<true>(cw0a, cw1a, cw2a, wda, vlo, tbl_hi);
            unpack_i3x32_packed<true>(cw0b, cw1b, cw2b, wdb, vlo, tbl_hi);
        } else {
            unpack_i3x32_packed<false>(cw0a, cw1a, cw2a, wda, 0u, 0u);
            unpack_i3x32_packed<false>(cw0b, cw1b, cw2b, wdb, 0u, 0u);
        }

        const float sb0 = ok0 ? bf16_to_f32((uint16_t)ldg_u16(S + ((size_t)rt0 * nkb + kb) * 16u + r)) : 0.0f;
        const float sb1 = ok1 ? bf16_to_f32((uint16_t)ldg_u16(S + ((size_t)rt1 * nkb + kb) * 16u + r)) : 0.0f;
        const size_t k_off = (size_t)kb * kBlock + (size_t)kl * 32u;

#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            const uint32_t mr = (m < M) ? m : (M - 1u);
            const int8_t* ap  = A + (size_t)mr * a_ld + k_off;
            const v20_u32x4 a0 = load_i8x16<A_ALIGN16, false>(ap);
            const v20_u32x4 a1 = load_i8x16<A_ALIGN16, false>(ap + 16);
            const float sa = ldg_f32(AS + (size_t)mr * sa_ld + kb);

            int32_t s0 = 0, s1 = 0;
            s0 = sdot4_i8x4(a0.x, wda[0], s0); s1 = sdot4_i8x4(a0.x, wdb[0], s1);
            s0 = sdot4_i8x4(a0.y, wda[1], s0); s1 = sdot4_i8x4(a0.y, wdb[1], s1);
            s0 = sdot4_i8x4(a0.z, wda[2], s0); s1 = sdot4_i8x4(a0.z, wdb[2], s1);
            s0 = sdot4_i8x4(a0.w, wda[3], s0); s1 = sdot4_i8x4(a0.w, wdb[3], s1);
            s0 = sdot4_i8x4(a1.x, wda[4], s0); s1 = sdot4_i8x4(a1.x, wdb[4], s1);
            s0 = sdot4_i8x4(a1.y, wda[5], s0); s1 = sdot4_i8x4(a1.y, wdb[5], s1);
            s0 = sdot4_i8x4(a1.z, wda[6], s0); s1 = sdot4_i8x4(a1.z, wdb[6], s1);
            s0 = sdot4_i8x4(a1.w, wda[7], s0); s1 = sdot4_i8x4(a1.w, wdb[7], s1);

            if constexpr (MT == 8u) {
                acc0[m] = acc0[m] + ((float)s0 * sa) * sb0;
                acc1[m] = acc1[m] + ((float)s1 * sa) * sb1;
            } else {
                acc0[m] = fmaf((float)s0, sa * sb0, acc0[m]);
                acc1[m] = fmaf((float)s1, sa * sb1, acc1[m]);
            }
        }
    }

#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) {
        float v0 = acc0[m];
        v0 = v0 + v20_xor_lane<1>(v0);
        v0 = v0 + v20_xor_lane<2>(v0);
        float v1 = acc1[m];
        v1 = v1 + v20_xor_lane<1>(v1);
        v1 = v1 + v20_xor_lane<2>(v1);
        if (kl == 0u) {
            s_red[kw][r * MT + m]          = v0;
            s_red[kw][(16u + r) * MT + m]  = v1;
        }
    }
    __syncthreads();

    if (tid < 32u * MT) {
        const uint32_t q  = tid / MT;
        const uint32_t m  = tid - q * MT;
        const uint32_t out_n = rt0 * 16u + q;
        if (m < M && out_n < N) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) v = v + s_red[w][tid];
            Y[(size_t)m * y_ld + out_n] = f32_to_bf16(v);
        }
    }
}

/* Wave-private LDS-cached A + register-streaming 2-tile/wave64 (32-row) decode for kSigned i3 (M = 5..8):
 *   - Solves BOTH bottlenecks of M=5..8 on MI60:
 *     (1) Caches A[MT, 128] + AS[MT] ONCE per 32 N-rows in 4.7 KiB wave-private LDS (zero L1 thrashing!).
 *     (2) Unpacks W directly in registers (zero sB LDS round-trip, zero __syncthreads inside K-loop!).
 *   - ds_read_b128 from sA[kw][m][kl*8] is 100% broadcast across 16 rows with 0 bank conflicts.
 *   - ~64 VGPRs, 4.7 KiB LDS -> V20_WAVES(3), 0 VGPR spills. */
template <uint32_t MT, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(256) V20_WAVES(3) void iqr_s3_decode_nr2_sa_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t N, uint32_t nkb,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(MT == 8u || MT == 16u, "MT must be 8 or 16");
    const uint32_t m_base = (uint32_t)blockIdx.y * MT;
    if (m_base >= M) return;
    const uint32_t m_rem = (M - m_base < MT) ? (M - m_base) : MT;
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }
    union Shared {
        struct {
            __align__(16) uint32_t sA[4][MT][36];
            __align__(16) float    sSA[4][MT];
        } k;
        float sRed[4][32u * MT];
    };
    __shared__ Shared smem;

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t lane  = tid & (kWave - 1u);
    const uint32_t kw    = tid >> 6;          /* 0..3: K-stride wave */
    const uint32_t r     = lane >> 2;         /* 0..15: row within 16-row tile */
    const uint32_t kl    = lane & 3u;         /* 0..3 : 32-col chunk within 128-K group */
    const uint32_t rt0   = (uint32_t)blockIdx.x * 2u;
    const uint32_t rt1   = rt0 + 1u;
    const bool ok0       = (rt0 * 16u < N);
    const bool ok1       = (rt1 * 16u < N);

    float acc0[MT], acc1[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    uint32_t w0a = 0u, w1a = 0u, w2a = 0u;
    uint32_t w0b = 0u, w1b = 0u, w2b = 0u;
    uint16_t s0p = 0u, s1p = 0u;
    if (kw < nkb) {
        if (ok0) {
            const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt0 * nkb + kw) * 768u);
            w0a = __builtin_nontemporal_load(t0 +   0u + lane);
            w1a = __builtin_nontemporal_load(t0 +  64u + lane);
            w2a = __builtin_nontemporal_load(t0 + 128u + lane);
            if constexpr (MT <= 8u) s0p = (uint16_t)ldg_u16(S + ((size_t)rt0 * nkb + kw) * 16u + r);
        }
        if (ok1) {
            const uint32_t* t1 = (const uint32_t*)(W + ((size_t)rt1 * nkb + kw) * 768u);
            w0b = __builtin_nontemporal_load(t1 +   0u + lane);
            w1b = __builtin_nontemporal_load(t1 +  64u + lane);
            w2b = __builtin_nontemporal_load(t1 + 128u + lane);
            if constexpr (MT <= 8u) s1p = (uint16_t)ldg_u16(S + ((size_t)rt1 * nkb + kw) * 16u + r);
        }
    }

    for (uint32_t kb = kw; kb < nkb; kb += 4u) {
        const uint32_t cw0a = w0a, cw1a = w1a, cw2a = w2a;
        const uint32_t cw0b = w0b, cw1b = w1b, cw2b = w2b;
        const uint16_t cs0  = s0p, cs1  = s1p;
        const uint32_t kbn = kb + 4u;

        /* 1. Stage current-kb A into wave-private LDS FIRST (before next-kb HBM2 prefetch!). */
        if (r < MT) {
            const uint32_t mr = m_base + ((r < m_rem) ? r : (m_rem - 1u));
            const int8_t* ap  = A + (size_t)mr * a_ld + (size_t)kb * kBlock + (size_t)kl * 32u;
            const v20_u32x4 a0 = load_i8x16<A_ALIGN16, false>(ap);
            const v20_u32x4 a1 = load_i8x16<A_ALIGN16, false>(ap + 16);
            *(v20_u32x4*)(&smem.k.sA[kw][r][kl * 8u + 0u]) = a0;
            *(v20_u32x4*)(&smem.k.sA[kw][r][kl * 8u + 4u]) = a1;
            if (kl == 0u) smem.k.sSA[kw][r] = ldg_f32(AS + (size_t)mr * sa_ld + kb);
        }

        const float sb0 = ok0 ? bf16_to_f32((MT <= 8u) ? cs0 : (uint16_t)ldg_u16(S + ((size_t)rt0 * nkb + kb) * 16u + r)) : 0.0f;
        const float sb1 = ok1 ? bf16_to_f32((MT <= 8u) ? cs1 : (uint16_t)ldg_u16(S + ((size_t)rt1 * nkb + kb) * 16u + r)) : 0.0f;

        uint32_t wda[8], wdb[8];
        if constexpr (IS_TABLE) {
            uint32_t vlo = tbl_lo;
            asm volatile("" : "+v"(vlo));
            unpack_i3x32_packed<true>(cw0a, cw1a, cw2a, wda, vlo, tbl_hi);
            unpack_i3x32_packed<true>(cw0b, cw1b, cw2b, wdb, vlo, tbl_hi);
        } else {
            unpack_i3x32_packed<false>(cw0a, cw1a, cw2a, wda, 0u, 0u);
            unpack_i3x32_packed<false>(cw0b, cw1b, cw2b, wdb, 0u, 0u);
        }

        /* Wave64 lockstep barrier (orders sA writes before sA reads). */
        __builtin_amdgcn_wave_barrier();

        /* 2. Issue next-kb W + S prefetch RIGHT BEFORE sdot4 loop -> 0 vmcnt stalls during MACs! */
        if (kbn < nkb) {
            if (ok0) {
                const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt0 * nkb + kbn) * 768u);
                w0a = __builtin_nontemporal_load(t0 +   0u + lane);
                w1a = __builtin_nontemporal_load(t0 +  64u + lane);
                w2a = __builtin_nontemporal_load(t0 + 128u + lane);
                if constexpr (MT <= 8u) s0p = (uint16_t)ldg_u16(S + ((size_t)rt0 * nkb + kbn) * 16u + r);
            }
            if (ok1) {
                const uint32_t* t1 = (const uint32_t*)(W + ((size_t)rt1 * nkb + kbn) * 768u);
                w0b = __builtin_nontemporal_load(t1 +   0u + lane);
                w1b = __builtin_nontemporal_load(t1 +  64u + lane);
                w2b = __builtin_nontemporal_load(t1 + 128u + lane);
                if constexpr (MT <= 8u) s1p = (uint16_t)ldg_u16(S + ((size_t)rt1 * nkb + kbn) * 16u + r);
            }
        }

        if constexpr (MT <= 8u) {
            v20_u32x4 a0 = *(const v20_u32x4*)(&smem.k.sA[kw][0][kl * 8u + 0u]);
            v20_u32x4 a1 = *(const v20_u32x4*)(&smem.k.sA[kw][0][kl * 8u + 4u]);
            float sa = smem.k.sSA[kw][0];
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
                v20_u32x4 a0n, a1n;
                float san = 0.0f;
                if (m + 1u < MT) {
                    a0n = *(const v20_u32x4*)(&smem.k.sA[kw][m + 1u][kl * 8u + 0u]);
                    a1n = *(const v20_u32x4*)(&smem.k.sA[kw][m + 1u][kl * 8u + 4u]);
                    san = smem.k.sSA[kw][m + 1u];
                }
                int32_t s0 = 0, s1 = 0;
                s0 = sdot4_i8x4(a0.x, wda[0], s0); s1 = sdot4_i8x4(a0.x, wdb[0], s1);
                s0 = sdot4_i8x4(a0.y, wda[1], s0); s1 = sdot4_i8x4(a0.y, wdb[1], s1);
                s0 = sdot4_i8x4(a0.z, wda[2], s0); s1 = sdot4_i8x4(a0.z, wdb[2], s1);
                s0 = sdot4_i8x4(a0.w, wda[3], s0); s1 = sdot4_i8x4(a0.w, wdb[3], s1);
                s0 = sdot4_i8x4(a1.x, wda[4], s0); s1 = sdot4_i8x4(a1.x, wdb[4], s1);
                s0 = sdot4_i8x4(a1.y, wda[5], s0); s1 = sdot4_i8x4(a1.y, wdb[5], s1);
                s0 = sdot4_i8x4(a1.z, wda[6], s0); s1 = sdot4_i8x4(a1.z, wdb[6], s1);
                s0 = sdot4_i8x4(a1.w, wda[7], s0); s1 = sdot4_i8x4(a1.w, wdb[7], s1);
                acc0[m] = fmaf((float)s0, sa * sb0, acc0[m]);
                acc1[m] = fmaf((float)s1, sa * sb1, acc1[m]);
                if (m + 1u < MT) { a0 = a0n; a1 = a1n; sa = san; }
            }
        } else {
#pragma unroll
            for (uint32_t m = 0; m < MT; ++m) {
                const v20_u32x4 a0 = *(const v20_u32x4*)(&smem.k.sA[kw][m][kl * 8u + 0u]);
                int32_t s0 = 0, s1 = 0;
                s0 = sdot4_i8x4(a0.x, wda[0], s0); s1 = sdot4_i8x4(a0.x, wdb[0], s1);
                s0 = sdot4_i8x4(a0.y, wda[1], s0); s1 = sdot4_i8x4(a0.y, wdb[1], s1);
                s0 = sdot4_i8x4(a0.z, wda[2], s0); s1 = sdot4_i8x4(a0.z, wdb[2], s1);
                s0 = sdot4_i8x4(a0.w, wda[3], s0); s1 = sdot4_i8x4(a0.w, wdb[3], s1);
                const v20_u32x4 a1 = *(const v20_u32x4*)(&smem.k.sA[kw][m][kl * 8u + 4u]);
                const float sa = smem.k.sSA[kw][m];
                s0 = sdot4_i8x4(a1.x, wda[4], s0); s1 = sdot4_i8x4(a1.x, wdb[4], s1);
                s0 = sdot4_i8x4(a1.y, wda[5], s0); s1 = sdot4_i8x4(a1.y, wdb[5], s1);
                s0 = sdot4_i8x4(a1.z, wda[6], s0); s1 = sdot4_i8x4(a1.z, wdb[6], s1);
                s0 = sdot4_i8x4(a1.w, wda[7], s0); s1 = sdot4_i8x4(a1.w, wdb[7], s1);
                acc0[m] = fmaf((float)s0, sa * sb0, acc0[m]);
                acc1[m] = fmaf((float)s1, sa * sb1, acc1[m]);
            }
        }
        __builtin_amdgcn_wave_barrier();
    }

    __syncthreads();
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) {
        float v0 = acc0[m];
        v0 = v0 + v20_xor_lane<1>(v0);
        v0 = v0 + v20_xor_lane<2>(v0);
        float v1 = acc1[m];
        v1 = v1 + v20_xor_lane<1>(v1);
        v1 = v1 + v20_xor_lane<2>(v1);
        if (kl == 0u) {
            smem.sRed[kw][r * MT + m]          = v0;
            smem.sRed[kw][(16u + r) * MT + m]  = v1;
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 32u * MT; idx += 256u) {
        const uint32_t q  = idx / MT;
        const uint32_t m  = idx - q * MT;
        const uint32_t out_n = rt0 * 16u + q;
        if (m < m_rem && out_n < N) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) v = v + smem.sRed[w][idx];
            Y[(size_t)(m_base + m) * y_ld + out_n] = f32_to_bf16(v);
        }
    }
}

/* Multi-wave K-strided zero-loop-barrier tiled kernel for kSigned i3 (5 <= M <= 16):
 * Operates directly on 16x128 Tile-SOA weights (768 B/tile), KC=128 (full scale group per step),
 * zero __syncthreads inside the K loop, 1-step software prefetch of (A, W, scales) overlapped
 * with sdot4 compute, and one final LDS reduction across KW waves.
 *   - TN=16, KW=4: 17.4 KiB LDS (3 blk/CU = 12 waves/CU), V20_WAVES(4), fills 60 CUs at N=512.
 *   - TN=32, KW=4: 26.1 KiB LDS (2 blk/CU = 8 waves/CU),  V20_WAVES(2), half the A traffic. */
constexpr uint32_t kS3M16Pad = 34u; /* 32 dwords + 2 pad: 8B-aligned, 0-conflict ds_read_b64 */

template <uint32_t TM, uint32_t TN, uint32_t KW, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(KW * kWave) V20_WAVES((TM == 8u && TN == 16u) ? 4 : (TN == 16u ? 3 : 2)) void iqr_s3_m16_kw_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t N, uint32_t nkb,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(TM == 8u || TM == 16u, "TM must be 8 or 16");
    static_assert(TN == 16u || TN == 32u, "TN must be 16 or 32");
    static_assert(KW == 2u || KW == 4u, "KW must be 2 or 4");
    constexpr uint32_t MI = TM / 4u;
    constexpr uint32_t NJ = TN / 16u;
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }

    union Shared {
        struct {
            uint32_t sA[KW][TM][kS3M16Pad];
            uint32_t sB[KW][TN][kS3M16Pad];
        } k;
        float sRed[KW][TM][TN];
    };
    __shared__ __align__(8) Shared smem;

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t wave  = tid >> 6;
    const uint32_t lane  = tid & (kWave - 1u);
    const uint32_t tr    = lane >> 4;          /* 0..3 */
    const uint32_t tc    = lane & 15u;         /* 0..15 */
    const uint32_t br    = lane >> 2;          /* 0..15: row within tile & A row */
    const uint32_t kl    = lane & 3u;          /* 0..3 : 32-col chunk within 128-K group */
    const uint32_t m0    = (uint32_t)blockIdx.y * TM;
    const uint32_t n0    = (uint32_t)blockIdx.x * TN;
    const uint32_t rt0   = n0 >> 4;
    const bool a_in      = (br < TM);
    const bool a_ok      = a_in && (m0 + br < M);
    const int8_t* a_row_p = A + (size_t)(m0 + br) * a_ld + (size_t)kl * 32u;

    float acc[MI][NJ];
    int32_t sub[MI][NJ];
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < NJ; ++j) { acc[i][j] = 0.0f; sub[i][j] = 0; }
    }

    v20_u32x4 a0_cur{ 0u, 0u, 0u, 0u }, a1_cur{ 0u, 0u, 0u, 0u };
    uint32_t w0_cur[NJ], w1_cur[NJ], w2_cur[NJ];
#pragma unroll
    for (uint32_t j = 0; j < NJ; ++j) { w0_cur[j] = 0u; w1_cur[j] = 0u; w2_cur[j] = 0u; }

    if (wave < nkb) {
        if (a_ok) {
            const int8_t* ap = a_row_p + (size_t)wave * kBlock;
            a0_cur = load_i8x16<A_ALIGN16, false>(ap);
            a1_cur = load_i8x16<A_ALIGN16, false>(ap + 16);
        }
#pragma unroll
        for (uint32_t j = 0; j < NJ; ++j) {
            if (n0 + j * 16u < N) {
                const uint32_t* t0 = (const uint32_t*)(W + ((size_t)(rt0 + j) * nkb + wave) * 768u);
                w0_cur[j] = __builtin_nontemporal_load(t0 +   0u + lane);
                w1_cur[j] = __builtin_nontemporal_load(t0 +  64u + lane);
                w2_cur[j] = __builtin_nontemporal_load(t0 + 128u + lane);
            }
        }
    }

    for (uint32_t kb = wave; kb < nkb; kb += KW) {
        const uint32_t kbn = kb + KW;
        if (a_in) {
            *(v20_u32x2*)(&smem.k.sA[wave][br][kl * 8u + 0u]) = v20_u32x2{ a0_cur.x, a0_cur.y };
            *(v20_u32x2*)(&smem.k.sA[wave][br][kl * 8u + 2u]) = v20_u32x2{ a0_cur.z, a0_cur.w };
            *(v20_u32x2*)(&smem.k.sA[wave][br][kl * 8u + 4u]) = v20_u32x2{ a1_cur.x, a1_cur.y };
            *(v20_u32x2*)(&smem.k.sA[wave][br][kl * 8u + 6u]) = v20_u32x2{ a1_cur.z, a1_cur.w };
        }
#pragma unroll
        for (uint32_t j = 0; j < NJ; ++j) {
            uint32_t wd[8];
            unpack_i3x32_packed<IS_TABLE>(w0_cur[j], w1_cur[j], w2_cur[j], wd, tbl_lo, tbl_hi);
            *(v20_u32x2*)(&smem.k.sB[wave][j * 16u + br][kl * 8u + 0u]) = v20_u32x2{ wd[0], wd[1] };
            *(v20_u32x2*)(&smem.k.sB[wave][j * 16u + br][kl * 8u + 2u]) = v20_u32x2{ wd[2], wd[3] };
            *(v20_u32x2*)(&smem.k.sB[wave][j * 16u + br][kl * 8u + 4u]) = v20_u32x2{ wd[4], wd[5] };
            *(v20_u32x2*)(&smem.k.sB[wave][j * 16u + br][kl * 8u + 6u]) = v20_u32x2{ wd[6], wd[7] };
        }

        /* Prefetch next group (kb + KW) + scales for kb while waiting/computing */
        if (kbn < nkb) {
            if (a_ok) {
                const int8_t* ap = a_row_p + (size_t)kbn * kBlock;
                a0_cur = load_i8x16<A_ALIGN16, false>(ap);
                a1_cur = load_i8x16<A_ALIGN16, false>(ap + 16);
            }
#pragma unroll
            for (uint32_t j = 0; j < NJ; ++j) {
                if (n0 + j * 16u < N) {
                    const uint32_t* tn = (const uint32_t*)(W + ((size_t)(rt0 + j) * nkb + kbn) * 768u);
                    w0_cur[j] = __builtin_nontemporal_load(tn +   0u + lane);
                    w1_cur[j] = __builtin_nontemporal_load(tn +  64u + lane);
                    w2_cur[j] = __builtin_nontemporal_load(tn + 128u + lane);
                }
            }
        }
        float sa[MI], sb[NJ];
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const uint32_t m = m0 + tr + i * 4u;
            sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld + kb) : 0.0f;
        }
#pragma unroll
        for (uint32_t j = 0; j < NJ; ++j) {
            sb[j] = (n0 + j * 16u + tc < N)
                ? bf16_to_f32((uint16_t)ldg_u16(S + ((size_t)(rt0 + j) * nkb + kb) * 16u + tc))
                : 0.0f;
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll 1
        for (uint32_t kc = 0; kc < 32u; kc += 2u) {
            v20_u32x2 bf[NJ];
#pragma unroll
            for (uint32_t j = 0; j < NJ; ++j)
                bf[j] = *(const v20_u32x2*)(&smem.k.sB[wave][tc + j * 16u][kc]);
#pragma unroll
            for (uint32_t i = 0; i < MI; ++i) {
                const v20_u32x2 af = *(const v20_u32x2*)(&smem.k.sA[wave][tr + i * 4u][kc]);
#pragma unroll
                for (uint32_t j = 0; j < NJ; ++j) {
                    sub[i][j] = sdot4_i8x4(af.x, bf[j].x, sub[i][j]);
                    sub[i][j] = sdot4_i8x4(af.y, bf[j].y, sub[i][j]);
                }
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
            for (uint32_t j = 0; j < NJ; ++j) {
                acc[i][j] = acc[i][j] + ((float)sub[i][j] * sa[i]) * sb[j];
                sub[i][j] = 0;
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < NJ; ++j) {
            smem.sRed[wave][tr + i * 4u][tc + j * 16u] = acc[i][j];
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < TM * TN; idx += KW * kWave) {
        const uint32_t ml = idx / TN;
        const uint32_t nl = idx - ml * TN;
        const uint32_t m  = m0 + ml;
        const uint32_t n  = n0 + nl;
        if (m < M && n < N) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) v = v + smem.sRed[w][ml][nl];
            Y[(size_t)m * y_ld + n] = f32_to_bf16(v);
        }
    }
}

/* Tiled kernel for kSigned i3 (M >= 9): TM in {16, 32, 64}, TN=64, KC=128.
 *   - FULL-PREF: prefetches W + A + AS + raw uint16_t S AFTER __syncthreads() (deferred bf16->f32
 *     at commit time eliminates vmcnt(0) barrier stalls inside the prefetch block).
 *   - Cooperative LDS scales (sSA[TM], sSB[64]) + pointer-increment addressing cut VGPRs to
 *     <= 62 (V20_WAVES(4), Occupancy=4, 0 spills!) for TM in {16, 32} (27.0 TOPS at M=32) and
 *     102 (V20_WAVES(2), Occupancy=2, 0 spills!) with 4x4 quarter-tile for TM=64 (29.0 TOPS). */
template <uint32_t TM, bool A_ALIGN16, bool B_NT, bool IS_TABLE = false>
__global__ __launch_bounds__(kIqrTileThreads) V20_WAVES((TM == 16u) ? 4 : ((TM <= 48u) ? 3 : 2)) void iqr_s3_tiled_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, uint32_t M, uint32_t N, uint32_t nkb,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(TM == 16u || TM == 32u || TM == 48u || TM == 64u, "TM must be 16, 32, 48, or 64");
    constexpr uint32_t MI = TM / 16u;
    constexpr uint32_t kS3Pad16 = 36u;
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }

    __shared__ __align__(16) uint32_t sA[TM][kS3Pad16];
    __shared__ __align__(16) uint32_t sB[kIqrTN][kS3Pad16];
    __shared__ float sSA[TM];
    __shared__ float sSB[kIqrTN];

    const uint32_t tid        = (uint32_t)threadIdx.x;
    const uint32_t wave       = tid >> 6;
    const uint32_t lane       = tid & (kWave - 1u);
    uint32_t tr, tc;
    if constexpr (TM == 64u) {
        const uint32_t q  = lane >> 4;
        const uint32_t ql = lane & 15u;
        tr = (wave & 1u) * 8u + (q & 1u) * 4u + (ql >> 2);
        tc = (wave >> 1) * 8u + (q >> 1) * 4u + (ql & 3u);
    } else {
        tr = tid >> 4;
        tc = tid & 15u;
    }
    const uint32_t br         = lane >> 2;
    const uint32_t kl         = lane & 3u;
    const uint32_t a_row_base = tid >> 3;
    const uint32_t a_stp      = tid & 7u;

    const uint32_t m0        = (uint32_t)blockIdx.y * TM;
    const uint32_t n0        = (uint32_t)blockIdx.x * kIqrTN;
    const uint32_t rt        = (n0 / 16u) + wave;
    const bool     tile_live = (rt * 16u < N);

    float acc[MI][4];
    int32_t sub_i[MI][4];
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) { acc[i][j] = 0.0f; sub_i[i][j] = 0; }
    }

    const uint32_t* wp  = (const uint32_t*)(W + ((size_t)rt * nkb) * 768u) + lane;
    const bool a0_ok    = (a_row_base < TM) && (m0 + a_row_base < M);
    const int8_t* ap0   = A + (size_t)(a0_ok ? (m0 + a_row_base) : 0u) * a_ld + (size_t)a_stp * 16u;
    const bool a1_ok    = (TM > 32u) && (a_row_base + 32u < TM) && (m0 + a_row_base + 32u < M);
    const int8_t* ap1   = A + (size_t)(a1_ok ? (m0 + a_row_base + 32u) : 0u) * a_ld + (size_t)a_stp * 16u;
    const bool is_sa    = (tid < TM);
    const bool is_sb    = (tid >= TM && tid < TM + kIqrTN);
    const bool sa_ok    = is_sa && (m0 + tid < M);
    const uint32_t sb_c = is_sb ? (n0 + (tid - TM)) : 0u;
    const bool sb_ok    = is_sb && (sb_c < N);
    /* Unified scale pointer (1 VGPR pair + 1 raw VGPR instead of 2 pairs + 2 regs -> 0 spills at W4!) */
    const uintptr_t sc_ptr0 = is_sa
        ? (uintptr_t)(AS + (size_t)(sa_ok ? (m0 + tid) : 0u) * sa_ld)
        : (uintptr_t)(S + ((size_t)(sb_ok ? (sb_c / 16u) : 0u) * nkb) * 16u + (sb_ok ? (sb_c & 15u) : 0u));
    const uintptr_t sc_step = is_sa ? sizeof(float) : (16u * sizeof(uint16_t));
    uintptr_t sc_ptr = sc_ptr0;

    uint32_t w0_cur = 0u, w1_cur = 0u, w2_cur = 0u;
    v20_u32x4 ac0{ 0u, 0u, 0u, 0u };
    v20_u32x4 ac1{ 0u, 0u, 0u, 0u };
    uint32_t sc_raw = 0u;

    if (nkb > 0u) {
        if (tile_live) {
            w0_cur = B_NT ? __builtin_nontemporal_load(wp +   0u) : ldg_u32(wp +   0u);
            w1_cur = B_NT ? __builtin_nontemporal_load(wp +  64u) : ldg_u32(wp +  64u);
            w2_cur = B_NT ? __builtin_nontemporal_load(wp + 128u) : ldg_u32(wp + 128u);
        }
        if (a0_ok) ac0 = load_i8x16<A_ALIGN16, false>(ap0);
        if constexpr (TM > 32u) { if (a1_ok) ac1 = load_i8x16<A_ALIGN16, false>(ap1); }
        if (sa_ok)      sc_raw = ldg_u32((const uint32_t*)sc_ptr);
        else if (sb_ok) sc_raw = (uint32_t)(uint16_t)ldg_u16((const uint16_t*)sc_ptr);
    }

    for (uint32_t kb = 0; kb < nkb; ++kb) {
        if (a_row_base < TM) *(v20_u32x4*)(&sA[a_row_base][a_stp * 4u]) = ac0;
        if constexpr (TM > 32u) { if (a_row_base + 32u < TM) *(v20_u32x4*)(&sA[a_row_base + 32u][a_stp * 4u]) = ac1; }
        if (is_sa)      sSA[tid] = __uint_as_float(sc_raw);
        else if (is_sb) sSB[tid - TM] = bf16_to_f32((uint16_t)sc_raw);
        if (tile_live) {
            uint32_t wd[8];
            unpack_i3x32_packed<IS_TABLE>(w0_cur, w1_cur, w2_cur, wd, tbl_lo, tbl_hi);
            *(v20_u32x4*)(&sB[wave * 16u + br][kl * 8u + 0u]) = v20_u32x4{ wd[0], wd[1], wd[2], wd[3] };
            *(v20_u32x4*)(&sB[wave * 16u + br][kl * 8u + 4u]) = v20_u32x4{ wd[4], wd[5], wd[6], wd[7] };
        } else {
            *(v20_u32x4*)(&sB[wave * 16u + br][kl * 8u + 0u]) = v20_u32x4{ 0u, 0u, 0u, 0u };
            *(v20_u32x4*)(&sB[wave * 16u + br][kl * 8u + 4u]) = v20_u32x4{ 0u, 0u, 0u, 0u };
        }
        __syncthreads();

        if (kb + 1u < nkb) {
            wp  += 192u;
            ap0 += kBlock;
            if constexpr (TM > 32u) ap1 += kBlock;
            sc_ptr += sc_step;
            if (tile_live) {
                w0_cur = B_NT ? __builtin_nontemporal_load(wp +   0u) : ldg_u32(wp +   0u);
                w1_cur = B_NT ? __builtin_nontemporal_load(wp +  64u) : ldg_u32(wp +  64u);
                w2_cur = B_NT ? __builtin_nontemporal_load(wp + 128u) : ldg_u32(wp + 128u);
            }
            if (a0_ok) ac0 = load_i8x16<A_ALIGN16, false>(ap0);
            if constexpr (TM > 32u) { if (a1_ok) ac1 = load_i8x16<A_ALIGN16, false>(ap1); }
            if (sa_ok)      sc_raw = ldg_u32((const uint32_t*)sc_ptr);
            else if (sb_ok) sc_raw = (uint32_t)(uint16_t)ldg_u16((const uint16_t*)sc_ptr);
        }

        if constexpr (TM == 32u) {
#pragma unroll 1
            for (uint32_t kc = 0; kc < 32u; kc += 4u) {
#pragma unroll
                for (uint32_t j0 = 0; j0 < 4u; j0 += 2u) {
                    const v20_u32x4 b0 = *(const v20_u32x4*)(&sB[tc + (j0 + 0u) * 16u][kc]);
                    const v20_u32x4 b1 = *(const v20_u32x4*)(&sB[tc + (j0 + 1u) * 16u][kc]);
#pragma unroll
                    for (uint32_t i = 0; i < 2u; ++i) {
                        const v20_u32x4 af = *(const v20_u32x4*)(&sA[tr + i * 16u][kc]);
                        sub_i[i][j0 + 0u] = sdot4_i8x4(af.x, b0.x, sub_i[i][j0 + 0u]);
                        sub_i[i][j0 + 0u] = sdot4_i8x4(af.y, b0.y, sub_i[i][j0 + 0u]);
                        sub_i[i][j0 + 0u] = sdot4_i8x4(af.z, b0.z, sub_i[i][j0 + 0u]);
                        sub_i[i][j0 + 0u] = sdot4_i8x4(af.w, b0.w, sub_i[i][j0 + 0u]);
                        sub_i[i][j0 + 1u] = sdot4_i8x4(af.x, b1.x, sub_i[i][j0 + 1u]);
                        sub_i[i][j0 + 1u] = sdot4_i8x4(af.y, b1.y, sub_i[i][j0 + 1u]);
                        sub_i[i][j0 + 1u] = sdot4_i8x4(af.z, b1.z, sub_i[i][j0 + 1u]);
                        sub_i[i][j0 + 1u] = sdot4_i8x4(af.w, b1.w, sub_i[i][j0 + 1u]);
                    }
                }
            }
        } else {
#pragma unroll 1
            for (uint32_t kc = 0; kc < 32u; kc += 4u) {
                v20_u32x4 bf[4];
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) bf[j] = *(const v20_u32x4*)(&sB[tc + j * 16u][kc]);
#pragma unroll
                for (uint32_t i = 0; i < MI; ++i) {
                    const v20_u32x4 af = *(const v20_u32x4*)(&sA[tr + i * 16u][kc]);
#pragma unroll
                    for (uint32_t j = 0; j < 4u; ++j) {
                        sub_i[i][j] = sdot4_i8x4(af.x, bf[j].x, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.y, bf[j].y, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.z, bf[j].z, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.w, bf[j].w, sub_i[i][j]);
                    }
                }
            }
        }

#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const float sai = sSA[tr + i * 16u];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                acc[i][j]   = __builtin_fmaf((float)sub_i[i][j], sai * sSB[tc + j * 16u], acc[i][j]);
                sub_i[i][j] = 0;
            }
        }
        if (kb + 1u < nkb) __syncthreads();
    }

#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
        const uint32_t m = m0 + tr + i * 16u;
        if (m >= M) continue;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t n = n0 + tc + j * 16u;
            if (n < N) Y[(size_t)m * y_ld + n] = f32_to_bf16(acc[i][j]);
        }
    }
}

/* Per-(device, stream, Y) split-K workspace pool (AQL-recording safe: allocated & zeroed once
 * off-stream, keyed by Y so unordered concurrent dispatches to distinct Y never collide). */
struct IqrSplitKKey {
    int         dev;
    hipStream_t stream;
    const void* out;
    bool operator<(const IqrSplitKKey& o) const {
        if (dev != o.dev) return dev < o.dev;
        if (stream != o.stream) return stream < o.stream;
        return out < o.out;
    }
};
struct IqrSplitKWs {
    float*    partials = nullptr;
    uint32_t* counters = nullptr;
    size_t    part_cap = 0;
    size_t    ctr_cap  = 0;
};
static bool get_iqr_splitk_ws(hipStream_t stream, const void* out, size_t need_floats,
                              size_t need_ctrs, float** out_partials, uint32_t** out_counters) {
    static std::mutex mu;
    static std::map<IqrSplitKKey, IqrSplitKWs> pool;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void)hipGetLastError(); return false; }
    const IqrSplitKKey key{ dev, stream, out };

    {
        std::lock_guard<std::mutex> lk(mu);
        auto it = pool.find(key);
        if (it != pool.end() && it->second.part_cap >= need_floats && it->second.ctr_cap >= need_ctrs) {
            *out_partials = it->second.partials;
            *out_counters = it->second.counters;
            return true;
        }
    }

    const size_t alloc_floats = (need_floats > (size_t)4 * 64 * 34816) ? need_floats : (size_t)4 * 64 * 34816;
    const size_t alloc_ctrs   = (need_ctrs > 4096u) ? need_ctrs : 4096u;
    float*    p_part = nullptr;
    uint32_t* p_ctr  = nullptr;
    if (hipMalloc((void**)&p_part, alloc_floats * sizeof(float)) != hipSuccess || !p_part) {
        (void)hipGetLastError();
        return false;
    }
    if (hipMalloc((void**)&p_ctr, alloc_ctrs * sizeof(uint32_t)) != hipSuccess || !p_ctr) {
        (void)hipFree(p_part);
        (void)hipGetLastError();
        return false;
    }
    /* Zero counters synchronously off the compute stream: issuing hipMemsetAsync on `stream`
     * during first-time lazy allocation would record a one-time memset packet into an AQL pass
     * capture and fail replay verification on the next step. */
    if (hipMemset(p_ctr, 0, alloc_ctrs * sizeof(uint32_t)) != hipSuccess) {
        (void)hipFree(p_part);
        (void)hipFree(p_ctr);
        (void)hipGetLastError();
        return false;
    }

    std::lock_guard<std::mutex> lk(mu);
    auto& ws = pool[key];
    if (ws.part_cap >= need_floats && ws.ctr_cap >= need_ctrs) {
        (void)hipFree(p_part);
        (void)hipFree(p_ctr);
    } else {
        /* Never free an old buffer synchronously if a recorded graph might hold it; swap in larger. */
        ws.partials = p_part;
        ws.counters = p_ctr;
        ws.part_cap = alloc_floats;
        ws.ctr_cap  = alloc_ctrs;
    }
    *out_partials = ws.partials;
    *out_counters = ws.counters;
    return true;
}

/* Fused Split-K TM in {16, 32, 64}, TN=64 kSigned i3 GEMM:
 *   - FULL-PREF + LDS scales + deferred sb_raw + pointer-increment (V20_WAVES(4) for TM<=32,
 *     V20_WAVES(2) + 4x4 quarter-tile for TM=64, 0 VGPR spills).
 *   - Last arriving split-K WG reduces partials in fixed s=0..split_k-1 order (bit-deterministic)
 *     via coherent L2 volatile reads (GLC on gfx906) and resets its counter to 0. */
template <uint32_t TM, bool A_ALIGN16, bool B_NT, bool IS_TABLE = false>
__global__ __launch_bounds__(kIqrTileThreads) V20_WAVES((TM <= 32u) ? 4 : ((TM == 48u) ? 3 : 2)) void iqr_s3_tiled_splitk_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, float* __restrict__ partials, uint32_t* __restrict__ counters,
    uint32_t M, uint32_t N, uint32_t nkb, uint32_t split_k,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(TM == 16u || TM == 32u || TM == 48u || TM == 64u, "TM must be 16, 32, 48, or 64");
    constexpr uint32_t TN = 64u;
    constexpr uint32_t MI = TM / 16u;
    constexpr uint32_t kS3Pad16 = 36u;
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }

    __shared__ __align__(16) uint32_t sA[TM][kS3Pad16];
    __shared__ __align__(16) uint32_t sB[TN][kS3Pad16];
    __shared__ float sSA[TM];
    __shared__ float sSB[TN];
    __shared__ uint32_t s_arr;

    const uint32_t tid        = (uint32_t)threadIdx.x;
    const uint32_t wave       = tid >> 6;
    const uint32_t lane       = tid & (kWave - 1u);
    uint32_t tr, tc;
    if constexpr (TM == 64u) {
        const uint32_t q  = lane >> 4;
        const uint32_t ql = lane & 15u;
        tr = (wave & 1u) * 8u + (q & 1u) * 4u + (ql >> 2);
        tc = (wave >> 1) * 8u + (q >> 1) * 4u + (ql & 3u);
    } else {
        tr = tid >> 4;
        tc = tid & 15u;
    }
    const uint32_t br         = lane >> 2;
    const uint32_t kl         = lane & 3u;
    const uint32_t a_row_base = tid >> 3;
    const uint32_t a_stp      = tid & 7u;

    const uint32_t bx        = (uint32_t)blockIdx.x;
    const uint32_t by        = (uint32_t)blockIdx.y;
    const uint32_t bz        = (uint32_t)blockIdx.z;
    const uint32_t m0        = by * TM;
    const uint32_t n0        = bx * TN;
    const uint32_t rt        = (n0 / 16u) + wave;
    const bool     tile_live = (rt * 16u < N);

    const uint32_t kb_begin = (nkb * bz) / split_k;
    const uint32_t kb_end   = (nkb * (bz + 1u)) / split_k;

    float acc[MI][4];
    int32_t sub_i[MI][4];
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) { acc[i][j] = 0.0f; sub_i[i][j] = 0; }
    }

    const uint32_t* wp  = (const uint32_t*)(W + ((size_t)rt * nkb + kb_begin) * 768u) + lane;
    const bool a0_ok    = (a_row_base < TM) && (m0 + a_row_base < M);
    const int8_t* ap0   = A + (size_t)(a0_ok ? (m0 + a_row_base) : 0u) * a_ld + (size_t)kb_begin * kBlock + (size_t)a_stp * 16u;
    const bool a1_ok    = (TM > 32u) && (a_row_base + 32u < TM) && (m0 + a_row_base + 32u < M);
    const int8_t* ap1   = A + (size_t)(a1_ok ? (m0 + a_row_base + 32u) : 0u) * a_ld + (size_t)kb_begin * kBlock + (size_t)a_stp * 16u;
    const bool is_sa    = (tid < TM);
    const bool is_sb    = (tid >= TM && tid < TM + TN);
    const bool sa_ok    = is_sa && (m0 + tid < M);
    const uint32_t sb_c = is_sb ? (n0 + (tid - TM)) : 0u;
    const bool sb_ok    = is_sb && (sb_c < N);
    /* Unified scale pointer (1 VGPR pair + 1 raw VGPR instead of 2 pairs + 2 regs -> 0 spills!) */
    const uintptr_t sc_ptr0 = is_sa
        ? (uintptr_t)(AS + (size_t)(sa_ok ? (m0 + tid) : 0u) * sa_ld + kb_begin)
        : (uintptr_t)(S + ((size_t)(sb_ok ? (sb_c / 16u) : 0u) * nkb + kb_begin) * 16u + (sb_ok ? (sb_c & 15u) : 0u));
    const uintptr_t sc_step = is_sa ? sizeof(float) : (16u * sizeof(uint16_t));
    uintptr_t sc_ptr = sc_ptr0;

    uint32_t w0_cur = 0u, w1_cur = 0u, w2_cur = 0u;
    v20_u32x4 ac0{ 0u, 0u, 0u, 0u };
    v20_u32x4 ac1{ 0u, 0u, 0u, 0u };
    uint32_t sc_raw = 0u;

    if (kb_begin < kb_end) {
        if (tile_live) {
            w0_cur = B_NT ? __builtin_nontemporal_load(wp +   0u) : ldg_u32(wp +   0u);
            w1_cur = B_NT ? __builtin_nontemporal_load(wp +  64u) : ldg_u32(wp +  64u);
            w2_cur = B_NT ? __builtin_nontemporal_load(wp + 128u) : ldg_u32(wp + 128u);
        }
        if (a0_ok) ac0 = load_i8x16<A_ALIGN16, false>(ap0);
        if constexpr (TM > 32u) { if (a1_ok) ac1 = load_i8x16<A_ALIGN16, false>(ap1); }
        if (sa_ok)      sc_raw = ldg_u32((const uint32_t*)sc_ptr);
        else if (sb_ok) sc_raw = (uint32_t)(uint16_t)ldg_u16((const uint16_t*)sc_ptr);
    }

    for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
        if (a_row_base < TM) *(v20_u32x4*)(&sA[a_row_base][a_stp * 4u]) = ac0;
        if constexpr (TM > 32u) { if (a_row_base + 32u < TM) *(v20_u32x4*)(&sA[a_row_base + 32u][a_stp * 4u]) = ac1; }
        if (is_sa)      sSA[tid] = __uint_as_float(sc_raw);
        else if (is_sb) sSB[tid - TM] = bf16_to_f32((uint16_t)sc_raw);
        if (tile_live) {
            uint32_t wd[8];
            unpack_i3x32_packed<IS_TABLE>(w0_cur, w1_cur, w2_cur, wd, tbl_lo, tbl_hi);
            *(v20_u32x4*)(&sB[wave * 16u + br][kl * 8u + 0u]) = v20_u32x4{ wd[0], wd[1], wd[2], wd[3] };
            *(v20_u32x4*)(&sB[wave * 16u + br][kl * 8u + 4u]) = v20_u32x4{ wd[4], wd[5], wd[6], wd[7] };
        } else {
            *(v20_u32x4*)(&sB[wave * 16u + br][kl * 8u + 0u]) = v20_u32x4{ 0u, 0u, 0u, 0u };
            *(v20_u32x4*)(&sB[wave * 16u + br][kl * 8u + 4u]) = v20_u32x4{ 0u, 0u, 0u, 0u };
        }
        __syncthreads();

        if (kb + 1u < kb_end) {
            wp  += 192u;
            ap0 += kBlock;
            if constexpr (TM > 32u) ap1 += kBlock;
            sc_ptr += sc_step;
            if (tile_live) {
                w0_cur = B_NT ? __builtin_nontemporal_load(wp +   0u) : ldg_u32(wp +   0u);
                w1_cur = B_NT ? __builtin_nontemporal_load(wp +  64u) : ldg_u32(wp +  64u);
                w2_cur = B_NT ? __builtin_nontemporal_load(wp + 128u) : ldg_u32(wp + 128u);
            }
            if (a0_ok) ac0 = load_i8x16<A_ALIGN16, false>(ap0);
            if constexpr (TM > 32u) { if (a1_ok) ac1 = load_i8x16<A_ALIGN16, false>(ap1); }
            if (sa_ok)      sc_raw = ldg_u32((const uint32_t*)sc_ptr);
            else if (sb_ok) sc_raw = (uint32_t)(uint16_t)ldg_u16((const uint16_t*)sc_ptr);
        }

        if constexpr (TM == 32u) {
#pragma unroll 1
            for (uint32_t kc = 0; kc < 32u; kc += 4u) {
                const v20_u32x4 a0 = *(const v20_u32x4*)(&sA[tr][kc]);
                const v20_u32x4 a1 = *(const v20_u32x4*)(&sA[tr + 16u][kc]);
#pragma unroll
                for (uint32_t j0 = 0; j0 < 4u; j0 += 2u) {
                    const v20_u32x4 b0 = *(const v20_u32x4*)(&sB[tc + (j0 + 0u) * 16u][kc]);
                    const v20_u32x4 b1 = *(const v20_u32x4*)(&sB[tc + (j0 + 1u) * 16u][kc]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.x, b0.x, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.y, b0.y, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.z, b0.z, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.w, b0.w, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.x, b1.x, sub_i[0][j0 + 1u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.y, b1.y, sub_i[0][j0 + 1u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.z, b1.z, sub_i[0][j0 + 1u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.w, b1.w, sub_i[0][j0 + 1u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.x, b0.x, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.y, b0.y, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.z, b0.z, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.w, b0.w, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.x, b1.x, sub_i[1][j0 + 1u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.y, b1.y, sub_i[1][j0 + 1u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.z, b1.z, sub_i[1][j0 + 1u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.w, b1.w, sub_i[1][j0 + 1u]);
                }
            }
        } else {
#pragma unroll 1
            for (uint32_t kc = 0; kc < 32u; kc += 4u) {
                v20_u32x4 bf[4];
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) bf[j] = *(const v20_u32x4*)(&sB[tc + j * 16u][kc]);
#pragma unroll
                for (uint32_t i = 0; i < MI; ++i) {
                    const v20_u32x4 af = *(const v20_u32x4*)(&sA[tr + i * 16u][kc]);
#pragma unroll
                    for (uint32_t j = 0; j < 4u; ++j) {
                        sub_i[i][j] = sdot4_i8x4(af.x, bf[j].x, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.y, bf[j].y, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.z, bf[j].z, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.w, bf[j].w, sub_i[i][j]);
                    }
                }
            }
        }

#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const float sai = sSA[tr + i * 16u];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                acc[i][j]   = __builtin_fmaf((float)sub_i[i][j], sai * sSB[tc + j * 16u], acc[i][j]);
                sub_i[i][j] = 0;
            }
        }
        if (kb + 1u < kb_end) __syncthreads();
    }

    const uint32_t tile_id = by * (uint32_t)gridDim.x + bx;
    const size_t tile_stride = (size_t)TM * TN;
    float* const my_part = partials + ((size_t)tile_id * (size_t)split_k + (size_t)bz) * tile_stride;
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
        const uint32_t r = tr + i * 16u;
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            my_part[(size_t)r * TN + tc + j * 16u] = acc[i][j];
        }
    }

    __syncthreads();
    __threadfence();
    if (tid == 0u) {
        s_arr = __hip_atomic_fetch_add(&counters[tile_id], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();

    if (s_arr == split_k - 1u) {
        __threadfence();
        const volatile float* const base_p = partials + (size_t)tile_id * (size_t)split_k * tile_stride;
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const uint32_t r = tr + i * 16u;
            const uint32_t m = m0 + r;
            if (m >= M) continue;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint32_t c = tc + j * 16u;
                const uint32_t n = n0 + c;
                if (n >= N) continue;
                const size_t off = (size_t)r * TN + c;
                float sum = 0.0f;
                for (uint32_t s = 0; s < split_k; ++s) {
                    sum += base_p[(size_t)s * tile_stride + off];
                }
                Y[(size_t)m * y_ld + n] = f32_to_bf16(sum);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            __hip_atomic_store(&counters[tile_id], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

/* Fused Tiled Gated-SiLU + FWHT-128 + symmetric i8g kSigned i3 GEMM for M >= 9 (TM in {16, 32, 48, 64}):
 *   - FULL-PREF + LDS scales + deferred sb_raw + pointer-increment (V20_WAVES(4) for TM<=32,
 *     V20_WAVES(2) + 4x4 quarter-tile for TM=64, 0 VGPR spills).
 *   - Optional SPLIT_K eliminates 60-CU wave-quantization tail on N=17408 (272->544 WGs) and
 *     N=34816 (544->1088 WGs): last split reduces FP32 gate/up -> BF16 SiLU*up -> g_part -> FWHT-128. */
template <uint32_t TM, bool A_ALIGN16, bool SPLIT_K, bool IS_TABLE = false>
__global__ __launch_bounds__(kIqrTileThreads) V20_WAVES((TM <= 32u) ? 4 : ((TM == 48u) ? 3 : 2)) void iqr_s3_tiled_gated_fwht_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint8_t* __restrict__ Q, float* __restrict__ QS, uint16_t* __restrict__ O,
    float* __restrict__ sk_part, uint32_t* __restrict__ sk_ctr,
    uint16_t* __restrict__ g_part, uint32_t* __restrict__ g_ctr,
    uint32_t M, uint32_t n_half, uint32_t nkb, uint32_t split_k,
    uint32_t a_ld, uint32_t sa_ld, uint32_t q_ld, uint32_t qs_ld, uint32_t o_ld, int q_align4,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(TM == 16u || TM == 32u || TM == 48u || TM == 64u, "TM must be 16, 32, 48, or 64");
    constexpr uint32_t MI = TM / 16u;
    constexpr uint32_t kS3Pad16 = 36u;
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }

    __shared__ __align__(16) uint32_t sA[TM][kS3Pad16];
    __shared__ __align__(16) uint32_t sB[kIqrTN][kS3Pad16];
    __shared__ float sSA[TM];
    __shared__ float sSB[kIqrTN];
    __shared__ uint32_t s_arr;

    const uint32_t tid        = (uint32_t)threadIdx.x;
    const uint32_t wave       = tid >> 6;
    const uint32_t lane       = tid & (kWave - 1u);
    uint32_t tr, tc;
    if constexpr (TM == 64u) {
        const uint32_t q  = lane >> 4;
        const uint32_t ql = lane & 15u;
        tr = (wave & 1u) * 8u + (q & 1u) * 4u + (ql >> 2);
        tc = (wave >> 1) * 8u + (q >> 1) * 4u + (ql & 3u);
    } else {
        tr = tid >> 4;
        tc = tid & 15u;
    }
    const uint32_t br         = lane >> 2;
    const uint32_t kl         = lane & 3u;
    const uint32_t a_row_base = tid >> 3;
    const uint32_t a_stp      = tid & 7u;

    const uint32_t bx = (uint32_t)blockIdx.x;
    const uint32_t by = (uint32_t)blockIdx.y;
    const uint32_t bz = SPLIT_K ? (uint32_t)blockIdx.z : 0u;
    const uint32_t m0 = by * TM;
    const uint32_t g0 = bx * 32u;
    const uint32_t rt = (wave < 2u)
        ? ((g0 / 16u) + wave)
        : (((g0 + n_half) / 16u) + (wave - 2u));

    const uint32_t kb_begin = SPLIT_K ? ((nkb * bz) / split_k) : 0u;
    const uint32_t kb_end   = SPLIT_K ? ((nkb * (bz + 1u)) / split_k) : nkb;

    float acc[MI][4];
    int32_t sub_i[MI][4];
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) { acc[i][j] = 0.0f; sub_i[i][j] = 0; }
    }

    const uint32_t* wp  = (const uint32_t*)(W + ((size_t)rt * nkb + kb_begin) * 768u) + lane;
    const bool a0_ok    = (a_row_base < TM) && (m0 + a_row_base < M);
    const int8_t* ap0   = A + (size_t)(a0_ok ? (m0 + a_row_base) : 0u) * a_ld + (size_t)kb_begin * kBlock + (size_t)a_stp * 16u;
    const bool a1_ok    = (TM > 32u) && (a_row_base + 32u < TM) && (m0 + a_row_base + 32u < M);
    const int8_t* ap1   = A + (size_t)(a1_ok ? (m0 + a_row_base + 32u) : 0u) * a_ld + (size_t)kb_begin * kBlock + (size_t)a_stp * 16u;
    const bool is_sa    = (tid < TM);
    const bool is_sb    = (tid >= TM && tid < TM + kIqrTN);
    const bool sa_ok    = is_sa && (m0 + tid < M);
    const uint32_t sbi  = is_sb ? (tid - TM) : 0u;
    const uint32_t sb_c = (sbi < 32u) ? (g0 + sbi) : (g0 + n_half + (sbi - 32u));
    const float* asp    = AS + (size_t)(sa_ok ? (m0 + tid) : 0u) * sa_ld + kb_begin;
    const uint16_t* sp  = S + ((size_t)(sb_c / 16u) * nkb + kb_begin) * 16u + (sb_c & 15u);

    uint32_t w0_cur = 0u, w1_cur = 0u, w2_cur = 0u;
    v20_u32x4 ac0{ 0u, 0u, 0u, 0u };
    v20_u32x4 ac1{ 0u, 0u, 0u, 0u };
    float sa_raw = 0.0f;
    uint16_t sb_raw = 0u;

    if (kb_begin < kb_end) {
        w0_cur = __builtin_nontemporal_load(wp +   0u);
        w1_cur = __builtin_nontemporal_load(wp +  64u);
        w2_cur = __builtin_nontemporal_load(wp + 128u);
        if (a0_ok) ac0 = load_i8x16<A_ALIGN16, false>(ap0);
        if constexpr (TM > 32u) { if (a1_ok) ac1 = load_i8x16<A_ALIGN16, false>(ap1); }
        if (sa_ok) sa_raw = ldg_f32(asp);
        if (is_sb) sb_raw = (uint16_t)ldg_u16(sp);
    }

    for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
        if (a_row_base < TM) *(v20_u32x4*)(&sA[a_row_base][a_stp * 4u]) = ac0;
        if constexpr (TM > 32u) { if (a_row_base + 32u < TM) *(v20_u32x4*)(&sA[a_row_base + 32u][a_stp * 4u]) = ac1; }
        if (is_sa) sSA[tid] = sa_raw;
        if (is_sb) sSB[tid - TM] = bf16_to_f32(sb_raw);
        {
            uint32_t wd[8];
            unpack_i3x32_packed<IS_TABLE>(w0_cur, w1_cur, w2_cur, wd, tbl_lo, tbl_hi);
            *(v20_u32x4*)(&sB[wave * 16u + br][kl * 8u + 0u]) = v20_u32x4{ wd[0], wd[1], wd[2], wd[3] };
            *(v20_u32x4*)(&sB[wave * 16u + br][kl * 8u + 4u]) = v20_u32x4{ wd[4], wd[5], wd[6], wd[7] };
        }
        __syncthreads();

        if (kb + 1u < kb_end) {
            wp  += 192u;
            ap0 += kBlock;
            if constexpr (TM > 32u) ap1 += kBlock;
            asp += 1u;
            sp  += 16u;
            w0_cur = __builtin_nontemporal_load(wp +   0u);
            w1_cur = __builtin_nontemporal_load(wp +  64u);
            w2_cur = __builtin_nontemporal_load(wp + 128u);
            if (a0_ok) ac0 = load_i8x16<A_ALIGN16, false>(ap0);
            if constexpr (TM > 32u) { if (a1_ok) ac1 = load_i8x16<A_ALIGN16, false>(ap1); }
            if (sa_ok) sa_raw = ldg_f32(asp);
            if (is_sb) sb_raw = (uint16_t)ldg_u16(sp);
        }

        if constexpr (TM == 32u) {
#pragma unroll 1
            for (uint32_t kc = 0; kc < 32u; kc += 4u) {
                const v20_u32x4 a0 = *(const v20_u32x4*)(&sA[tr][kc]);
                const v20_u32x4 a1 = *(const v20_u32x4*)(&sA[tr + 16u][kc]);
#pragma unroll
                for (uint32_t j0 = 0; j0 < 4u; j0 += 2u) {
                    const v20_u32x4 b0 = *(const v20_u32x4*)(&sB[tc + (j0 + 0u) * 16u][kc]);
                    const v20_u32x4 b1 = *(const v20_u32x4*)(&sB[tc + (j0 + 1u) * 16u][kc]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.x, b0.x, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.y, b0.y, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.z, b0.z, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 0u] = sdot4_i8x4(a0.w, b0.w, sub_i[0][j0 + 0u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.x, b1.x, sub_i[0][j0 + 1u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.y, b1.y, sub_i[0][j0 + 1u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.z, b1.z, sub_i[0][j0 + 1u]);
                    sub_i[0][j0 + 1u] = sdot4_i8x4(a0.w, b1.w, sub_i[0][j0 + 1u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.x, b0.x, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.y, b0.y, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.z, b0.z, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 0u] = sdot4_i8x4(a1.w, b0.w, sub_i[1][j0 + 0u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.x, b1.x, sub_i[1][j0 + 1u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.y, b1.y, sub_i[1][j0 + 1u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.z, b1.z, sub_i[1][j0 + 1u]);
                    sub_i[1][j0 + 1u] = sdot4_i8x4(a1.w, b1.w, sub_i[1][j0 + 1u]);
                }
            }
        } else {
#pragma unroll 1
            for (uint32_t kc = 0; kc < 32u; kc += 4u) {
                v20_u32x4 bf[4];
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) bf[j] = *(const v20_u32x4*)(&sB[tc + j * 16u][kc]);
#pragma unroll
                for (uint32_t i = 0; i < MI; ++i) {
                    const v20_u32x4 af = *(const v20_u32x4*)(&sA[tr + i * 16u][kc]);
#pragma unroll
                    for (uint32_t j = 0; j < 4u; ++j) {
                        sub_i[i][j] = sdot4_i8x4(af.x, bf[j].x, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.y, bf[j].y, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.z, bf[j].z, sub_i[i][j]);
                        sub_i[i][j] = sdot4_i8x4(af.w, bf[j].w, sub_i[i][j]);
                    }
                }
            }
        }

#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const float sai = sSA[tr + i * 16u];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                acc[i][j]   = __builtin_fmaf((float)sub_i[i][j], sai * sSB[tc + j * 16u], acc[i][j]);
                sub_i[i][j] = 0;
            }
        }
        if (kb + 1u < kb_end) __syncthreads();
    }

    if constexpr (SPLIT_K) {
        const uint32_t tile_id = by * (uint32_t)gridDim.x + bx;
        const size_t tile_stride = (size_t)TM * 64u;
        float* const my_part = sk_part + ((size_t)tile_id * (size_t)split_k + (size_t)bz) * tile_stride;
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const uint32_t r = tr + i * 16u;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                my_part[(size_t)r * 64u + tc + j * 16u] = acc[i][j];
            }
        }
        __syncthreads();
        __threadfence();
        if (tid == 0u) {
            s_arr = __hip_atomic_fetch_add(&sk_ctr[tile_id], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (s_arr != split_k - 1u) return;
        __threadfence();
        const volatile float* const base_p = sk_part + (size_t)tile_id * (size_t)split_k * tile_stride;
#pragma unroll
        for (uint32_t i = 0; i < MI; ++i) {
            const uint32_t r = tr + i * 16u;
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const size_t off = (size_t)r * 64u + tc + j * 16u;
                float sum = 0.0f;
                for (uint32_t s = 0; s < split_k; ++s) sum += base_p[(size_t)s * tile_stride + off];
                acc[i][j] = sum;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            __hip_atomic_store(&sk_ctr[tile_id], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    const uint32_t grp   = bx >> 2;
    const uint32_t sub   = bx & 3u;
    const uint32_t ngrp  = n_half >> 7;
    const uint32_t gtile = by * ngrp + grp;
    uint16_t* const gp   = g_part + (size_t)gtile * (size_t)TM * 128u;
#pragma unroll
    for (uint32_t i = 0; i < MI; ++i) {
        const uint32_t r = tr + i * 16u;
        const uint32_t m = m0 + r;
        if (m >= M) continue;
        const float g0f = bf16_to_f32(f32_to_bf16(acc[i][0]));
        const float u0f = bf16_to_f32(f32_to_bf16(acc[i][2]));
        const uint16_t hb0 = f32_to_bf16((g0f / (1.0f + expf(-g0f))) * u0f);
        const float g1f = bf16_to_f32(f32_to_bf16(acc[i][1]));
        const float u1f = bf16_to_f32(f32_to_bf16(acc[i][3]));
        const uint16_t hb1 = f32_to_bf16((g1f / (1.0f + expf(-g1f))) * u1f);
        gp[(size_t)r * 128u + sub * 32u + tc]       = hb0;
        gp[(size_t)r * 128u + sub * 32u + tc + 16u] = hb1;
        if (O) {
            O[(size_t)m * o_ld + g0 + tc]       = hb0;
            O[(size_t)m * o_ld + g0 + tc + 16u] = hb1;
        }
    }

    __syncthreads();
    __threadfence();
    if (tid == 0u) {
        s_arr = __hip_atomic_fetch_add(&g_ctr[gtile], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();

    if (s_arr == 3u) {
        __threadfence();
        const uint32_t hw    = tid >> 5;
        const uint32_t hlane = tid & 31u;
        const uint32_t c0    = grp * 128u + hlane * 4u;
        for (uint32_t r = hw; r < TM; r += 8u) {
            const uint32_t m = m0 + r;
            if (m >= M) continue;
            const volatile uint16_t* prow = gp + (size_t)r * 128u + hlane * 4u;
            float v[4] = {
                bf16_to_f32(prow[0]), bf16_to_f32(prow[1]),
                bf16_to_f32(prow[2]), bf16_to_f32(prow[3])
            };
            v20_fwht128_half32(v, (int)hlane);
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = v20_xor_max<32>(am);
            const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 1.0f;
            if (hlane == 0u) QS[(size_t)m * qs_ld + grp] = sc;
            const float inv = 1.0f / sc;
            const uint32_t b0 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[0] * inv);
            const uint32_t b1 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[1] * inv);
            const uint32_t b2 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[2] * inv);
            const uint32_t b3 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[3] * inv);
            const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            uint8_t* dst = Q + (size_t)m * q_ld + c0;
            if (q_align4) {
                *(uint32_t*)dst = pk;
            } else {
                dst[0] = (uint8_t)b0; dst[1] = (uint8_t)b1;
                dst[2] = (uint8_t)b2; dst[3] = (uint8_t)b3;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            __hip_atomic_store(&g_ctr[gtile], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

/* NR=1 (16 N-rows/block) wave-private sA-LDS kSigned i3 decode with optional deterministic Split-K:
 *   - Eliminates 60-CU tail effect on N <= 8192 shapes (attn_k/v N=512, ffn_down/ssm_out/attn_out N=5120,
 *     attn_qg N=6144, ssm_inz N=8192) across M in 1..8!
 *   - Half the VGPRs of NR=2 -> high occupancy (V20_WAVES(4..6)), 0 VGPR spills.
 *   - When SPLIT_K == true, gridDim.y splits K across blocks; last arriving split reduces in fixed
 *     s=0..split_k-1 order via coherent L2 volatile reads and resets its counter to 0. */
template <uint32_t MT, uint32_t KW, bool A_ALIGN16, bool SPLIT_K, bool IS_TABLE = false>
__global__ __launch_bounds__(KW * kWave) V20_WAVES((MT <= 2u) ? 6 : ((MT <= 4u) ? 5 : 4)) void iqr_s3_decode_nr1_sa_splitk_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint16_t* __restrict__ Y, float* __restrict__ partials, uint32_t* __restrict__ counters,
    uint32_t M, uint32_t N, uint32_t nkb, uint32_t split_k,
    uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(MT == 2u || MT == 4u || MT == 8u, "MT must be 2, 4, or 8");
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }
    union Shared {
        struct {
            __align__(16) uint32_t sA[KW][MT][36];
            __align__(16) float    sSA[KW][MT];
        } k;
        struct {
            float    sRed[KW][16u * MT];
            uint32_t s_arr;
        } r;
    };
    __shared__ Shared smem;

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t lane  = tid & (kWave - 1u);
    const uint32_t kw    = tid >> 6;
    const uint32_t r     = lane >> 2;  /* 0..15: row within 16-row tile */
    const uint32_t kl    = lane & 3u;  /* 0..3 : 32-col chunk */
    const uint32_t rt    = (uint32_t)blockIdx.x;
    const uint32_t row0  = rt * 16u;
    if (row0 >= N) return;

    const uint32_t sk = SPLIT_K ? (uint32_t)blockIdx.y : 0u;
    const uint32_t kb_start = SPLIT_K ? ((nkb * sk) / split_k) : 0u;
    const uint32_t kb_end   = SPLIT_K ? ((nkb * (sk + 1u)) / split_k) : nkb;

    float acc[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) acc[m] = 0.0f;

    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    uint16_t sp = 0u;
    const uint32_t kb0 = kb_start + kw;
    if (kb0 < kb_end) {
        const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt * nkb + kb0) * 768u);
        w0 = __builtin_nontemporal_load(t0 +   0u + lane);
        w1 = __builtin_nontemporal_load(t0 +  64u + lane);
        w2 = __builtin_nontemporal_load(t0 + 128u + lane);
        sp = (uint16_t)ldg_u16(S + ((size_t)rt * nkb + kb0) * 16u + r);
    }

    for (uint32_t kb = kb0; kb < kb_end; kb += KW) {
        const uint32_t cw0 = w0, cw1 = w1, cw2 = w2;
        const uint16_t csp = sp;
        const uint32_t kbn = kb + KW;

        if (r < MT) {
            const uint32_t mr = (r < M) ? r : (M - 1u);
            const int8_t* ap  = A + (size_t)mr * a_ld + (size_t)kb * kBlock + (size_t)kl * 32u;
            const v20_u32x4 a0 = load_i8x16<A_ALIGN16, false>(ap);
            const v20_u32x4 a1 = load_i8x16<A_ALIGN16, false>(ap + 16);
            *(v20_u32x4*)(&smem.k.sA[kw][r][kl * 8u + 0u]) = a0;
            *(v20_u32x4*)(&smem.k.sA[kw][r][kl * 8u + 4u]) = a1;
            if (kl == 0u) smem.k.sSA[kw][r] = ldg_f32(AS + (size_t)mr * sa_ld + kb);
        }

        const float sb = bf16_to_f32(csp);
        uint32_t wd[8];
        unpack_i3x32_packed<IS_TABLE>(cw0, cw1, cw2, wd, tbl_lo, tbl_hi);

        __builtin_amdgcn_wave_barrier();

        if (kbn < kb_end) {
            const uint32_t* tn = (const uint32_t*)(W + ((size_t)rt * nkb + kbn) * 768u);
            w0 = __builtin_nontemporal_load(tn +   0u + lane);
            w1 = __builtin_nontemporal_load(tn +  64u + lane);
            w2 = __builtin_nontemporal_load(tn + 128u + lane);
            sp = (uint16_t)ldg_u16(S + ((size_t)rt * nkb + kbn) * 16u + r);
        }

        v20_u32x4 a0 = *(const v20_u32x4*)(&smem.k.sA[kw][0][kl * 8u + 0u]);
        v20_u32x4 a1 = *(const v20_u32x4*)(&smem.k.sA[kw][0][kl * 8u + 4u]);
        float sa = smem.k.sSA[kw][0];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            v20_u32x4 a0n, a1n;
            float san = 0.0f;
            if (m + 1u < MT) {
                a0n = *(const v20_u32x4*)(&smem.k.sA[kw][m + 1u][kl * 8u + 0u]);
                a1n = *(const v20_u32x4*)(&smem.k.sA[kw][m + 1u][kl * 8u + 4u]);
                san = smem.k.sSA[kw][m + 1u];
            }
            int32_t s0 = 0;
            s0 = sdot4_i8x4(a0.x, wd[0], s0);
            s0 = sdot4_i8x4(a0.y, wd[1], s0);
            s0 = sdot4_i8x4(a0.z, wd[2], s0);
            s0 = sdot4_i8x4(a0.w, wd[3], s0);
            s0 = sdot4_i8x4(a1.x, wd[4], s0);
            s0 = sdot4_i8x4(a1.y, wd[5], s0);
            s0 = sdot4_i8x4(a1.z, wd[6], s0);
            s0 = sdot4_i8x4(a1.w, wd[7], s0);
            if constexpr (MT == 8u) acc[m] = acc[m] + ((float)s0 * sa) * sb;
            else                    acc[m] = fmaf((float)s0, sa * sb, acc[m]);
            if (m + 1u < MT) { a0 = a0n; a1 = a1n; sa = san; }
        }
        __builtin_amdgcn_wave_barrier();
    }

    __syncthreads();
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) {
        float v = acc[m];
        v = v + v20_xor_lane<1>(v);
        v = v + v20_xor_lane<2>(v);
        if (kl == 0u) smem.r.sRed[kw][r * MT + m] = v;
    }
    __syncthreads();

    if constexpr (!SPLIT_K) {
        if (tid < 16u * MT) {
            const uint32_t q = tid / MT;
            const uint32_t m = tid - q * MT;
            const uint32_t out_n = row0 + q;
            if (m < M && out_n < N) {
                float v = 0.0f;
#pragma unroll
                for (uint32_t w = 0; w < KW; ++w) v = v + smem.r.sRed[w][tid];
                Y[(size_t)m * y_ld + out_n] = f32_to_bf16(v);
            }
        }
    } else {
        const size_t tbase = (size_t)rt * (size_t)split_k * (size_t)(16u * MT);
        if (tid < 16u * MT) {
            float v = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < KW; ++w) v = v + smem.r.sRed[w][tid];
            partials[tbase + (size_t)sk * (size_t)(16u * MT) + tid] = v;
        }
        __syncthreads();
        __threadfence();
        if (tid == 0u) {
            smem.r.s_arr = __hip_atomic_fetch_add(&counters[rt], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        }
        __syncthreads();
        if (smem.r.s_arr == split_k - 1u) {
            __threadfence();
            const volatile float* const pbase = partials + tbase;
            if (tid < 16u * MT) {
                const uint32_t q = tid / MT;
                const uint32_t m = tid - q * MT;
                const uint32_t out_n = row0 + q;
                if (m < M && out_n < N) {
                    float sum = 0.0f;
                    for (uint32_t s = 0; s < split_k; ++s) {
                        sum += pbase[(size_t)s * (size_t)(16u * MT) + tid];
                    }
                    Y[(size_t)m * y_ld + out_n] = f32_to_bf16(sum);
                }
            }
            __syncthreads();
            if (tid == 0u) {
                __hip_atomic_store(&counters[rt], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
}

/* Single-kernel Fused kSigned i3 Gated GEMM + SiLU + FWHT-128 + i8 Quant (M <= 16, N % 256 == 0):
 *   - Each block owns 16 matched (gate, up) pairs: rt_gate = blockIdx.x, rt_up = blockIdx.x + (n_half / 16).
 *   - 8 blocks per 128-wide FWHT group (grp = blockIdx.x >> 3) -> 544 blocks for N=17408 (zero 60-CU tail!).
 *   - Each block computes bf16(SiLU(gate)*up) in registers, stages 16*M floats to L2-resident partials,
 *     and the 8th arriving block runs v20_fwht128_half32 + i8 quant directly across its 8 half-waves!
 *   - Eliminates 64 extra kernel launches + M*N BF16 HBM2 scratch traffic per step! */

template <uint32_t MT, bool A_ALIGN16, bool IS_TABLE = false>
__global__ __launch_bounds__(256) V20_WAVES((MT <= 4u) ? 4 : ((MT <= 8u) ? 3 : 2)) void iqr_s3_gated_fwht_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ S,
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    uint8_t* __restrict__ Q, float* __restrict__ QS, uint16_t* __restrict__ O,
    float* __restrict__ partials, uint32_t* __restrict__ counters,
    uint32_t M, uint32_t n_half, uint32_t nkb,
    uint32_t a_ld, uint32_t sa_ld, uint32_t q_ld, uint32_t qs_ld, uint32_t o_ld, int q_align4,
    const uint32_t* __restrict__ TBL = nullptr) {
    static_assert(MT == 2u || MT == 4u || MT == 8u || MT == 16u, "MT in {2,4,8,16}");
    uint32_t tbl_lo = 0u, tbl_hi = 0u;
    if constexpr (IS_TABLE) { tbl_lo = TBL[0]; tbl_hi = TBL[1]; }
    union Shared {
        struct {
            __align__(16) uint32_t sA[4][MT][36];
            __align__(16) float    sSA[4][MT];
        } k;
        struct {
            float    sRed[4][32u * MT];
            uint32_t s_arr;
        } r;
    };
    __shared__ Shared smem;

    const uint32_t tid   = (uint32_t)threadIdx.x;
    const uint32_t lane  = tid & (kWave - 1u);
    const uint32_t kw    = tid >> 6;
    const uint32_t r     = lane >> 2;
    const uint32_t kl    = lane & 3u;
    const uint32_t n_half_tiles = n_half >> 4;
    const uint32_t rt0   = (uint32_t)blockIdx.x;               /* gate 16-row tile */
    const uint32_t rt1   = rt0 + n_half_tiles;                 /* up   16-row tile */
    if (rt0 >= n_half_tiles) return;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    uint32_t w0a = 0u, w1a = 0u, w2a = 0u;
    uint32_t w0b = 0u, w1b = 0u, w2b = 0u;
    uint16_t s0p = 0u, s1p = 0u;
    if (kw < nkb) {
        const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt0 * nkb + kw) * 768u);
        const uint32_t* t1 = (const uint32_t*)(W + ((size_t)rt1 * nkb + kw) * 768u);
        w0a = __builtin_nontemporal_load(t0 +   0u + lane);
        w1a = __builtin_nontemporal_load(t0 +  64u + lane);
        w2a = __builtin_nontemporal_load(t0 + 128u + lane);
        w0b = __builtin_nontemporal_load(t1 +   0u + lane);
        w1b = __builtin_nontemporal_load(t1 +  64u + lane);
        w2b = __builtin_nontemporal_load(t1 + 128u + lane);
        s0p = (uint16_t)ldg_u16(S + ((size_t)rt0 * nkb + kw) * 16u + r);
        s1p = (uint16_t)ldg_u16(S + ((size_t)rt1 * nkb + kw) * 16u + r);
    }

    for (uint32_t kb = kw; kb < nkb; kb += 4u) {
        const uint32_t cw0a = w0a, cw1a = w1a, cw2a = w2a;
        const uint32_t cw0b = w0b, cw1b = w1b, cw2b = w2b;
        const uint16_t cs0  = s0p, cs1  = s1p;
        const uint32_t kbn = kb + 4u;

        if (r < MT) {
            const uint32_t mr = (r < M) ? r : (M - 1u);
            const int8_t* ap  = A + (size_t)mr * a_ld + (size_t)kb * kBlock + (size_t)kl * 32u;
            const v20_u32x4 a0 = load_i8x16<A_ALIGN16, false>(ap);
            const v20_u32x4 a1 = load_i8x16<A_ALIGN16, false>(ap + 16);
            *(v20_u32x4*)(&smem.k.sA[kw][r][kl * 8u + 0u]) = a0;
            *(v20_u32x4*)(&smem.k.sA[kw][r][kl * 8u + 4u]) = a1;
            if (kl == 0u) smem.k.sSA[kw][r] = ldg_f32(AS + (size_t)mr * sa_ld + kb);
        }

        const float sb0 = bf16_to_f32(cs0);
        const float sb1 = bf16_to_f32(cs1);

        uint32_t wda[8], wdb[8];
        if constexpr (IS_TABLE) {
            uint32_t vlo = tbl_lo;
            asm volatile("" : "+v"(vlo));
            unpack_i3x32_packed<true>(cw0a, cw1a, cw2a, wda, vlo, tbl_hi);
            unpack_i3x32_packed<true>(cw0b, cw1b, cw2b, wdb, vlo, tbl_hi);
        } else {
            unpack_i3x32_packed<false>(cw0a, cw1a, cw2a, wda, 0u, 0u);
            unpack_i3x32_packed<false>(cw0b, cw1b, cw2b, wdb, 0u, 0u);
        }

        __builtin_amdgcn_wave_barrier();

        if (kbn < nkb) {
            const uint32_t* t0 = (const uint32_t*)(W + ((size_t)rt0 * nkb + kbn) * 768u);
            const uint32_t* t1 = (const uint32_t*)(W + ((size_t)rt1 * nkb + kbn) * 768u);
            w0a = __builtin_nontemporal_load(t0 +   0u + lane);
            w1a = __builtin_nontemporal_load(t0 +  64u + lane);
            w2a = __builtin_nontemporal_load(t0 + 128u + lane);
            w0b = __builtin_nontemporal_load(t1 +   0u + lane);
            w1b = __builtin_nontemporal_load(t1 +  64u + lane);
            w2b = __builtin_nontemporal_load(t1 + 128u + lane);
            s0p = (uint16_t)ldg_u16(S + ((size_t)rt0 * nkb + kbn) * 16u + r);
            s1p = (uint16_t)ldg_u16(S + ((size_t)rt1 * nkb + kbn) * 16u + r);
        }

        v20_u32x4 a0 = *(const v20_u32x4*)(&smem.k.sA[kw][0][kl * 8u + 0u]);
        v20_u32x4 a1 = *(const v20_u32x4*)(&smem.k.sA[kw][0][kl * 8u + 4u]);
        float sa = smem.k.sSA[kw][0];
#pragma unroll
        for (uint32_t m = 0; m < MT; ++m) {
            v20_u32x4 a0n, a1n;
            float san = 0.0f;
            if (m + 1u < MT) {
                a0n = *(const v20_u32x4*)(&smem.k.sA[kw][m + 1u][kl * 8u + 0u]);
                a1n = *(const v20_u32x4*)(&smem.k.sA[kw][m + 1u][kl * 8u + 4u]);
                san = smem.k.sSA[kw][m + 1u];
            }
            int32_t s0 = 0, s1 = 0;
            s0 = sdot4_i8x4(a0.x, wda[0], s0); s1 = sdot4_i8x4(a0.x, wdb[0], s1);
            s0 = sdot4_i8x4(a0.y, wda[1], s0); s1 = sdot4_i8x4(a0.y, wdb[1], s1);
            s0 = sdot4_i8x4(a0.z, wda[2], s0); s1 = sdot4_i8x4(a0.z, wdb[2], s1);
            s0 = sdot4_i8x4(a0.w, wda[3], s0); s1 = sdot4_i8x4(a0.w, wdb[3], s1);
            s0 = sdot4_i8x4(a1.x, wda[4], s0); s1 = sdot4_i8x4(a1.x, wdb[4], s1);
            s0 = sdot4_i8x4(a1.y, wda[5], s0); s1 = sdot4_i8x4(a1.y, wdb[5], s1);
            s0 = sdot4_i8x4(a1.z, wda[6], s0); s1 = sdot4_i8x4(a1.z, wdb[6], s1);
            s0 = sdot4_i8x4(a1.w, wda[7], s0); s1 = sdot4_i8x4(a1.w, wdb[7], s1);
            if constexpr (MT == 8u) {
                acc0[m] = acc0[m] + ((float)s0 * sa) * sb0;
                acc1[m] = acc1[m] + ((float)s1 * sa) * sb1;
            } else {
                acc0[m] = fmaf((float)s0, sa * sb0, acc0[m]);
                acc1[m] = fmaf((float)s1, sa * sb1, acc1[m]);
            }
            if (m + 1u < MT) { a0 = a0n; a1 = a1n; sa = san; }
        }
        __builtin_amdgcn_wave_barrier();
    }

    __syncthreads();
#pragma unroll
    for (uint32_t m = 0; m < MT; ++m) {
        float v0 = acc0[m];
        v0 = v0 + v20_xor_lane<1>(v0);
        v0 = v0 + v20_xor_lane<2>(v0);
        float v1 = acc1[m];
        v1 = v1 + v20_xor_lane<1>(v1);
        v1 = v1 + v20_xor_lane<2>(v1);
        if (kl == 0u) {
            smem.r.sRed[kw][r * MT + m]          = v0;
            smem.r.sRed[kw][(16u + r) * MT + m]  = v1;
        }
    }
    __syncthreads();

    const uint32_t grp      = rt0 >> 3;         /* 128-wide FWHT group index */
    const uint32_t sub_tile = rt0 & 7u;         /* 0..7: 16-row slice inside group */
    const size_t   gbase    = (size_t)grp * (size_t)MT * 128u;
    for (uint32_t idx = tid; idx < 16u * MT; idx += 256u) {
        const uint32_t q = idx / MT;            /* 0..15 */
        const uint32_t m = idx - q * MT;        /* 0..MT-1 */
        if (m < M) {
            float gv = 0.0f, uv = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                gv = gv + smem.r.sRed[w][idx];
                uv = uv + smem.r.sRed[w][16u * MT + idx];
            }
            /* Match iqr_gated_epilogue_kernel BF16 rounding before SiLU & before FWHT. */
            const float gf = bf16_to_f32(f32_to_bf16(gv));
            const float uf = bf16_to_f32(f32_to_bf16(uv));
            const uint16_t hb = f32_to_bf16((gf / (1.0f + expf(-gf))) * uf);
            const float hf = bf16_to_f32(hb);
            partials[gbase + (size_t)m * 128u + sub_tile * 16u + q] = hf;
            if (O) O[(size_t)m * o_ld + rt0 * 16u + q] = hb;
        }
    }
    __syncthreads();
    __threadfence();
    if (tid == 0u) {
        smem.r.s_arr = __hip_atomic_fetch_add(&counters[grp], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();

    if (smem.r.s_arr == 7u) {
        __threadfence();
        const uint32_t hw    = tid >> 5;  /* 0..7: 8 half-waves of 32 lanes */
        const uint32_t hlane = tid & 31u; /* 0..31: 4 elements per lane = 128 */
        const uint32_t c0    = grp * 128u + hlane * 4u;
        for (uint32_t m = hw; m < M; m += 8u) {
            const volatile float* prow = partials + gbase + (size_t)m * 128u + hlane * 4u;
            float v[4] = { prow[0], prow[1], prow[2], prow[3] };
            v20_fwht128_half32(v, (int)hlane);
            float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
            am = v20_xor_max<32>(am);
            const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 1.0f;
            if (hlane == 0u) QS[(size_t)m * qs_ld + grp] = sc;
            const float inv = 1.0f / sc;
            const uint32_t b0 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[0] * inv);
            const uint32_t b1 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[1] * inv);
            const uint32_t b2 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[2] * inv);
            const uint32_t b3 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[3] * inv);
            const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            uint8_t* dst = Q + (size_t)m * q_ld + c0;
            if (q_align4) {
                *(uint32_t*)dst = pk;
            } else {
                dst[0] = (uint8_t)b0; dst[1] = (uint8_t)b1;
                dst[2] = (uint8_t)b2; dst[3] = (uint8_t)b3;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            __hip_atomic_store(&counters[grp], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

template <uint32_t B, bool IS_TABLE = false>
int iqr_dispatch_signed(const uint8_t* W, const uint8_t* S, const int8_t* A, const float* AS,
                        uint16_t* Y, uint32_t M, uint32_t N, uint32_t nkb,
                        uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld, hipStream_t st) {
    const uint16_t* BS = (const uint16_t*)S;
    const bool a_al16  = ((((uintptr_t)A) & 15u) == 0u) && ((a_ld & 15u) == 0u);
    const size_t K     = (size_t)nkb * kBlock;

    if constexpr (B == 4u) {
        constexpr Form kT4Form{ kTable, 4u, 0u, 0u, 0u, kBf16, 0u, 0u };
        const uint32_t* TBL = IS_TABLE
            ? (const uint32_t*)(W + aux_off(kT4Form, (int64_t)N, (int64_t)K))
            : nullptr;
        if (M <= 4u) {
            const uint32_t mt = (M == 1u) ? 1u : (M <= 2u ? 2u : 4u);
            const size_t lds_bytes = (size_t)mt * K;
            if (M >= 2u && lds_bytes <= 32768u) {
                const dim3 grid((N + (uint32_t)kSgnLdsRowsBlk - 1u) / (uint32_t)kSgnLdsRowsBlk);
                const dim3 block(kSgnLdsThreads);
#define V20_S4_LDS(MTV)                                                                           \
                do {                                                                              \
                    if (a_al16) iqr_s4_stream_nt_lds_kernel<MTV, true, IS_TABLE><<<grid, block, lds_bytes, st>>>( \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL); \
                    else iqr_s4_stream_nt_lds_kernel<MTV, false, IS_TABLE><<<grid, block, lds_bytes, st>>>( \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL); \
                } while (0)
                if (M <= 2u) V20_S4_LDS(2);
                else         V20_S4_LDS(4);
#undef V20_S4_LDS
            } else {
                const dim3 grid((N + (uint32_t)kSgnStreamRowsBlk - 1u) / (uint32_t)kSgnStreamRowsBlk);
                const dim3 block(kSgnStreamThreads);
#define V20_S4_STRM(MTV)                                                                          \
                do {                                                                              \
                    if (a_al16) iqr_s4_stream_nt_kernel<MTV, true, IS_TABLE><<<grid, block, 0, st>>>( \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL); \
                    else iqr_s4_stream_nt_kernel<MTV, false, IS_TABLE><<<grid, block, 0, st>>>(   \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL); \
                } while (0)
                if (M == 1u)      V20_S4_STRM(1);
                else if (M <= 2u) V20_S4_STRM(2);
                else              V20_S4_STRM(4);
#undef V20_S4_STRM
            }
        } else if (M <= 8u) {
            if (N <= 2048u) {
                const dim3 grid((N + 15u) / 16u, 1u);
                if (a_al16) iqr_s4_m16_kw_kernel<8, 16, 4, true, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
                else iqr_s4_m16_kw_kernel<8, 16, 4, false, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
            } else {
                const dim3 grid((N + 31u) / 32u, 1u);
                if (a_al16) iqr_s4_m16_kw_kernel<8, 32, 4, true, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
                else iqr_s4_m16_kw_kernel<8, 32, 4, false, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
            }
        } else if (M <= 32u || (M <= 64u && N <= 2048u)) {
            const uint32_t gy = (M + 15u) / 16u;
            if (N <= 2048u) {
                const dim3 grid((N + 15u) / 16u, gy);
                if (a_al16) iqr_s4_m16_kw_kernel<16, 16, 4, true, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
                else iqr_s4_m16_kw_kernel<16, 16, 4, false, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
            } else {
                const dim3 grid((N + 31u) / 32u, gy);
                if (a_al16) iqr_s4_m16_kw_kernel<16, 32, 4, true, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
                else iqr_s4_m16_kw_kernel<16, 32, 4, false, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
            }
        } else {
            const dim3 grid((N + (uint32_t)kSgnTN - 1u) / (uint32_t)kSgnTN, (M + 63u) / 64u);
            if (a_al16) iqr_s4_tiled_m64_kernel<true, IS_TABLE><<<grid, dim3(kSgnTileThreads), 0, st>>>(
                W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
            else iqr_s4_tiled_m64_kernel<false, IS_TABLE><<<grid, dim3(kSgnTileThreads), 0, st>>>(
                W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld, TBL);
        }
    } else if constexpr (B == 2u) {
        if (M <= 4u) {
            const uint32_t mt = (M == 1u) ? 1u : (M <= 2u ? 2u : 4u);
            const size_t lds_bytes = (size_t)mt * K;
            if (M >= 2u && lds_bytes <= 32768u) {
                const dim3 grid((N + (uint32_t)kSgnLdsRowsBlk - 1u) / (uint32_t)kSgnLdsRowsBlk);
                const dim3 block(kSgnLdsThreads);
#define V20_S2_LDS(MTV)                                                                           \
                do {                                                                              \
                    if (a_al16) iqr_s2_stream_nt_lds_kernel<MTV, true><<<grid, block, lds_bytes, st>>>( \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld); \
                    else iqr_s2_stream_nt_lds_kernel<MTV, false><<<grid, block, lds_bytes, st>>>( \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld); \
                } while (0)
                if (M <= 2u) V20_S2_LDS(2);
                else         V20_S2_LDS(4);
#undef V20_S2_LDS
            } else {
                const dim3 grid((N + (uint32_t)kSgnStreamRowsBlk - 1u) / (uint32_t)kSgnStreamRowsBlk);
                const dim3 block(kSgnStreamThreads);
#define V20_S2_STRM(MTV)                                                                          \
                do {                                                                              \
                    if (a_al16) iqr_s2_stream_nt_kernel<MTV, true><<<grid, block, 0, st>>>(       \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld); \
                    else iqr_s2_stream_nt_kernel<MTV, false><<<grid, block, 0, st>>>(             \
                        W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld); \
                } while (0)
                if (M == 1u)      V20_S2_STRM(1);
                else if (M <= 2u) V20_S2_STRM(2);
                else              V20_S2_STRM(4);
#undef V20_S2_STRM
            }
        } else if (M <= 16u) {
            const dim3 grid((N + (uint32_t)kSgnTN - 1u) / (uint32_t)kSgnTN, 1u);
            if (a_al16) iqr_s2_tiled_kernel<16, true, true><<<grid, dim3(kSgnTileThreads), 0, st>>>(
                W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld);
            else iqr_s2_tiled_kernel<16, false, true><<<grid, dim3(kSgnTileThreads), 0, st>>>(
                W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld);
        } else {
            const dim3 grid((N + (uint32_t)kSgnTN - 1u) / (uint32_t)kSgnTN, (M + 63u) / 64u);
            if (a_al16) iqr_s2_tiled_kernel<64, true, false><<<grid, dim3(kSgnTileThreads), 0, st>>>(
                W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld);
            else iqr_s2_tiled_kernel<64, false, false><<<grid, dim3(kSgnTileThreads), 0, st>>>(
                W, BS, A, AS, Y, (int)M, (int)N, (int)nkb, (int)a_ld, (int)sa_ld, (int)y_ld);
        }
    } else {
        static_assert(B == 3u, "kSigned/kTable fast path supports B in {2, 3, 4}");
        constexpr Form kT3Form{ kTable, 3u, 0u, 0u, 0u, kBf16, 0u, 0u };
        const uint32_t* TBL = IS_TABLE
            ? (const uint32_t*)(W + aux_off(kT3Form, (int64_t)N, (int64_t)K))
            : nullptr;
        if (M <= 8u && M >= 2u && N <= 8192u && nkb >= 12u && !(M > 4u && N >= 5120u && nkb >= 48u)) {
            /* NR=1 wave-private sA-LDS (+ Split-K for N <= 5120): kills 60-CU tail effect on
             * attn_k/v (N=512), ffn_down/ssm_out/attn_out (N=5120), attn_qg (6144), ssm_inz (8192). */
            const uint32_t n_tiles = N / 16u;
            const uint32_t mt = (M <= 2u) ? 2u : ((M <= 4u) ? 4u : 8u);
            uint32_t split_k = 1u;
            if (N <= 1024u && nkb >= 16u)      split_k = 4u;
            else if (N <= 5120u && nkb >= 48u) split_k = 2u;
            float* sk_p = nullptr;
            uint32_t* sk_c = nullptr;
            if (split_k > 1u &&
                !get_iqr_splitk_ws(st, Y, (size_t)n_tiles * split_k * (size_t)(16u * mt),
                                   (size_t)n_tiles, &sk_p, &sk_c)) {
                split_k = 1u;
            }
#define V20_S3_NR1_SA(MT_, KW_, SKB_)                                                             \
            do {                                                                                  \
                const dim3 grid(n_tiles, split_k);                                                \
                if (a_al16) iqr_s3_decode_nr1_sa_splitk_kernel<MT_, KW_, true, SKB_, IS_TABLE>    \
                    <<<grid, dim3((KW_) * kWave), 0, st>>>(                                       \
                        W, BS, A, AS, Y, sk_p, sk_c, M, N, nkb, split_k, a_ld, sa_ld, y_ld, TBL); \
                else iqr_s3_decode_nr1_sa_splitk_kernel<MT_, KW_, false, SKB_, IS_TABLE>          \
                    <<<grid, dim3((KW_) * kWave), 0, st>>>(                                       \
                        W, BS, A, AS, Y, sk_p, sk_c, M, N, nkb, split_k, a_ld, sa_ld, y_ld, TBL); \
            } while (0)
            if (split_k > 1u) {
                if (M <= 2u)      V20_S3_NR1_SA(2u, 2u, true);
                else if (M <= 4u) V20_S3_NR1_SA(4u, 2u, true);
                else              V20_S3_NR1_SA(8u, 2u, true);
            } else {
                if (M <= 2u)      V20_S3_NR1_SA(2u, 4u, false);
                else if (M <= 4u) V20_S3_NR1_SA(4u, 4u, false);
                else              V20_S3_NR1_SA(8u, 4u, false);
            }
#undef V20_S3_NR1_SA
        } else if (M <= 4u) {
            if (M >= 2u && nkb >= 8u) {
                const dim3 grid(((N / 16u) + 1u) / 2u);
#define V20_S3_NR2(MT_)                                                                           \
                do {                                                                              \
                    if (a_al16) iqr_s3_decode_nr2_kernel<MT_, true, IS_TABLE><<<grid, dim3(256u), 0, st>>>( \
                        W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);                      \
                    else iqr_s3_decode_nr2_kernel<MT_, false, IS_TABLE><<<grid, dim3(256u), 0, st>>>( \
                        W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);                      \
                } while (0)
                if (M <= 2u) V20_S3_NR2(2u);
                else         V20_S3_NR2(4u);
#undef V20_S3_NR2
            } else {
                const dim3 grid(N / 16u);
                const bool use_kw2 = (nkb < 8u);
#define V20_S3_DEC(MT_, KW_)                                                                      \
                do {                                                                              \
                    if (a_al16) iqr_s3_decode_kernel<MT_, KW_, true, IS_TABLE><<<grid, dim3(KW_ * kWave), 0, st>>>( \
                        W, BS, A, AS, Y, M, nkb, a_ld, sa_ld, y_ld, TBL);                         \
                    else iqr_s3_decode_kernel<MT_, KW_, false, IS_TABLE><<<grid, dim3(KW_ * kWave), 0, st>>>( \
                        W, BS, A, AS, Y, M, nkb, a_ld, sa_ld, y_ld, TBL);                         \
                } while (0)
#define V20_S3_DEC_M(MT_)                                                                         \
                do { if (use_kw2) V20_S3_DEC(MT_, 2u); else V20_S3_DEC(MT_, 4u); } while (0)
                if (M == 1u)      V20_S3_DEC_M(1u);
                else if (M <= 2u) V20_S3_DEC_M(2u);
                else              V20_S3_DEC_M(4u);
#undef V20_S3_DEC_M
#undef V20_S3_DEC
            }
        } else if (M <= 8u) {
            if (nkb >= 8u && N >= 1024u) {
                const dim3 grid(((N / 16u) + 1u) / 2u);
                if (a_al16) iqr_s3_decode_nr2_sa_kernel<8u, true, IS_TABLE><<<grid, dim3(256u), 0, st>>>(
                    W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);
                else iqr_s3_decode_nr2_sa_kernel<8u, false, IS_TABLE><<<grid, dim3(256u), 0, st>>>(
                    W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);
            } else {
                const dim3 grid((N + 15u) / 16u, 1u);
                if (a_al16) iqr_s3_m16_kw_kernel<8u, 16u, 4u, true, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);
                else iqr_s3_m16_kw_kernel<8u, 16u, 4u, false, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                    W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);
            }
        } else if (M <= 64u && N <= 1024u) {
            const uint32_t gy = (M + 15u) / 16u;
            const dim3 grid((N + 15u) / 16u, gy);
            if (a_al16) iqr_s3_m16_kw_kernel<16u, 16u, 4u, true, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);
            else iqr_s3_m16_kw_kernel<16u, 16u, 4u, false, IS_TABLE><<<grid, dim3(4u * kWave), 0, st>>>(
                W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);
        } else {
            const uint32_t tm = (M <= 16u) ? 16u : ((M <= 32u) ? 32u : ((M <= 48u) ? 48u : 64u));
            const uint32_t gx = (N + kIqrTN - 1u) / kIqrTN;
            const uint32_t gy = (M + tm - 1u) / tm;
            const uint32_t n_tiles = gx * gy;
            uint32_t split_k = 1u;
            if (M <= 64u) {
                if (N <= 2048u && nkb >= 24u)       split_k = 4u;
                else if (N <= 5120u && nkb >= 40u)  split_k = 4u;
                else if (N <= 5120u && nkb >= 24u)  split_k = 3u;
                else if (N <= 12288u && nkb >= 16u) split_k = 2u;
                else if (N <= 20480u && nkb >= 24u) split_k = (tm <= 32u) ? 3u : 2u;
            }

            float*    sk_partials = nullptr;
            uint32_t* sk_counters = nullptr;
            const bool use_sk = (split_k > 1u) &&
                get_iqr_splitk_ws(st, Y, (size_t)n_tiles * split_k * (size_t)tm * 64u, (size_t)n_tiles,
                                  &sk_partials, &sk_counters);
            const bool b_nt = (M <= 64u);
#define V20_S3_TILED_LAUNCH(TM_)                                                                  \
            do {                                                                                  \
                if (use_sk) {                                                                     \
                    const dim3 grid(gx, gy, split_k);                                             \
                    if (a_al16) iqr_s3_tiled_splitk_kernel<TM_, true, true, IS_TABLE><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                        W, BS, A, AS, Y, sk_partials, sk_counters, M, N, nkb, split_k, a_ld, sa_ld, y_ld, TBL); \
                    else iqr_s3_tiled_splitk_kernel<TM_, false, true, IS_TABLE><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                        W, BS, A, AS, Y, sk_partials, sk_counters, M, N, nkb, split_k, a_ld, sa_ld, y_ld, TBL); \
                } else {                                                                          \
                    const dim3 grid(gx, gy);                                                      \
                    if (a_al16 && b_nt) iqr_s3_tiled_kernel<TM_, true, true, IS_TABLE><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                        W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);                      \
                    else if (a_al16) iqr_s3_tiled_kernel<TM_, true, false, IS_TABLE><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                        W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);                      \
                    else if (b_nt) iqr_s3_tiled_kernel<TM_, false, true, IS_TABLE><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                        W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);                      \
                    else iqr_s3_tiled_kernel<TM_, false, false, IS_TABLE><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                        W, BS, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, TBL);                      \
                }                                                                                 \
            } while (0)
            if (tm == 16u)      V20_S3_TILED_LAUNCH(16u);
            else if (tm == 32u) V20_S3_TILED_LAUNCH(32u);
            else if (tm == 48u) V20_S3_TILED_LAUNCH(48u);
            else                V20_S3_TILED_LAUNCH(64u);
#undef V20_S3_TILED_LAUNCH
        }
    }
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

template <class F>
int iqr_dispatch_form(const uint8_t* W, const uint8_t* S, const int8_t* A, const float* AS,
                      uint16_t* Y, uint32_t M, uint32_t N, uint32_t nkb, uint32_t run_tiles,
                      uint32_t a_ld, uint32_t sa_ld, uint32_t y_ld, hipStream_t st) {
    if constexpr (F::KIND == kSigned) {
        (void)run_tiles;
        return iqr_dispatch_signed<F::B, false>(W, S, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, st);
    } else if constexpr (F::KIND == kTable && (F::B == 3u || F::B == 4u)) {
        (void)run_tiles;
        return iqr_dispatch_signed<F::B, true>(W, S, A, AS, Y, M, N, nkb, a_ld, sa_ld, y_ld, st);
    } else {
        if (M <= 4u) {
            const dim3 grid(N / 16u);
            const bool use_kw2 = (nkb < 8u);
#define V20_IQR_DEC(MT_, KW_)                                                                     \
            iqr_decode_kernel<F, MT_, KW_><<<grid, dim3(KW_ * kWave), 0, st>>>(                   \
                W, S, A, AS, Y, M, N, nkb, run_tiles, a_ld, sa_ld, y_ld)
#define V20_IQR_DEC_M(MT_)                                                                        \
            do { if (use_kw2) V20_IQR_DEC(MT_, 2u); else V20_IQR_DEC(MT_, 4u); } while (0)
            if (M == 1u)      V20_IQR_DEC_M(1u);
            else if (M <= 2u) V20_IQR_DEC_M(2u);
            else              V20_IQR_DEC_M(4u);
#undef V20_IQR_DEC_M
#undef V20_IQR_DEC
        } else if (M <= 16u) {
            const dim3 grid((N + kIqrTN - 1u) / kIqrTN, 1u);
            iqr_tiled_kernel<F, 16u><<<grid, dim3(kIqrTileThreads), 0, st>>>(
                W, S, A, AS, Y, M, N, nkb, run_tiles, a_ld, sa_ld, y_ld);
        } else {
            const dim3 grid((N + kIqrTN - 1u) / kIqrTN, (M + 63u) / 64u);
            iqr_tiled_kernel<F, 64u><<<grid, dim3(kIqrTileThreads), 0, st>>>(
                W, S, A, AS, Y, M, N, nkb, run_tiles, a_ld, sa_ld, y_ld);
        }
        return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
    }
}

/* ================================================================== IQR gated epilogue (M <= 16)
 *
 * Reads L2-hot [M, 2*n_half] bf16 gate_up scratch produced by the full-grid iqr_dispatch_form
 * (zero 60-CU tail imbalance!) and fuses SiLU(gate)*up + FWHT-128 + symmetric i8g quantisation.
 * Grid: ((ngrp + 1)/2, M), block: 64 (1 wave64 = 2 half-waves32 = 2 groups of 128 columns).
 */
__global__ __launch_bounds__(kWave) void iqr_gated_epilogue_kernel(
    const uint16_t* __restrict__ gu, uint8_t* __restrict__ Q, float* __restrict__ QS,
    uint16_t* __restrict__ O, uint32_t n_half, uint32_t ngrp,
    uint32_t gu_ld, uint32_t q_ld, uint32_t qs_ld, uint32_t o_ld, int q_align4) {
    const uint32_t half  = (uint32_t)threadIdx.x >> 5;
    const uint32_t hlane = (uint32_t)threadIdx.x & 31u;
    const uint32_t grp   = (uint32_t)blockIdx.x * 2u + half;
    const uint32_t m     = (uint32_t)blockIdx.y;
    if (grp >= ngrp) return;

    const uint16_t* gr = gu + (size_t)m * gu_ld;
    uint16_t*       orow = O ? (O + (size_t)m * o_ld) : nullptr;
    const uint32_t  c0 = grp * kBlock + hlane * 4u;

    const v20_u32x2 graw = *(const __attribute__((address_space(1))) v20_u32x2*)(gr + c0);
    const v20_u32x2 uraw = *(const __attribute__((address_space(1))) v20_u32x2*)(gr + n_half + c0);
    const uint16_t gs[4] = { (uint16_t)(graw.x & 0xffffu), (uint16_t)(graw.x >> 16),
                             (uint16_t)(graw.y & 0xffffu), (uint16_t)(graw.y >> 16) };
    const uint16_t us[4] = { (uint16_t)(uraw.x & 0xffffu), (uint16_t)(uraw.x >> 16),
                             (uint16_t)(uraw.y & 0xffffu), (uint16_t)(uraw.y >> 16) };

    float v[4];
    uint16_t hs[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float gf = bf16_to_f32(gs[j]);
        const float uf = bf16_to_f32(us[j]);
        hs[j] = f32_to_bf16((gf / (1.0f + expf(-gf))) * uf);
        v[j]  = bf16_to_f32(hs[j]);
    }
    if (orow) {
        orow[c0 + 0u] = hs[0]; orow[c0 + 1u] = hs[1];
        orow[c0 + 2u] = hs[2]; orow[c0 + 3u] = hs[3];
    }

    v20_fwht128_half32(v, (int)hlane);
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    am = v20_xor_max<32>(am);
    const float sc = (am > 0.0f) ? (am * (1.0f / 127.0f)) : 1.0f;
    if (hlane == 0u) QS[(size_t)m * qs_ld + grp] = sc;
    const float inv = 1.0f / sc;
    const uint32_t b0 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[0] * inv);
    const uint32_t b1 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[1] * inv);
    const uint32_t b2 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[2] * inv);
    const uint32_t b3 = (uint32_t)(uint8_t)f32_to_i8_sym_rtne(v[3] * inv);
    const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    uint8_t* dst = Q + (size_t)m * q_ld + c0;
    if (q_align4) {
        *(uint32_t*)dst = pk;
    } else {
        dst[0] = (uint8_t)b0; dst[1] = (uint8_t)b1; dst[2] = (uint8_t)b2; dst[3] = (uint8_t)b3;
    }
}

/* ================================================================== plain i8a8 / i8a8h kernels
 *
 * Row-major i8 weights [N, K] + bf16 [N, K/128] scales (container bytes directly, no relayout),
 * plain row-major i8 activations [M, K] + f32 [M, K/128] scales -> bf16 [M, N].
 */

constexpr int kI8StreamThreads = 256; /* 4 wave64s */
constexpr int kI8StreamWaves   = kI8StreamThreads / kWave;
constexpr int kI8StreamNR      = 2;
constexpr int kI8StreamRowsBlk = kI8StreamWaves * kI8StreamNR; /* 8 weight rows/block */

/* Zero-LDS wave64 NT streaming decode for plain i8a8 (M <= 4):
 * 8 lanes per 128B group (16B/lane) x 8 groups/wave64 = 1024B contiguous per wave64! */
template <int MT, bool A_ALIGN16, bool B_ALIGN16>
__global__ __launch_bounds__(kI8StreamThreads) void i8a8_stream_nt_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int sb_ld, int y_ld) {
    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid >> 6;
    const int q    = lane >> 3;          /* 0..7: group offset within 8-group stride */
    const int kl   = lane & 7;           /* 0..7: 16B word within 128B group */

    const int n0 = (int)blockIdx.x * kI8StreamRowsBlk + wave * kI8StreamNR;
    if (n0 >= N) return;
    const int n1 = (n0 + 1 < N) ? (n0 + 1) : n0;

    float acc0[MT], acc1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    const int8_t*   b0_base  = B  + (size_t)n0 * b_ld + (size_t)kl * 16;
    const int8_t*   b1_base  = B  + (size_t)n1 * b_ld + (size_t)kl * 16;
    const uint16_t* bs0_base = BS + (size_t)n0 * sb_ld;
    const uint16_t* bs1_base = BS + (size_t)n1 * sb_ld;

    for (int g = q; g < G; g += 8) {
        const v20_u32x4 b0 = load_i8x16<B_ALIGN16, true>(b0_base + (size_t)g * kBlock);
        const v20_u32x4 b1 = load_i8x16<B_ALIGN16, true>(b1_base + (size_t)g * kBlock);
        const float sb0 = (kl == 0) ? bf16_to_f32((uint16_t)ldg_u16(bs0_base + g)) : 0.0f;
        const float sb1 = (kl == 0) ? bf16_to_f32((uint16_t)ldg_u16(bs1_base + g)) : 0.0f;
        const size_t k_off = (size_t)g * kBlock + (size_t)kl * 16;

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int mr = (m < M) ? m : (M - 1);
            const v20_u32x4 av = load_i8x16<A_ALIGN16, false>(A + (size_t)mr * a_ld + k_off);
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
                const float sa = ldg_f32(AS + (size_t)mr * sa_ld + g);
                acc0[m] = acc0[m] + ((float)tot0 * sa) * sb0;
                acc1[m] = acc1[m] + ((float)tot1 * sa) * sb1;
            }
        }
    }

    /* Reduce the 8 group leaders (lanes 0, 8, 16, ..., 56) across the wave64. */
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

/* Fast tiled plain i8a8 kernel for 5 <= M <= 16:
 *   - TM = 16, TN in {32, 64}, KC = 64 (two halves per group of 128).
 *   - Stride-18 dword LDS rows (72B, 8-byte aligned) enable bank-conflict-free v20_u32x2
 *     ds_read_b64 with #pragma unroll over kc = 0..14 step 2 and hardware sdot4_i8x4.
 *   - NT loads for B (single M-tile -> B read once, avoids thrashing L2 with weight matrices).
 *   - TN = 32 (128 thr = 2 wave64s, V20_WAVES(4)) for N <= 8192 to saturate MI60's 60 CUs.
 *   - TN = 64 (256 thr = 4 wave64s, V20_WAVES(4)) for N > 8192.
 *   - Exact ascending-group f32 scaling matching libref bit-for-bit, 0 VGPR spills.
 */
constexpr int kI8M16Pad = 18; /* 16 dwords (64B) + 2 dwords: 8B-aligned, 0-conflict ds_read_b64 */

template <int TN, bool A_ALIGN16, bool B_ALIGN16>
__global__ __launch_bounds__(TN * 4) V20_WAVES(4) void i8a8_tiled_m16_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int sb_ld, int y_ld) {
    static_assert(TN == 32 || TN == 64, "TN must be 32 or 64");
    constexpr int NSTEP  = TN / 4;             /* 8 for TN=32, 16 for TN=64 */
    constexpr int CSHIFT = (TN == 32) ? 3 : 4; /* tr = tid >> CSHIFT, tc = tid & (NSTEP - 1) */

    __shared__ __align__(16) uint32_t sA[16][kI8M16Pad];
    __shared__ __align__(16) uint32_t sB[TN][kI8M16Pad];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> CSHIFT;          /* 0..15 */
    const int tc     = tid & (NSTEP - 1);      /* 0..7 (TN=32) or 0..15 (TN=64) */
    const int n0     = (int)blockIdx.x * TN;
    const int st_row = tid >> 2;               /* 0..31 (TN=32) or 0..63 (TN=64) */
    const int st_stp = tid & 3;                /* 0..3 (four 16B steps across KC=64) */

    float acc[4]   = { 0.0f, 0.0f, 0.0f, 0.0f };
    int32_t sub[4] = { 0, 0, 0, 0 };

    for (int g = 0; g < G; ++g) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const size_t k_base = (size_t)g * kBlock + (size_t)half * 64;

            if (st_row < 16) {
                v20_u32x4 av{ 0u, 0u, 0u, 0u };
                if (st_row < M) {
                    av = load_i8x16<A_ALIGN16, false>(
                        A + (size_t)st_row * a_ld + k_base + (size_t)st_stp * 16);
                }
                *(v20_u32x2*)(&sA[st_row][st_stp * 4 + 0]) = v20_u32x2{ av.x, av.y };
                *(v20_u32x2*)(&sA[st_row][st_stp * 4 + 2]) = v20_u32x2{ av.z, av.w };
            }

            const int bn = n0 + st_row;
            v20_u32x4 bv{ 0u, 0u, 0u, 0u };
            if (bn < N) {
                bv = load_i8x16<B_ALIGN16, true>(
                    B + (size_t)bn * b_ld + k_base + (size_t)st_stp * 16);
            }
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 0]) = v20_u32x2{ bv.x, bv.y };
            *(v20_u32x2*)(&sB[st_row][st_stp * 4 + 2]) = v20_u32x2{ bv.z, bv.w };

            __syncthreads();

#pragma unroll
            for (int kc = 0; kc < 16; kc += 2) {
                const v20_u32x2 af = *(const v20_u32x2*)(&sA[tr][kc]);
                v20_u32x2 bf[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    bf[j] = *(const v20_u32x2*)(&sB[tc + j * NSTEP][kc]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sub[j] = sdot4_i8x4(af.x, bf[j].x, sub[j]);
                    sub[j] = sdot4_i8x4(af.y, bf[j].y, sub[j]);
                }
            }
            __syncthreads();
        }

        const float sa = (tr < M) ? ldg_f32(AS + (size_t)tr * sa_ld + g) : 0.0f;
        float sb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * NSTEP;
            sb[j] = (n < N) ? bf16_to_f32((uint16_t)ldg_u16(BS + (size_t)n * sb_ld + g)) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[j] = acc[j] + ((float)sub[j] * sa) * sb[j];
            sub[j] = 0;
        }
    }

    if (tr < M) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * NSTEP;
            if (n < N) Y[(size_t)tr * y_ld + n] = f32_to_bf16(acc[j]);
        }
    }
}

/* Tiled plain i8a8 kernel (M > 4): TM in {16, 64}, TN = 64, KC = 64 (two halves per group of 128). */
constexpr int kI8TileThreads = 256;
constexpr int kI8TN          = 64;
constexpr int kI8TilePad     = 17; /* 16 dwords (64B) + 1 dword bank pad */

template <int TM, bool A_ALIGN16, bool B_ALIGN16>
__global__ __launch_bounds__(kI8TileThreads) V20_WAVES(2) void i8a8_tiled_kernel(
    const int8_t* __restrict__ A, const float* __restrict__ AS,
    const int8_t* __restrict__ B, const uint16_t* __restrict__ BS,
    uint16_t* __restrict__ Y, int M, int N, int G,
    int a_ld, int sa_ld, int b_ld, int sb_ld, int y_ld) {
    static_assert(TM == 16 || TM == 64, "TM must be 16 or 64");
    constexpr int MI = TM / 16;

    __shared__ uint32_t sA[TM][kI8TilePad];
    __shared__ uint32_t sB[kI8TN][kI8TilePad];

    const int tid    = (int)threadIdx.x;
    const int tr     = tid >> 4;
    const int tc     = tid & 15;
    const int m0     = (int)blockIdx.y * TM;
    const int n0     = (int)blockIdx.x * kI8TN;
    const int st_row = tid >> 2; /* 0..63 */
    const int st_stp = tid & 3;  /* 0..3 (four 16B steps across KC=64) */

    float acc[MI][4];
    int32_t sub[MI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[i][j] = 0.0f; sub[i][j] = 0; }
    }

    for (int g = 0; g < G; ++g) {
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
            const size_t k_base = (size_t)g * kBlock + (size_t)half * 64;

            if (st_row < TM) {
                const int am = m0 + st_row;
                if (am < M) {
                    const v20_u32x4 av = load_i8x16<A_ALIGN16, false>(
                        A + (size_t)am * a_ld + k_base + (size_t)st_stp * 16);
                    sA[st_row][st_stp * 4 + 0] = av.x;
                    sA[st_row][st_stp * 4 + 1] = av.y;
                    sA[st_row][st_stp * 4 + 2] = av.z;
                    sA[st_row][st_stp * 4 + 3] = av.w;
                } else {
                    sA[st_row][st_stp * 4 + 0] = 0u;
                    sA[st_row][st_stp * 4 + 1] = 0u;
                    sA[st_row][st_stp * 4 + 2] = 0u;
                    sA[st_row][st_stp * 4 + 3] = 0u;
                }
            }

            const int bn = n0 + st_row;
            if (bn < N) {
                const v20_u32x4 bv = load_i8x16<B_ALIGN16, false>(
                    B + (size_t)bn * b_ld + k_base + (size_t)st_stp * 16);
                sB[st_row][st_stp * 4 + 0] = bv.x;
                sB[st_row][st_stp * 4 + 1] = bv.y;
                sB[st_row][st_stp * 4 + 2] = bv.z;
                sB[st_row][st_stp * 4 + 3] = bv.w;
            } else {
                sB[st_row][st_stp * 4 + 0] = 0u;
                sB[st_row][st_stp * 4 + 1] = 0u;
                sB[st_row][st_stp * 4 + 2] = 0u;
                sB[st_row][st_stp * 4 + 3] = 0u;
            }
            __syncthreads();

#pragma unroll 1
            for (int kc = 0; kc < 16; ++kc) {
                uint32_t af[MI], bf[4];
#pragma unroll
                for (int i = 0; i < MI; ++i) af[i] = sA[tr + i * 16][kc];
#pragma unroll
                for (int j = 0; j < 4; ++j) bf[j] = sB[tc + j * 16][kc];
#pragma unroll
                for (int i = 0; i < MI; ++i) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) sub[i][j] = sdot4_i8x4(af[i], bf[j], sub[i][j]);
                }
            }
            __syncthreads();
        }

        float sa[MI], sb[4];
#pragma unroll
        for (int i = 0; i < MI; ++i) {
            const int m = m0 + tr + i * 16;
            sa[i] = (m < M) ? ldg_f32(AS + (size_t)m * sa_ld + g) : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + tc + j * 16;
            sb[j] = (n < N) ? bf16_to_f32((uint16_t)ldg_u16(BS + (size_t)n * sb_ld + g)) : 0.0f;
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

}  /* namespace */

/* ================================================================== exported entry points */

extern "C" int v20_rad_gemm_iqr(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "i8a8h") != 0 && std::strcmp(dt, "i8a8") != 0)
        return V20_NO(RAD_E_DTYPE);

    const RadTensor* A    = v20_opt(a, 0);
    const RadTensor* AS   = v20_opt(a, 1);
    const RadTensor* B    = v20_opt(a, 2);
    const RadTensor* BS   = v20_opt(a, 3);
    const RadTensor* Y    = v20_opt(a, 4);
    const RadTensor* ASUM = v20_opt(a, 5);
    const RadTensor* BREF = v20_opt(a, 6);
    if (!A || !AS || !B || !BS || !Y) return V20_NO(RAD_E_INVAL);
    if (v20_has(ASUM) || v20_has(BREF)) return V20_NO(RAD_E_DTYPE);

    if (!v20_is_i8(A) || !v20_is_f32(AS) || !v20_is_bf16(Y)) return V20_NO(RAD_E_DTYPE);
    if (!is_weight_dtype(B->dtype) || !is_scale_dtype(BS->dtype)) return V20_NO(RAD_E_DTYPE);
    const uint32_t wword = B->dtype & kWordMask;
    if ((BS->dtype & kWordMask) != wword) return V20_NO(RAD_E_DTYPE);
    if (B->rank != 2 || A->rank < 2 || AS->rank != 2 || Y->rank < 2) return V20_NO(RAD_E_SHAPE);

    const long long N = B->shape[0];
    const long long K = B->shape[1];
    if (N < 16 || (N % 16) != 0 || K < (long long)kBlock || (K % (long long)kBlock) != 0)
        return V20_NO(RAD_E_SHAPE);
    const long long gp = v20_geti_or(a, "group", 0);
    if (gp > 0 && gp != (long long)kBlock) return V20_NO(RAD_E_SHAPE);

    const long long ynel = v20_numel(Y);
    if (ynel < N || (ynel % N) != 0) return V20_NO(RAD_E_SHAPE);
    const long long M   = ynel / N;
    const long long nkb = K / (long long)kBlock;
    if (M < 1 || M > 0x7fffffffLL || N > 0x7fffffffLL || K > 0x7fffffffLL)
        return V20_NO(RAD_E_SHAPE);
    if (v20_numel(A) < M * K || AS->shape[0] < M || AS->shape[1] != nkb)
        return V20_NO(RAD_E_SHAPE);

    long long arows = 0, sarows = 0, yrows = 0;
    const long long a_ld  = v20_rows_pitch(A, K, &arows);
    const long long sa_ld = v20_rows_pitch(AS, nkb, &sarows);
    const long long y_ld  = v20_rows_pitch(Y, N, &yrows);
    if (a_ld < K || (a_ld % 4) != 0 || sa_ld < nkb || y_ld < N) return V20_NO(RAD_E_STRIDE);
    if (arows < M || sarows < M || yrows < M) return V20_NO(RAD_E_SHAPE);
    if (!v20_aligned(v20_p(A), 4) || !v20_aligned(v20_p(B), 256) || !v20_aligned(v20_p(BS), 16))
        return V20_NO(RAD_E_ALIGN);

    const Form f = form(wword);
    if (is_trellis(f.kind) && (f.lrun < 4u || (N % ((long long)1 << f.lrun)) != 0))
        return V20_NO(RAD_E_SHAPE);

    const uint32_t run_tiles = is_trellis(f.kind) ? ((1u << f.lrun) / 16u) : 1u;
    const uint32_t kw        = kernel_word(wword);
    const hipStream_t st     = (hipStream_t)stream;

    const uint8_t* Wp  = (const uint8_t*)v20_p(B);
    const uint8_t* Sp  = (const uint8_t*)v20_p(BS);
    const int8_t*  Ap  = (const int8_t*)v20_p(A);
    const float*   ASp = (const float*)v20_p(AS);
    uint16_t*      Yp  = (uint16_t*)v20_wp(Y);

#define V20_IQR_DISPATCH(k, b, lv, l, lrb, sc)                                                    \
    if (kw == IqrFormT<k, b, lv, l, lrb, sc>::kWord)                                              \
        return iqr_dispatch_form<IqrFormT<k, b, lv, l, lrb, sc>>(                                 \
            Wp, Sp, Ap, ASp, Yp, (uint32_t)M, (uint32_t)N, (uint32_t)nkb, run_tiles,              \
            (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)y_ld, st);
    V20_IQR_FORMS(V20_IQR_DISPATCH)
#undef V20_IQR_DISPATCH
    return V20_NO(RAD_E_UNSUPPORTED);
}

extern "C" int64_t v20_rad_gemm_iqr_gated_scratch(const RadArgs* a) {
    if (!a) return 0;
    long long M = v20_geti_or(a, "M", 0);
    long long N = v20_geti_or(a, "N", 0);
    const RadTensor* B = v20_opt(a, 2);
    const RadTensor* Q = v20_opt(a, 4);
    if (N <= 0 && B && B->rank == 2) N = B->shape[0];
    if (M <= 0 && Q && N > 0) M = v20_numel(Q) / (N / 2);
    if (M <= 0 || N <= 0) return 0;
    return ((M * N * 2LL) + 255LL) & ~255LL;
}

extern "C" int v20_rad_gemm_iqr_gated(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "i8a8h") != 0) return V20_NO(RAD_E_DTYPE);
    const char* act = v20_gets(a, "act");
    if (act && std::strcmp(act, "silu") != 0) return V20_NO(RAD_E_INVAL);

    const RadTensor* A  = v20_opt(a, 0);
    const RadTensor* AS = v20_opt(a, 1);
    const RadTensor* B  = v20_opt(a, 2);
    const RadTensor* BS = v20_opt(a, 3);
    const RadTensor* Q  = v20_opt(a, 4);
    const RadTensor* QS = v20_opt(a, 5);
    const RadTensor* O  = v20_opt(a, 6);
    if (!A || !AS || !B || !BS || !Q || !QS) return V20_NO(RAD_E_INVAL);

    if (!v20_is_i8(A) || !v20_is_f32(AS) || !v20_is_i8(Q) || !v20_is_f32(QS))
        return V20_NO(RAD_E_DTYPE);
    if (v20_has(O) && !v20_is_bf16(O)) return V20_NO(RAD_E_DTYPE);
    if (!is_weight_dtype(B->dtype) || !is_scale_dtype(BS->dtype)) return V20_NO(RAD_E_DTYPE);
    const uint32_t wword = B->dtype & kWordMask;
    if ((BS->dtype & kWordMask) != wword) return V20_NO(RAD_E_DTYPE);
    if (B->rank != 2 || A->rank < 2 || AS->rank != 2 || Q->rank < 2 || QS->rank != 2)
        return V20_NO(RAD_E_SHAPE);

    const long long N = B->shape[0];
    const long long K = B->shape[1];
    if (N < 256 || (N % 256) != 0 || K < 256 || (K % 256) != 0) return V20_NO(RAD_E_SHAPE);
    const long long gp = v20_geti_or(a, "group", 0);
    if (gp > 0 && gp != (long long)kBlock) return V20_NO(RAD_E_SHAPE);

    const long long n_half = N / 2;
    const long long ngrp   = n_half / (long long)kBlock;
    const long long nkb    = K / (long long)kBlock;
    const long long qnel   = v20_numel(Q);
    if (qnel < n_half || (qnel % n_half) != 0) return V20_NO(RAD_E_SHAPE);
    const long long M = qnel / n_half;
    if (M < 1 || M > 64 || N > 0x7fffffffLL || K > 0x7fffffffLL) return V20_NO(RAD_E_SHAPE);
    if (v20_numel(A) < M * K || AS->shape[0] < M || AS->shape[1] != nkb ||
        QS->shape[0] < M || QS->shape[1] != ngrp)
        return V20_NO(RAD_E_SHAPE);

    const long long need = ((M * N * 2LL) + 255LL) & ~255LL;
    if (!a->scratch || a->scratch_bytes < need) return V20_NO(RAD_E_SCRATCH);

    long long arows = 0, sarows = 0, qrows = 0, qsrows = 0, orows = 0;
    const long long a_ld  = v20_rows_pitch(A, K, &arows);
    const long long sa_ld = v20_rows_pitch(AS, nkb, &sarows);
    const long long q_ld  = v20_rows_pitch(Q, n_half, &qrows);
    const long long qs_ld = v20_rows_pitch(QS, ngrp, &qsrows);
    const long long o_ld  = v20_has(O) ? v20_rows_pitch(O, n_half, &orows) : n_half;
    if (a_ld < K || (a_ld % 4) != 0 || sa_ld < nkb || q_ld < n_half || qs_ld < ngrp ||
        (v20_has(O) && (o_ld < n_half || orows < M)))
        return V20_NO(RAD_E_STRIDE);
    if (arows < M || sarows < M || qrows < M || qsrows < M) return V20_NO(RAD_E_SHAPE);
    if (!v20_aligned(v20_p(A), 4) || !v20_aligned(v20_p(B), 256) || !v20_aligned(v20_p(BS), 16))
        return V20_NO(RAD_E_ALIGN);

    const Form f = form(wword);
    if (is_trellis(f.kind) && (f.lrun < 4u || (N % ((long long)1 << f.lrun)) != 0))
        return V20_NO(RAD_E_SHAPE);

    const uint32_t run_tiles = is_trellis(f.kind) ? ((1u << f.lrun) / 16u) : 1u;
    const uint32_t kw        = kernel_word(wword);
    const hipStream_t st     = (hipStream_t)stream;

    const uint8_t* Wp  = (const uint8_t*)v20_p(B);
    const uint8_t* Sp  = (const uint8_t*)v20_p(BS);
    const int8_t*  Ap  = (const int8_t*)v20_p(A);
    const float*   ASp = (const float*)v20_p(AS);
    uint8_t*  Qp  = (uint8_t*)v20_wp(Q);
    float*    QSp = (float*)v20_wp(QS);
    uint16_t* Op  = v20_has(O) ? (uint16_t*)v20_wp(O) : nullptr;
    const int q_align4 = (v20_aligned(Qp, 4) && ((q_ld % 4) == 0)) ? 1 : 0;

    /* Fast single-kernel fused path for kSigned i3 and kTable t3 (M in 2..256): eliminates BF16
     * scratch round-trip and the separate iqr_gated_epilogue_kernel launch across all FFN layers! */
    const bool is_s3 = (kw == IqrFormT<kSigned, 3u, 0u, 0u, 0u, kBf16>::kWord);
    const bool is_t3 = (kw == IqrFormT<kTable,  3u, 0u, 0u, 0u, kBf16>::kWord);
    constexpr Form kT3Form{ kTable, 3u, 0u, 0u, 0u, kBf16, 0u, 0u };
    const uint32_t* TBL = is_t3
        ? (const uint32_t*)(Wp + aux_off(kT3Form, (int64_t)N, (int64_t)K))
        : nullptr;
    if ((is_s3 || is_t3) && M >= 2 && M <= 8) {
        const uint32_t mt = (M <= 2) ? 2u : ((M <= 4) ? 4u : 8u);
        float* g_part = nullptr;
        uint32_t* g_ctr = nullptr;
        if (get_iqr_splitk_ws(st, Qp, (size_t)ngrp * (size_t)mt * 128u, (size_t)ngrp,
                              &g_part, &g_ctr)) {
            const bool a_al16 = ((((uintptr_t)Ap) & 15u) == 0u) && ((a_ld & 15u) == 0u);
            const dim3 grid((uint32_t)(n_half / 16));
#define V20_S3_GATED_FUSED_T(MT_, IST_)                                                           \
            do {                                                                                  \
                if (a_al16) iqr_s3_gated_fwht_kernel<MT_, true, IST_><<<grid, dim3(256u), 0, st>>>( \
                    Wp, (const uint16_t*)Sp, Ap, ASp, Qp, QSp, Op, g_part, g_ctr,                 \
                    (uint32_t)M, (uint32_t)n_half, (uint32_t)nkb,                                 \
                    (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)q_ld, (uint32_t)qs_ld,             \
                    (uint32_t)o_ld, q_align4, TBL);                                               \
                else iqr_s3_gated_fwht_kernel<MT_, false, IST_><<<grid, dim3(256u), 0, st>>>(     \
                    Wp, (const uint16_t*)Sp, Ap, ASp, Qp, QSp, Op, g_part, g_ctr,                 \
                    (uint32_t)M, (uint32_t)n_half, (uint32_t)nkb,                                 \
                    (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)q_ld, (uint32_t)qs_ld,             \
                    (uint32_t)o_ld, q_align4, TBL);                                               \
            } while (0)
#define V20_S3_GATED_FUSED(MT_)                                                                   \
            do { if (is_t3) V20_S3_GATED_FUSED_T(MT_, true); else V20_S3_GATED_FUSED_T(MT_, false); } while (0)
            if (M <= 2)      V20_S3_GATED_FUSED(2u);
            else if (M <= 4) V20_S3_GATED_FUSED(4u);
            else             V20_S3_GATED_FUSED(8u);
#undef V20_S3_GATED_FUSED
#undef V20_S3_GATED_FUSED_T
            return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
        }
    } else if ((is_s3 || is_t3) && M >= 9 && M <= 256) {
        const uint32_t tm = (M <= 16) ? 16u : ((M <= 32) ? 32u : ((M <= 48) ? 48u : 64u));
        const uint32_t gx = (uint32_t)(n_half / 32);
        const uint32_t gy = ((uint32_t)M + tm - 1u) / tm;
        const size_t n_tiles  = (size_t)gx * (size_t)gy;
        const size_t n_gtiles = (size_t)gy * (size_t)ngrp;
        uint32_t split_k = 1u;
        if (M <= 64 && nkb >= 24) {
            if (n_half <= 10240)      split_k = (tm <= 32u) ? 3u : 2u;
            else if (n_half <= 20480) split_k = 2u;
        }
        const size_t sk_floats = (split_k > 1u) ? (n_tiles * (size_t)split_k * (size_t)tm * 64u) : 0u;
        const size_t g_floats  = ((n_gtiles * (size_t)tm * 128u + 1u) / 2u + 3u) & ~(size_t)3u;
        const size_t need_ctrs = ((split_k > 1u) ? n_tiles : 0u) + n_gtiles;
        float* ws_f = nullptr;
        uint32_t* ws_c = nullptr;
        if (get_iqr_splitk_ws(st, Qp, sk_floats + g_floats, need_ctrs, &ws_f, &ws_c)) {
            float*    sk_part = (split_k > 1u) ? ws_f : nullptr;
            uint32_t* sk_ctr  = (split_k > 1u) ? ws_c : nullptr;
            uint16_t* g_part  = (uint16_t*)(ws_f + sk_floats);
            uint32_t* g_ctr   = ws_c + ((split_k > 1u) ? n_tiles : 0u);
            const bool a_al16 = ((((uintptr_t)Ap) & 15u) == 0u) && ((a_ld & 15u) == 0u);
            const dim3 grid(gx, gy, split_k);
#define V20_S3_TILED_GATED_T(TM_, SK_, IST_)                                                      \
            do {                                                                                  \
                if (a_al16) iqr_s3_tiled_gated_fwht_kernel<TM_, true, SK_, IST_><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                    Wp, (const uint16_t*)Sp, Ap, ASp, Qp, QSp, Op, sk_part, sk_ctr, g_part, g_ctr, \
                    (uint32_t)M, (uint32_t)n_half, (uint32_t)nkb, split_k,                        \
                    (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)q_ld, (uint32_t)qs_ld,             \
                    (uint32_t)o_ld, q_align4, TBL);                                               \
                else iqr_s3_tiled_gated_fwht_kernel<TM_, false, SK_, IST_><<<grid, dim3(kIqrTileThreads), 0, st>>>( \
                    Wp, (const uint16_t*)Sp, Ap, ASp, Qp, QSp, Op, sk_part, sk_ctr, g_part, g_ctr, \
                    (uint32_t)M, (uint32_t)n_half, (uint32_t)nkb, split_k,                        \
                    (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)q_ld, (uint32_t)qs_ld,             \
                    (uint32_t)o_ld, q_align4, TBL);                                               \
            } while (0)
#define V20_S3_TILED_GATED(TM_, SK_)                                                              \
            do { if (is_t3) V20_S3_TILED_GATED_T(TM_, SK_, true); else V20_S3_TILED_GATED_T(TM_, SK_, false); } while (0)
            if (split_k > 1u) {
                if (tm == 16u)      V20_S3_TILED_GATED(16u, true);
                else if (tm == 32u) V20_S3_TILED_GATED(32u, true);
                else if (tm == 48u) V20_S3_TILED_GATED(48u, true);
                else                V20_S3_TILED_GATED(64u, true);
            } else {
                if (tm == 16u)      V20_S3_TILED_GATED(16u, false);
                else if (tm == 32u) V20_S3_TILED_GATED(32u, false);
                else if (tm == 48u) V20_S3_TILED_GATED(48u, false);
                else                V20_S3_TILED_GATED(64u, false);
            }
#undef V20_S3_TILED_GATED
#undef V20_S3_TILED_GATED_T
            return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
        }
    }

    uint16_t*      Yp  = (uint16_t*)a->scratch;

    int rc = RAD_E_UNSUPPORTED;
#define V20_IQR_GATED_DISPATCH(k, b, lv, l, lrb, sc)                                                  else if (kw == IqrFormT<k, b, lv, l, lrb, sc>::kWord)                                                 rc = iqr_dispatch_form<IqrFormT<k, b, lv, l, lrb, sc>>(                                               Wp, Sp, Ap, ASp, Yp, (uint32_t)M, (uint32_t)N, (uint32_t)nkb, run_tiles,                          (uint32_t)a_ld, (uint32_t)sa_ld, (uint32_t)N, st);
    if (false) {}
    V20_IQR_FORMS(V20_IQR_GATED_DISPATCH)
#undef V20_IQR_GATED_DISPATCH
    if (rc != RAD_OK) return V20_NO(rc);

    const dim3 egrid((unsigned)((ngrp + 1) / 2), (unsigned)M);
    iqr_gated_epilogue_kernel<<<egrid, dim3(kWave), 0, st>>>(
        Yp, Qp, QSp, Op, (uint32_t)n_half, (uint32_t)ngrp,
        (uint32_t)N, (uint32_t)q_ld, (uint32_t)qs_ld, (uint32_t)o_ld, q_align4);
    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}

extern "C" int v20_rad_gemm_i8a8(const RadArgs* a, RadStream stream) {
    if (!a) return V20_NO(RAD_E_INVAL);
    const char* dt = v20_gets(a, "dtype");
    if (dt && std::strcmp(dt, "i8a8") != 0 && std::strcmp(dt, "i8a8h") != 0)
        return V20_NO(RAD_E_DTYPE);

    const RadTensor* A    = v20_opt(a, 0);
    const RadTensor* AS   = v20_opt(a, 1);
    const RadTensor* B    = v20_opt(a, 2);
    const RadTensor* BS   = v20_opt(a, 3);
    const RadTensor* Y    = v20_opt(a, 4);
    const RadTensor* ASUM = v20_opt(a, 5);
    const RadTensor* BREF = v20_opt(a, 6);
    if (!A || !AS || !B || !BS || !Y) return V20_NO(RAD_E_INVAL);
    if (v20_has(ASUM) || v20_has(BREF)) return V20_NO(RAD_E_DTYPE);

    if (!v20_is_i8(A) || !v20_is_f32(AS) || !v20_is_i8(B) || !v20_is_bf16(BS) || !v20_is_bf16(Y))
        return V20_NO(RAD_E_DTYPE);

    const long long N = v20_geti_or(a, "N", B->rank >= 2 ? v20_dim(B, (int)B->rank - 2) : 0);
    const long long K = v20_geti_or(a, "K", B->rank >= 2 ? v20_dim(B, (int)B->rank - 1) : 0);
    if (N < 1 || K < (long long)kBlock || (K % (long long)kBlock) != 0)
        return V20_NO(RAD_E_SHAPE);
    const long long gp = v20_geti_or(a, "group", 0);
    if (gp > 0 && gp != (long long)kBlock) return V20_NO(RAD_E_SHAPE);

    const long long ynel = v20_numel(Y);
    if (ynel < N || (ynel % N) != 0) return V20_NO(RAD_E_SHAPE);
    const long long M = ynel / N;
    const long long G = K / (long long)kBlock;
    if (M < 1 || M > 0x7fffffffLL || N > 0x7fffffffLL || K > 0x7fffffffLL)
        return V20_NO(RAD_E_SHAPE);
    if (v20_numel(A) < M * K || v20_numel(AS) < M * G || v20_numel(B) < N * K ||
        v20_numel(BS) < N * G)
        return V20_NO(RAD_E_SHAPE);

    long long arows = 0, sarows = 0, brows = 0, sbrows = 0, yrows = 0;
    const long long a_ld  = v20_rows_pitch(A, K, &arows);
    const long long sa_ld = v20_rows_pitch(AS, G, &sarows);
    const long long b_ld  = v20_rows_pitch(B, K, &brows);
    const long long sb_ld = v20_rows_pitch(BS, G, &sbrows);
    const long long y_ld  = v20_rows_pitch(Y, N, &yrows);
    if (a_ld < K || (a_ld % 4) != 0 || sa_ld < G || b_ld < K || (b_ld % 4) != 0 ||
        sb_ld < G || y_ld < N)
        return V20_NO(RAD_E_STRIDE);
    if (arows < M || sarows < M || brows < N || sbrows < N || yrows < M)
        return V20_NO(RAD_E_SHAPE);
    if (!v20_aligned(v20_p(A), 4) || !v20_aligned(v20_p(B), 4)) return V20_NO(RAD_E_ALIGN);

    const bool a_al16 = v20_aligned(v20_p(A), 16) && ((a_ld % 16) == 0);
    const bool b_al16 = v20_aligned(v20_p(B), 16) && ((b_ld % 16) == 0);
    const hipStream_t st = (hipStream_t)stream;

    const int8_t*   Ap  = (const int8_t*)v20_p(A);
    const float*    ASp = (const float*)v20_p(AS);
    const int8_t*   Bp  = (const int8_t*)v20_p(B);
    const uint16_t* BSp = (const uint16_t*)v20_p(BS);
    uint16_t*       Yp  = (uint16_t*)v20_wp(Y);

    if (M <= 4) {
        const dim3 grid((unsigned)((N + kI8StreamRowsBlk - 1) / kI8StreamRowsBlk));
        const dim3 block(kI8StreamThreads);
#define V20_I8_STRM_AL(MTV, AA, BA)                                                               \
        i8a8_stream_nt_kernel<MTV, AA, BA><<<grid, block, 0, st>>>(                               \
            Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                                         \
            (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld)
#define V20_I8_STRM(MTV)                                                                          \
        do {                                                                                      \
            if (a_al16 && b_al16)      V20_I8_STRM_AL(MTV, true, true);                           \
            else if (a_al16)           V20_I8_STRM_AL(MTV, true, false);                          \
            else if (b_al16)           V20_I8_STRM_AL(MTV, false, true);                          \
            else                       V20_I8_STRM_AL(MTV, false, false);                         \
        } while (0)
        if (M == 1)      V20_I8_STRM(1);
        else if (M <= 2) V20_I8_STRM(2);
        else             V20_I8_STRM(4);
#undef V20_I8_STRM
#undef V20_I8_STRM_AL
    } else if (M <= 16) {
#define V20_I8_M16_AL(TNV, AA, BA)                                                                \
        i8a8_tiled_m16_kernel<TNV, AA, BA><<<grid, block, 0, st>>>(                               \
            Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                                         \
            (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld)
#define V20_I8_M16(TNV)                                                                           \
        do {                                                                                      \
            const dim3 grid((unsigned)((N + (TNV) - 1) / (TNV)), 1u);                             \
            const dim3 block((unsigned)((TNV) * 4));                                              \
            if (a_al16 && b_al16)      V20_I8_M16_AL(TNV, true, true);                            \
            else if (a_al16)           V20_I8_M16_AL(TNV, true, false);                           \
            else if (b_al16)           V20_I8_M16_AL(TNV, false, true);                           \
            else                       V20_I8_M16_AL(TNV, false, false);                          \
        } while (0)
        if (N <= 8192) V20_I8_M16(32);
        else           V20_I8_M16(64);
#undef V20_I8_M16
#undef V20_I8_M16_AL
    } else {
        const dim3 grid((unsigned)((N + kI8TN - 1) / kI8TN), (unsigned)((M + 63) / 64));
        const dim3 block(kI8TileThreads);
#define V20_I8_TILE_AL(TMV, AA, BA)                                                               \
        i8a8_tiled_kernel<TMV, AA, BA><<<grid, block, 0, st>>>(                                   \
            Ap, ASp, Bp, BSp, Yp, (int)M, (int)N, (int)G,                                         \
            (int)a_ld, (int)sa_ld, (int)b_ld, (int)sb_ld, (int)y_ld)
#define V20_I8_TILE(TMV)                                                                          \
        do {                                                                                      \
            if (a_al16 && b_al16)      V20_I8_TILE_AL(TMV, true, true);                           \
            else if (a_al16)           V20_I8_TILE_AL(TMV, true, false);                          \
            else if (b_al16)           V20_I8_TILE_AL(TMV, false, true);                          \
            else                       V20_I8_TILE_AL(TMV, false, false);                         \
        } while (0)
        V20_I8_TILE(64);
#undef V20_I8_TILE
#undef V20_I8_TILE_AL
    }

    return hipGetLastError() == hipSuccess ? RAD_OK : V20_NO(RAD_E_DEVICE);
}
