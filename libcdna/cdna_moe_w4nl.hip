/* cdna_moe_w4nl.hip -- `moe_gemm_q` over Qwen4's codebook experts (dtype w4nl64a8i8h, w4nl32a8i8h)
 * for AMD CDNA1 (gfx908, Instinct MI100, Wave64).
 *
 *   y[i, n] = sum over k of table[code_e(n, k)] * a[row(i), k], scaled per weight group (an E4M3
 *             scale per 64 or 32 of K times the fixed `scale.1`) and per activation group (f32 per
 *             128 of K), e the expert whose offset range holds i
 *
 * The experts are u4 codes into a 16-level f32 table (libquant's w4nl, every level exact in E4M3
 * and so in f16), stored rotated by a 128-wide Hadamard along K; the activation is int8 from
 * had_quant_act_i8g in the same rotated basis, so the product is a plain dot. Expert e is entry
 * e / 2 of the even (`w`) or odd (`w_odd`) table, each entry the joined `codes,table` form of
 * abi/rad_planes.h, its scales the joined `scale,scale.1` form.
 *
 * Arithmetic: a byte of two codes becomes an f16 pair through a 256-entry LDS table, an int8 pair
 * becomes an f16 pair exactly (biased by 1152, a subtract), and v_dot2_f32_f16 accumulates in f32
 * -- every product exact. A lane's 32 codes (16 bytes) sit inside one weight group and one
 * activation group, so its partial takes both scales once: acc += partial * (s_w * s_a). The
 * reference scales each 64-group sum, so the two differ in the last bits only.
 *
 * Grid: one block a (column tile, expert). LPR lanes share a weight row (LPR = K / 32, at most 64),
 * a wave holds 4 rows per LPR group, and the expert's activation rows go through 4 at a time
 * against the same weights (re-read from L1/L2 after the first pass).
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"
#include "rad_planes.h"

namespace {

constexpr int kNW = 4;      /* weight rows a lane group holds */
constexpr int kRG = 4;      /* activation rows a pass */
constexpr int kTPB = 4;     /* row tiles a block */

__device__ __forceinline__ uint16_t to_bf16(float f)
{
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

/* A role's first 8 bytes as one word against a name with its NUL ("codes\0", "scale.1\0", ...). */
__device__ __forceinline__ bool role_is(const char* r, uint64_t name, int len_with_nul)
{
    uint64_t w;
    __builtin_memcpy(&w, r, 8);
    const uint64_t mask = len_with_nul >= 8 ? ~0ull : (1ull << (8 * len_with_nul)) - 1ull;
    return (w & mask) == name;
}
constexpr uint64_t kRoleCodes = 0x7365646f63ull, kRoleTable = 0x656c626174ull,
                   kRoleScale = 0x656c616373ull, kRoleScale1 = 0x312e656c616373ull;

struct CbExpert {
    const uint8_t* codes;
    long long      code_row;
    const float*   table;
    const uint8_t* scale;
    long long      scale_row;
    float          mul;
    int            ok;
};

/* hwb, hsb: where the headers are read (wb, sb themselves, or block-local copies of them). */
__device__ void cb_resolve(const uint8_t* wb, const uint8_t* sb, CbExpert& x,
                           const uint8_t* hwb = nullptr, const uint8_t* hsb = nullptr)
{
    x.ok = 0;
    if (!wb || !sb) return;
    if (!hwb) hwb = wb;
    if (!hsb) hsb = sb;
    const RadPlanesHeader* hw = (const RadPlanesHeader*)hwb;
    const RadPlanesHeader* hs = (const RadPlanesHeader*)hsb;
    if (hw->magic != RAD_PLANES_MAGIC || hs->magic != RAD_PLANES_MAGIC) return;
    int got = 0;
    const RadPlanesEntry* ew = (const RadPlanesEntry*)(hwb + sizeof(RadPlanesHeader));
    for (int i = 0; i < hw->n_planes && i < 4; ++i) {
        if (role_is(ew[i].role, kRoleCodes, 6)) { x.codes = wb + ew[i].offset; x.code_row = ew[i].row_bytes; got |= 1; }
        else if (role_is(ew[i].role, kRoleTable, 6)) { x.table = (const float*)(wb + ew[i].offset); got |= 2; }
    }
    const RadPlanesEntry* es = (const RadPlanesEntry*)(hsb + sizeof(RadPlanesHeader));
    for (int i = 0; i < hs->n_planes && i < 4; ++i) {
        if (role_is(es[i].role, kRoleScale, 6)) { x.scale = sb + es[i].offset; x.scale_row = es[i].row_bytes; got |= 4; }
        else if (role_is(es[i].role, kRoleScale1, 8)) { __builtin_memcpy(&x.mul, sb + es[i].offset, 4); got |= 8; }
    }
    x.ok = got == 15;
}

/* The two headers (and the four entries cb_resolve reads) copied into LDS in one trip by the
 * whole block, so thread 0 parses them there: walking them in global memory is a chain of
 * dependent byte loads, ~10 us an expert. A joined expert is megabytes, far past these 360 bytes. */
constexpr int kHdrWords = (int)((sizeof(RadPlanesHeader) + 4 * sizeof(RadPlanesEntry) + 3) / 4);
static_assert(kHdrWords <= 128, "two headers a 256-thread block");
struct __attribute__((aligned(8))) CbHdrs {
    uint32_t w[kHdrWords + (kHdrWords & 1)], s[kHdrWords + (kHdrWords & 1)];
};
__device__ __forceinline__ void cb_fetch_headers(const uint8_t* wb, const uint8_t* sb, CbHdrs& h, int tid)
{
    if (tid < kHdrWords) { if (wb) h.w[tid] = ((const uint32_t*)wb)[tid]; }
    else if (tid >= 128 && tid < 128 + kHdrWords) { if (sb) h.s[tid - 128] = ((const uint32_t*)sb)[tid - 128]; }
}

/* int8 x4 (one u32) -> two f16 pairs, exact: (b + 128) | 0x6400 is 1024 + b + 128 in f16. */
__device__ __forceinline__ void i8x4_to_f16x2(uint32_t v, uint32_t& lo, uint32_t& hi)
{
    const uint32_t u = v ^ 0x80808080u;                        /* b + 128 per byte */
    const uint32_t p0 = (u & 0xffu) | ((u & 0xff00u) << 8);    /* bytes 0, 1 */
    const uint32_t p1 = ((u >> 16) & 0xffu) | ((u >> 8) & 0xff0000u);
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    h2 a, b;
    const uint32_t q0 = p0 | 0x64006400u, q1 = p1 | 0x64006400u;
    __builtin_memcpy(&a, &q0, 4);
    __builtin_memcpy(&b, &q1, 4);
    const h2 bias = { (_Float16)1152.0f, (_Float16)1152.0f };
    a = a - bias;
    b = b - bias;
    __builtin_memcpy(&lo, &a, 4);
    __builtin_memcpy(&hi, &b, 4);
}

/* Once a call: each active expert's planes resolved and its byte -> f16-pair LUT built, in a
 * compact list (slot = the number of active experts below it), so the GEMM's blocks start from a
 * plain load and its grid spans min(n_expert, T) slots rather than every expert. */
__global__ void __launch_bounds__(256)
moe_prep_kernel(const uint8_t* const* __restrict__ W0, const uint8_t* const* __restrict__ S0,
                const uint8_t* const* __restrict__ W1, const uint8_t* const* __restrict__ S1,
                const int32_t* __restrict__ off, int ne, int32_t* __restrict__ cnt,
                int32_t* __restrict__ list, CbExpert* __restrict__ exs, uint32_t* __restrict__ luts)
{
    __shared__ int red[4];
    __shared__ CbExpert s_x;
    __shared__ CbHdrs s_h;
    const int e = (int)blockIdx.x, tid = (int)threadIdx.x;
    /* The headers go out with the offsets; an idle expert's are a few hundred wasted bytes. */
    const bool odd = (e & 1) != 0;
    const uint8_t* wb = (odd ? W1 : W0)[e >> 1];
    const uint8_t* sb = (odd ? S1 : S0)[e >> 1];
    cb_fetch_headers(wb, sb, s_h, tid);
    const bool live = off[e + 1] > off[e];
    if (!live && e != ne - 1) return;
    int below = 0;
    for (int i = tid; i < e; i += 256) below += off[i + 1] > off[i] ? 1 : 0;
    for (int o = 32; o; o >>= 1) below += __shfl_xor(below, o);
    if ((tid & 63) == 0) red[tid >> 6] = below;
    __syncthreads();
    below = red[0] + red[1] + red[2] + red[3];
    if (e == ne - 1 && tid == 0) *cnt = below + (live ? 1 : 0);
    if (!live) return;
    if (tid == 0) {
        cb_resolve(wb, sb, s_x, (const uint8_t*)s_h.w, (const uint8_t*)s_h.s);
        exs[below] = s_x;
        list[below] = e;
    }
    __syncthreads();
    if (!s_x.ok) return;
    const float lo = s_x.table[tid & 15], hi = s_x.table[tid >> 4];
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const h2 v = { (_Float16)lo, (_Float16)hi };
    uint32_t u;
    __builtin_memcpy(&u, &v, 4);
    luts[(long long)below * 256 + tid] = u;
}

/* ------------------------------------------------------------------ the decode path
 *
 * Few rows an expert (decode, MTP verify): moe_prep3_kernel writes each active expert's resolved
 * planes, row range and LUT into its compact slot, and marks the slots past the active count by an
 * empty range; moe_w4nl_dec_kernel then starts every block from its slot record and LUT in one
 * trip. A lane group of LPR lanes covers K (K == LPR * 32: one 32-wide span a lane) for RW weight
 * rows, all their code loads in flight before the LUT's barrier, and the expert's activation rows
 * go one at a time, the next row's loads issued ahead of this row's arithmetic. One row a pass
 * keeps the kernel near 80 VGPRs: three waves a SIMD (gfx908 runs one wave over 128). The
 * per-lane arithmetic and the reduction order are moe_w4nl_kernel's: the same bits. */
struct CbSlot {
    CbExpert x;
    int r0, r1;
};

__global__ void __launch_bounds__(256)
moe_prep3_kernel(const uint8_t* const* __restrict__ W0, const uint8_t* const* __restrict__ S0,
                 const uint8_t* const* __restrict__ W1, const uint8_t* const* __restrict__ S1,
                 const int32_t* __restrict__ off, int ne, int nslots, CbSlot* __restrict__ exs,
                 uint32_t* __restrict__ luts, uint16_t* __restrict__ Y, long long ldy, int N, int T)
{
    __shared__ int red[4];
    __shared__ CbSlot s_x;
    __shared__ CbHdrs s_h;
    const int e = (int)blockIdx.x, tid = (int)threadIdx.x;
    const int r0 = off[e], r1 = off[e + 1];
    /* The headers go out with the offsets; an idle expert's are a few hundred wasted bytes. */
    const bool odd = (e & 1) != 0;
    const uint8_t* wb = (odd ? W1 : W0)[e >> 1];
    const uint8_t* sb = (odd ? S1 : S0)[e >> 1];
    cb_fetch_headers(wb, sb, s_h, tid);
    const bool live = r1 > r0;
    if (!live && e != ne - 1) return;
    int below = 0;
    for (int i = tid; i < e; i += 256) below += off[i + 1] > off[i] ? 1 : 0;
    for (int o = 32; o; o >>= 1) below += __shfl_xor(below, o);
    if ((tid & 63) == 0) red[tid >> 6] = below;
    __syncthreads();
    below = red[0] + red[1] + red[2] + red[3];
    if (e == ne - 1) {
        const int cnt = below + (live ? 1 : 0);
        for (int sl = cnt + tid; sl < nslots; sl += 256) { exs[sl].r0 = 0; exs[sl].r1 = 0; }
        /* moe_zero_tail_kernel's work: the rows past the routed ones, which no slot writes. */
        for (int i = off[ne]; i < T; ++i)
            for (int n = tid; n < N; n += 256) Y[(long long)i * ldy + n] = 0;
    }
    if (!live) return;
    if (tid == 0) {
        cb_resolve(wb, sb, s_x.x, (const uint8_t*)s_h.w, (const uint8_t*)s_h.s);
        s_x.r0 = r0;
        s_x.r1 = s_x.x.ok ? r1 : r0;   /* an expert that does not resolve writes no rows */
        exs[below] = s_x;
    }
    __syncthreads();
    if (!s_x.x.ok) return;
    const float lo = s_x.x.table[tid & 15], hi = s_x.x.table[tid >> 4];
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const h2 v = { (_Float16)lo, (_Float16)hi };
    uint32_t u;
    __builtin_memcpy(&u, &v, 4);
    luts[(long long)below * 256 + tid] = u;
}

template <int LPR, int RW, bool SORTED_A, int WG>
__global__ void __launch_bounds__(256)
moe_w4nl_dec_kernel(const int8_t* __restrict__ A, long long lda, const float* __restrict__ AS,
                    long long ldas, const int32_t* __restrict__ sorted, uint16_t* __restrict__ Y,
                    long long ldy, int N, int top_k, int AR, const CbSlot* __restrict__ exs,
                    const uint32_t* __restrict__ luts)
{
    constexpr int NB = 4 * (64 / LPR) * RW;   /* weight rows a block */
    __shared__ uint32_t lut[256];

    const int slot = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if ((int)blockIdx.x * NB >= N) return;
    const CbSlot X = exs[slot];
    const uint32_t lv = luts[(long long)slot * 256 + tid];
    if (X.r1 <= X.r0) return;
    const int lane = tid & 63, wv = tid >> 6;
    const int sub = lane / LPR, kl = lane % LPR;
    const int nb0 = (int)blockIdx.x * NB + (wv * (64 / LPR) + sub) * RW;
    const int k0 = kl * 32;

    uint4 raw[RW];
    uint8_t sb[RW];
#pragma unroll
    for (int j = 0; j < RW; ++j) {
        const int n = min(nb0 + j, N - 1);
        raw[j] = *(const uint4*)(X.x.codes + (long long)n * X.x.code_row + (k0 >> 1));
        sb[j] = X.x.scale[(long long)n * X.x.scale_row + k0 / WG];
    }
    auto arow_of = [&](int i) -> long long {
        const int f = sorted[i];
        long long ar = -1;
        if (f >= 0) {
            ar = SORTED_A ? (long long)i : (long long)(f / top_k);
            if (ar >= AR) ar = -1;
        }
        return ar;
    };
    long long ar = arow_of(X.r0);
    uint4 a0 = { 0, 0, 0, 0 }, a1 = { 0, 0, 0, 0 };
    float sa = 0.f;
    if (ar >= 0) {
        const int8_t* ap = A + ar * lda + k0;
        a0 = *(const uint4*)ap;
        a1 = *(const uint4*)(ap + 16);
        sa = AS[ar * ldas + (k0 >> 7)];
    }
    lut[tid] = lv;
    __syncthreads();
    float sw[RW];
#pragma unroll
    for (int j = 0; j < RW; ++j) sw[j] = e4m3_to_f32(sb[j]) * X.x.mul;

    for (int i = X.r0; i < X.r1; ++i) {
        uint32_t af[16];
        {
            const uint32_t aw[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
#pragma unroll
            for (int q = 0; q < 8; ++q) i8x4_to_f16x2(aw[q], af[2 * q], af[2 * q + 1]);
        }
        const long long arc = ar;
        const float sac = sa;
        if (i + 1 < X.r1) {
            ar = arow_of(i + 1);
            if (ar >= 0) {
                const int8_t* ap = A + ar * lda + k0;
                a0 = *(const uint4*)ap;
                a1 = *(const uint4*)(ap + 16);
                sa = AS[ar * ldas + (k0 >> 7)];
            }
        }
        float acc[RW];
#pragma unroll
        for (int j = 0; j < RW; ++j) {
            const uint32_t cw[4] = { raw[j].x, raw[j].y, raw[j].z, raw[j].w };
            float p = 0.0f;
#pragma unroll
            for (int b = 0; b < 16; ++b)
                p = dot2_f16x2(lut[(cw[b >> 2] >> (8 * (b & 3))) & 0xffu], af[b], p);
            acc[j] = arc < 0 ? 0.f : fmaf(p, sw[j] * sac, 0.0f);
        }
#pragma unroll
        for (int j = 0; j < RW; ++j) {
            float v = acc[j];
            if constexpr (LPR >= 64) v += cdna_xor_lane<32>(v);
            if constexpr (LPR >= 32) v += cdna_xor_lane<16>(v);
            if constexpr (LPR >= 16) v += cdna_xor_lane<8>(v);
            if constexpr (LPR >= 8)  v += cdna_xor_lane<4>(v);
            if constexpr (LPR >= 4)  v += cdna_xor_lane<2>(v);
            if constexpr (LPR >= 2)  v += cdna_xor_lane<1>(v);
            acc[j] = v;
        }
        if (kl == 0) {
#pragma unroll
            for (int j = 0; j < RW; ++j) {
                const int n = nb0 + j;
                if (n < N) Y[(long long)i * ldy + n] = arc < 0 ? (uint16_t)0 : to_bf16(acc[j]);
            }
        }
    }
}

inline size_t mw_align(size_t b) { return (b + 255) & ~(size_t)255; }
inline size_t mw_scratch(long long ne)
{
    return mw_align(4) + mw_align((size_t)ne * 4) + mw_align((size_t)ne * sizeof(CbSlot)) +
           mw_align((size_t)ne * 1024);
}

template <int LPR, bool SORTED_A, int WG, int TPB = kTPB>
__global__ void __launch_bounds__(256)
moe_w4nl_kernel(const int8_t* __restrict__ A, long long lda, const float* __restrict__ AS,
                long long ldas, const uint8_t* const* __restrict__ W0,
                const uint8_t* const* __restrict__ S0, const uint8_t* const* __restrict__ W1,
                const uint8_t* const* __restrict__ S1, const int32_t* __restrict__ sorted,
                const int32_t* __restrict__ off, uint16_t* __restrict__ Y, long long ldy, int N,
                int K, int top_k, int AR, const int32_t* __restrict__ cnt,
                const int32_t* __restrict__ list, const CbExpert* __restrict__ exs,
                const uint32_t* __restrict__ luts)
{
    constexpr int NSUB = 64 / LPR;
    constexpr int NB   = 4 * NSUB * kNW;                       /* weight rows a block */
    __shared__ uint32_t lut[256];

    const int slot = (int)blockIdx.y;
    if (slot >= *cnt) return;
    const int e = list[slot];
    const int r0 = off[e], r1 = off[e + 1];
    const int tid = (int)threadIdx.x;
    lut[tid] = luts[(long long)slot * 256 + tid];
    __syncthreads();
    const CbExpert x = exs[slot];
    if (!x.ok) return;

    const int lane = tid & 63, wv = tid >> 6;
    const int sub = lane / LPR, kl = lane % LPR;

    float sw[kNW];
    for (int tile = 0; tile < TPB; ++tile) {
    const int nb0 = ((int)blockIdx.x * TPB + tile) * NB + (wv * NSUB + sub) * kNW;
    if (((int)blockIdx.x * TPB + tile) * NB >= N) break;
    for (int i0 = r0; i0 < r1; i0 += kRG) {
        float acc[kNW][kRG];
#pragma unroll
        for (int j = 0; j < kNW; ++j)
#pragma unroll
            for (int r = 0; r < kRG; ++r) acc[j][r] = 0.0f;
        long long arow[kRG];
#pragma unroll
        for (int r = 0; r < kRG; ++r) {
            const int i = i0 + r;
            long long ar = -1;
            if (i < r1) {
                const int f = sorted[i];
                if (f >= 0) {
                    ar = SORTED_A ? (long long)i : (long long)(f / top_k);
                    if (ar >= AR) ar = -1;
                }
            }
            arow[r] = ar;
        }
        for (int k0 = kl * 32; k0 < K; k0 += LPR * 32) {
            uint32_t wf[kNW][16];
#pragma unroll
            for (int j = 0; j < kNW; ++j) {
                const int n = min(nb0 + j, N - 1);
                const uint4 c = *(const uint4*)(x.codes + (long long)n * x.code_row + (k0 >> 1));
                const uint32_t cw[4] = { c.x, c.y, c.z, c.w };
#pragma unroll
                for (int b = 0; b < 16; ++b) wf[j][b] = lut[(cw[b >> 2] >> (8 * (b & 3))) & 0xffu];
                sw[j] = e4m3_to_f32(x.scale[(long long)n * x.scale_row + k0 / WG]) * x.mul;
            }
#pragma unroll
            for (int r = 0; r < kRG; ++r) {
                if (arow[r] < 0) continue;
                const int8_t* ap = A + arow[r] * lda + k0;
                const uint4 a0 = *(const uint4*)ap, a1 = *(const uint4*)(ap + 16);
                const uint32_t aw[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
                uint32_t af[16];
#pragma unroll
                for (int q = 0; q < 8; ++q) i8x4_to_f16x2(aw[q], af[2 * q], af[2 * q + 1]);
                const float sa = AS[arow[r] * ldas + (k0 >> 7)];
#pragma unroll
                for (int j = 0; j < kNW; ++j) {
                    float p = 0.0f;
#pragma unroll
                    for (int b = 0; b < 16; ++b) p = dot2_f16x2(wf[j][b], af[b], p);
                    acc[j][r] = fmaf(p, sw[j] * sa, acc[j][r]);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < kNW; ++j)
#pragma unroll
            for (int r = 0; r < kRG; ++r) {
                float v = acc[j][r];
#pragma unroll
                for (int o = LPR / 2; o; o >>= 1) v += __shfl_xor(v, o);
                acc[j][r] = v;
            }
        if (kl == 0) {
#pragma unroll
            for (int r = 0; r < kRG; ++r) {
                const int i = i0 + r;
                if (i >= r1) continue;
#pragma unroll
                for (int j = 0; j < kNW; ++j) {
                    const int n = nb0 + j;
                    if (n < N) Y[(long long)i * ldy + n] = arow[r] < 0 ? (uint16_t)0 : to_bf16(acc[j][r]);
                }
            }
        }
    }
    }
}

/* ------------------------------------------------------------------ the prefill path (MFMA)
 *
 * Many rows an expert: a block per (64 weight rows, expert slot) walks the expert's rows 64 at a
 * time. Per 64 of K (one weight scale group, half an activation group) the int8 activations and
 * the LUT-decoded codes go to LDS as f16 -- both exact -- and v_mfma_f32_16x16x16f16 accumulates
 * the group's exact dot; the group's sum then takes s_a[row] * s_w[col], as the reference scales
 * each group's sum. Each wave holds a 32x32 quarter as 2x2 MFMA tiles. */
constexpr int kMfBM = 64, kMfBN = 64, kMfBK = 64, kMfPad = 8;

template <bool SORTED_A>
__global__ void __launch_bounds__(256)
moe_w4nl_mfma_kernel(const int8_t* __restrict__ A, long long lda, const float* __restrict__ AS,
                     long long ldas, const int32_t* __restrict__ sorted,
                     const int32_t* __restrict__ off, uint16_t* __restrict__ Y, long long ldy,
                     int N, int K, int top_k, int AR, const int32_t* __restrict__ cnt,
                     const int32_t* __restrict__ list, const CbExpert* __restrict__ exs,
                     const uint32_t* __restrict__ luts)
{
    __shared__ uint32_t lut[256];
    __shared__ _Float16 As[kMfBM][kMfBK + kMfPad];
    __shared__ _Float16 Bs[kMfBN][kMfBK + kMfPad];
    __shared__ long long s_arow[kMfBM];
    __shared__ float s_sa[kMfBM], s_sw[kMfBN];

    const int slot = (int)blockIdx.y;
    if (slot >= *cnt) return;
    const int e = list[slot];
    const int r0 = off[e], r1 = off[e + 1];
    const int tid = (int)threadIdx.x, lane = tid & 63, wv = tid >> 6;
    lut[tid] = luts[(long long)slot * 256 + tid];
    const CbExpert x = exs[slot];
    if (!x.ok) return;
    const int n0 = (int)blockIdx.x * kMfBN;
    const int wm = (wv & 1) * 32, wn = (wv >> 1) * 32;
    const int fr = lane & 15, fg = lane >> 4;

    for (int m0 = r0; m0 < r1; m0 += kMfBM) {
        __syncthreads();
        if (tid < kMfBM) {
            const int i = m0 + tid;
            long long ar = -1;
            if (i < r1) {
                const int f = sorted[i];
                if (f >= 0) {
                    ar = SORTED_A ? (long long)i : (long long)(f / top_k);
                    if (ar >= AR) ar = -1;
                }
            }
            s_arow[tid] = ar;
        }
        v4float tot[2][2];
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) tot[a][b] = v4float{ 0.f, 0.f, 0.f, 0.f };
        __syncthreads();

        for (int k0 = 0; k0 < K; k0 += kMfBK) {
            /* A: 64 rows x 64 int8, 16 bytes a thread, to f16. */
            {
                const int row = tid >> 2, seg = (tid & 3) * 16;
                const long long ar = s_arow[row];
                uint32_t w4[4] = { 0, 0, 0, 0 };
                if (ar >= 0) {
                    const uint4 v = *(const uint4*)(A + ar * lda + k0 + seg);
                    w4[0] = v.x; w4[1] = v.y; w4[2] = v.z; w4[3] = v.w;
                }
                uint32_t h[8];
#pragma unroll
                for (int q = 0; q < 4; ++q) i8x4_to_f16x2(w4[q], h[2 * q], h[2 * q + 1]);
                *(uint4*)&As[row][seg] = make_uint4(h[0], h[1], h[2], h[3]);
                *(uint4*)&As[row][seg + 8] = make_uint4(h[4], h[5], h[6], h[7]);
                if ((tid & 3) == 0) s_sa[row] = ar >= 0 ? AS[ar * ldas + (k0 >> 7)] : 0.0f;
            }
            /* B: 64 weight rows x 64 codes (32 bytes), 8 bytes a thread, through the LUT. */
            {
                const int row = tid >> 2, seg = (tid & 3) * 16;
                const int n = min(n0 + row, N - 1);
                const uint2 c = *(const uint2*)(x.codes + (long long)n * x.code_row + ((k0 + seg) >> 1));
                const uint32_t cw[2] = { c.x, c.y };
                uint32_t h[8];
#pragma unroll
                for (int b = 0; b < 8; ++b) h[b] = lut[(cw[b >> 2] >> (8 * (b & 3))) & 0xffu];
                *(uint4*)&Bs[row][seg] = make_uint4(h[0], h[1], h[2], h[3]);
                *(uint4*)&Bs[row][seg + 8] = make_uint4(h[4], h[5], h[6], h[7]);
                if ((tid & 3) == 0)
                    s_sw[row] = e4m3_to_f32(x.scale[(long long)n * x.scale_row + (k0 >> 6)]) * x.mul;
            }
            __syncthreads();
            v4float acc[2][2];
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int b = 0; b < 2; ++b) acc[a][b] = v4float{ 0.f, 0.f, 0.f, 0.f };
#pragma unroll
            for (int ks = 0; ks < kMfBK; ks += 16) {
                v4half af[2], bf2[2];
#pragma unroll
                for (int a = 0; a < 2; ++a)
                    af[a] = *(const v4half*)&As[wm + a * 16 + fr][ks + 4 * fg];
#pragma unroll
                for (int b = 0; b < 2; ++b)
                    bf2[b] = *(const v4half*)&Bs[wn + b * 16 + fr][ks + 4 * fg];
#pragma unroll
                for (int a = 0; a < 2; ++a)
#pragma unroll
                    for (int b = 0; b < 2; ++b) acc[a][b] = mfma_f16(af[a], bf2[b], acc[a][b]);
            }
            /* C layout: col n = fr, rows m = 4 fg + q. */
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const float swv = s_sw[wn + b * 16 + fr];
#pragma unroll
                    for (int q = 0; q < 4; ++q)
                        tot[a][b][q] = fmaf(acc[a][b][q] * swv, s_sa[wm + a * 16 + 4 * fg + q], tot[a][b][q]);
                }
            __syncthreads();
        }
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int n = n0 + wn + b * 16 + fr;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int mr = wm + a * 16 + 4 * fg + q;
                    const int i = m0 + mr;
                    if (i < r1 && n < N)
                        Y[(long long)i * ldy + n] = s_arow[mr] < 0 ? (uint16_t)0 : to_bf16(tot[a][b][q]);
                }
            }
    }
}

/* Rows past the last expert's range (dropped slots) are zeros, as the reference writes them. */
__global__ void moe_zero_tail_kernel(const int32_t* __restrict__ off, int ne, uint16_t* __restrict__ Y,
                                     long long ldy, int N, int T)
{
    const int i = (int)blockIdx.x + off[ne];
    if (i >= T) return;
    for (int n = (int)(blockIdx.y * blockDim.x + threadIdx.x); n < N; n += (int)(gridDim.y * blockDim.x))
        Y[(long long)i * ldy + n] = 0;
}

}  // namespace

extern "C" int cdna_rad_moe_gemm_w4nl(const RadArgs* a, RadStream s)
{
    if (!a || a->n_t < 9) return CDNA_NO(RAD_E_INVAL);
    const RadTensor* A   = cdna_opt(a, 0);
    const RadTensor* AS  = cdna_opt(a, 1);
    const RadTensor* W0  = cdna_opt(a, 2);
    const RadTensor* S0  = cdna_opt(a, 3);
    const RadTensor* so  = cdna_opt(a, 4);
    const RadTensor* off = cdna_opt(a, 5);
    const RadTensor* W1  = cdna_opt(a, 6);
    const RadTensor* S1  = cdna_opt(a, 7);
    const RadTensor* Y   = cdna_opt(a, 8);
    if (!A || !AS || !W0 || !S0 || !so || !off || !W1 || !S1 || !Y || !A->data || !AS->data ||
        !W0->data || !S0->data || !so->data || !off->data || !W1->data || !S1->data || !Y->data)
        return CDNA_NO(RAD_E_INVAL);
    if (A->dtype != RAD_I8 || AS->dtype != RAD_F32 || Y->dtype != RAD_BF16 || so->dtype != RAD_I32 ||
        off->dtype != RAD_I32)
        return CDNA_NO(RAD_E_DTYPE);
    /* Device pointer tables only: the stacked form has no per-expert joined headers to walk. */
    if (W0->rank < 1 || W0->stride[0] != 0 || S0->stride[0] != 0 || W1->stride[0] != 0 ||
        S1->stride[0] != 0)
        return CDNA_NO(RAD_E_STRIDE);
    const char* dt = cdna_gets(a, "dtype");
    int wg = 0;
    if (dt && std::strcmp(dt, "w4nl64a8i8h") == 0) wg = 64;
    else if (dt && std::strcmp(dt, "w4nl32a8i8h") == 0) wg = 32;
    else return CDNA_NO(RAD_E_DTYPE);
    const long long N  = cdna_geti_or(a, "N", 0);
    const long long K  = cdna_geti_or(a, "K", 0);
    const long long ne = cdna_geti_or(a, "n_expert", 0);
    const long long k  = cdna_geti_or(a, "top_k", 1);
    if (cdna_geti_or(a, "N_odd", N) != N || cdna_geti_or(a, "K_odd", K) != K)
        return CDNA_NO(RAD_E_SHAPE);
    const long long ag = cdna_geti_or(a, "a_group", cdna_geti_or(a, "group", 128));
    if (N <= 0 || K < 32 || K % 128 || ne <= 0 || k <= 0 || ag != 128) return CDNA_NO(RAD_E_SHAPE);
    const char* ord = cdna_gets(a, "a_order");
    const bool sorted_a = ord && std::strcmp(ord, "sorted") == 0;
    if (ord && !sorted_a && std::strcmp(ord, "token") != 0) return CDNA_NO(RAD_E_UNSUPPORTED);
    long long T = 0, AR = 0, asr = 0;
    const long long ldy = cdna_rows_pitch(Y, N, &T);
    const long long lda = cdna_rows_pitch(A, K, &AR);
    const long long ldas = cdna_rows_pitch(AS, K / 128, &asr);
    if (ldy < N || lda < K || ldas < K / 128 || T <= 0 || asr < AR) return CDNA_NO(RAD_E_STRIDE);
    if (lda % 16 || !cdna_aligned(A->data, 16)) return CDNA_NO(RAD_E_ALIGN);
    if (cdna_numel(so) < T || cdna_numel(off) < ne + 1 || T > 0x7fffffff) return CDNA_NO(RAD_E_SHAPE);
    if (sorted_a ? AR < T : AR < T / k) return CDNA_NO(RAD_E_SHAPE);
    if (ne > 65535) return CDNA_NO(RAD_E_SHAPE);

    hipStream_t st = (hipStream_t)s;
    if (!a->scratch || a->scratch_bytes < (int64_t)mw_scratch(ne)) return CDNA_NO(RAD_E_SCRATCH);
    uint8_t* sp = (uint8_t*)a->scratch;
    int32_t* cnt_p = (int32_t*)sp;
    int32_t* list_p = (int32_t*)(sp + mw_align(4));
    CbExpert* exs_p = (CbExpert*)(sp + mw_align(4) + mw_align((size_t)ne * 4));
    uint32_t* luts_p = (uint32_t*)(sp + mw_align(4) + mw_align((size_t)ne * 4) +
                                   mw_align((size_t)ne * sizeof(CbSlot)));
    const int lpr = K >= 2048 ? 64 : K >= 1024 ? 32 : K >= 512 ? 16 : K >= 256 ? 8 : 4;

    /* Decode and verify: few rows an expert, K one span a lane. */
    if (T <= 64 && K == (long long)lpr * 32) {
        const int nslots = (int)(ne < T ? ne : T);
        CbSlot* slots_p = (CbSlot*)exs_p;
        CDNA_KLAUNCH(moe_prep3_kernel, dim3((unsigned)ne), dim3(256), st,
                     (const uint8_t* const*)W0->data, (const uint8_t* const*)S0->data,
                     (const uint8_t* const*)W1->data, (const uint8_t* const*)S1->data,
                     (const int32_t*)off->data, (int)ne, nslots, slots_p, luts_p, (uint16_t*)Y->data,
                     ldy, (int)N, (int)T);
        constexpr int kRW = 2;
        const int nbd = 4 * (64 / lpr) * kRW;
        const dim3 gd((unsigned)((N + nbd - 1) / nbd), (unsigned)nslots);
#define MD_LAUNCH(L, SA, G)                                                                       \
        CDNA_KLAUNCH(CDNA_KNAME((moe_w4nl_dec_kernel<L, kRW, SA, G>)), gd, dim3(256), st,         \
                     (const int8_t*)A->data, lda, (const float*)AS->data, ldas,                   \
                     (const int32_t*)so->data, (uint16_t*)Y->data, ldy, (int)N, (int)k, (int)AR,  \
                     slots_p, luts_p)
#define MD_L(SA, G)                                                                               \
        do {                                                                                      \
            switch (lpr) {                                                                        \
                case 64: MD_LAUNCH(64, SA, G); break;                                             \
                case 32: MD_LAUNCH(32, SA, G); break;                                             \
                case 16: MD_LAUNCH(16, SA, G); break;                                             \
                case 8:  MD_LAUNCH(8, SA, G); break;                                              \
                default: MD_LAUNCH(4, SA, G); break;                                              \
            }                                                                                     \
        } while (0)
        if (wg == 64) { if (sorted_a) MD_L(true, 64); else MD_L(false, 64); }
        else          { if (sorted_a) MD_L(true, 32); else MD_L(false, 32); }
#undef MD_L
#undef MD_LAUNCH
        return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
    }

    CDNA_KLAUNCH(moe_prep_kernel, dim3((unsigned)ne), dim3(256), st,
                 (const uint8_t* const*)W0->data, (const uint8_t* const*)S0->data,
                 (const uint8_t* const*)W1->data, (const uint8_t* const*)S1->data,
                 (const int32_t*)off->data, (int)ne, cnt_p, list_p, exs_p, luts_p);
    /* Decode and verify (few rows an expert): one tile a block, for blocks enough to fill the
     * card; more rows: kTPB tiles a block reuse the expert's activations. */
    const int tpb = T <= 64 ? 1 : kTPB;
    const int nb = 4 * (64 / lpr) * kNW * tpb;
    const dim3 grid((unsigned)((N + nb - 1) / nb), (unsigned)(ne < T ? ne : T));
#define MG_LAUNCH1(L, SA, G, TP)                                                                  \
    CDNA_KLAUNCH(CDNA_KNAME((moe_w4nl_kernel<L, SA, G, TP>)), grid, dim3(256), st,               \
                 (const int8_t*)A->data, lda, (const float*)AS->data, ldas,                      \
                 (const uint8_t* const*)W0->data, (const uint8_t* const*)S0->data,              \
                 (const uint8_t* const*)W1->data, (const uint8_t* const*)S1->data,              \
                 (const int32_t*)so->data, (const int32_t*)off->data, (uint16_t*)Y->data, ldy,   \
                 (int)N, (int)K, (int)k, (int)AR, cnt_p, list_p, exs_p, luts_p)
#define MG_LAUNCH(L, SA, G)                                                                      \
    do { if (tpb == 1) MG_LAUNCH1(L, SA, G, 1); else MG_LAUNCH1(L, SA, G, kTPB); } while (0)
#define MG_L(SA, G)                                                                               \
    do {                                                                                          \
        switch (lpr) {                                                                            \
            case 64: MG_LAUNCH(64, SA, G); break;                                                 \
            case 32: MG_LAUNCH(32, SA, G); break;                                                 \
            case 16: MG_LAUNCH(16, SA, G); break;                                                 \
            case 8:  MG_LAUNCH(8, SA, G); break;                                                  \
            default: MG_LAUNCH(4, SA, G); break;                                                  \
        }                                                                                         \
    } while (0)
    const bool mf = wg == 64 && T >= 512 && K % kMfBK == 0;
    if (mf) {
        const dim3 g2((unsigned)((N + kMfBN - 1) / kMfBN), (unsigned)(ne < T ? ne : T));
#define MF_LAUNCH(SA)                                                                             \
        CDNA_KLAUNCH(CDNA_KNAME((moe_w4nl_mfma_kernel<SA>)), g2, dim3(256), st,                   \
                     (const int8_t*)A->data, lda, (const float*)AS->data, ldas,                   \
                     (const int32_t*)so->data, (const int32_t*)off->data, (uint16_t*)Y->data,     \
                     ldy, (int)N, (int)K, (int)k, (int)AR, cnt_p, list_p, exs_p, luts_p)
        if (sorted_a) MF_LAUNCH(true); else MF_LAUNCH(false);
#undef MF_LAUNCH
    } else if (wg == 64) { if (sorted_a) MG_L(true, 64); else MG_L(false, 64); }
    else          { if (sorted_a) MG_L(true, 32); else MG_L(false, 32); }
#undef MG_L
#undef MG_LAUNCH
#undef MG_LAUNCH1
    CDNA_KLAUNCH(moe_zero_tail_kernel, dim3((unsigned)T, (unsigned)((N + 255) / 256)), dim3(256), st,
                 (const int32_t*)off->data, (int)ne, (uint16_t*)Y->data, ldy, (int)N, (int)T);
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

extern "C" int64_t cdna_rad_moe_gemm_w4nl_scratch(const RadArgs* a)
{
    const long long ne = cdna_geti_or(a, "n_expert", 0);
    return ne > 0 ? (int64_t)mw_scratch(ne) : 0;
}

extern "C" int cdna_layout_moe_cb(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                  const int* sel, const RadTensor* planes, int n_planes,
                                  RadLayout* out)
{
    if (n_planes <= 1) return RAD_E_UNSUPPORTED;
    const int rc = rad_moe_cb_check(p, n_p, operand, enc, sel, n_planes, 0);
    const int r2 = rc < 0 ? rc : rad_planes_layout(enc, sel, planes, n_planes, out);
    return r2;
}

extern "C" int cdna_relayout_moe_cb(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                                    const int* sel, const RadTensor* planes, int n_planes, void* dst,
                                    int64_t dst_bytes)
{
    if (n_planes <= 1) return RAD_E_UNSUPPORTED;
    const int rc = rad_moe_cb_check(p, n_p, operand, enc, sel, n_planes, 0);
    return rc < 0 ? rc : rad_planes_relayout(enc, sel, planes, n_planes, dst, dst_bytes);
}

extern "C" int cdna_unrelayout_moe_cb(const RadParam* p, int n_p, int operand,
                                      const RadEncoding* enc, const int* sel, const void* src,
                                      int64_t src_bytes, const RadTensor* planes, int n_planes)
{
    if (n_planes <= 1) return RAD_E_UNSUPPORTED;
    const int rc = rad_moe_cb_check(p, n_p, operand, enc, sel, n_planes, 0);
    return rc < 0 ? rc : rad_planes_unrelayout(enc, sel, src, src_bytes, planes, n_planes);
}
