/* cdna_lora.hip -- runtime LoRA's two halves on gfx908 (MI100, Wave64), per-row slot:
 *
 *     lora_shrink     t[m, j] = (sum_k x(m, k) * A[s, j, k]) * r_scale[s, j]?       s = slot[m]
 *     lora_expand     y[m, n] = y[m, n] + scale[s, n] * sum_j t[m, j] * B[s, n, j]
 *     lora_expand_mm  the same with t rounded to bf16 first (the generators' expand)
 *
 * The core issues the pair right after a targeted GEMM, in the GEMM's own row slice, with `a` /
 * `a_scale` the GEMM's activation operands and `y` its output (docs/OPS.md). A row whose slot is
 * outside [0, S) is a base row and both kernels leave it before touching anything: shrink writes no
 * `t`, expand neither reads nor writes `y` (y + 0 would turn -0 into +0), so a base row stays bit
 * for bit what the GEMM wrote.
 *
 * Ported from libr4d's scalar rows (r4d_lora_bf16.hip), Wave64:
 *   - shrink is one block a row, four waves, wave w owning columns j = w, w + 4, ...; lane l sums
 *     the k that are l mod 64 in ascending order, then a fixed xor butterfly over the wave. Nothing
 *     depends on M, so a row's bytes are the same alone or in a batch.
 *   - expand is one thread an (m, n), j ascending, one rounding into y: libref's bytes.
 *   - x(m, k) is gemm_nt_q's activation value: a code times its group's f32 scale, or a bf16 /
 *     f16 / f32 element as it stands. The decodes are the ABI's conversions restated on the device.
 *
 * Every multiply-add rounds twice (fp contract off), as libref computes it.
 */
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstring>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_args.h"
#include "cdna_launch.h"

#pragma clang fp contract(off)

namespace {

enum { kBF16 = 0, kF16 = 1, kF32 = 2, kE4M3 = 3, kE5M2 = 4, kI8 = 5 };
enum { kLT = 256, kLWaves = kLT / 64 };

struct ShrinkArgs {
    const void*     a;    long long a_rs, a_cs;        /* element strides of `a` */
    const float*    as;   long long s_rs, s_cs;        /* null: no scale stream */
    const int32_t*  slot; long long slot_st;
    const uint16_t* la;   long long la_s0, la_s1, la_s2;
    float*          t;    long long t_rs, t_cs;
    const float*    rs;   long long rs_rs, rs_cs;      /* r_scale [S, R]; null: none */
    int             K, group, R, S;
};

/* t[m, j] as stored: the sum, times r_scale[s, j] when the operand is given (libref's one f32
 * multiply after the sum). */
__device__ __forceinline__ float shrink_out(const ShrinkArgs& A, int s, int j, float acc)
{
    return A.rs ? acc * A.rs[(long long)s * A.rs_rs + (long long)j * A.rs_cs] : acc;
}

struct ExpandArgs {
    const float*    t;    long long t_rs, t_cs;
    const int32_t*  slot; long long slot_st;
    const uint16_t* lb;   long long lb_s0, lb_s1, lb_s2;
    const float*    sc;   long long sc_rs, sc_cs;
    void*           y;    long long y_rs, y_cs;
    long long       N, ntiles;
    int             R, S;
};

/* ------------------------------------------------------- the ABI's conversions, on the device */
__device__ __forceinline__ float bf2f(uint16_t h) { return __uint_as_float((unsigned)h << 16); }

__device__ __forceinline__ uint16_t f2bf(float f)              /* rad_f32_to_bf16 */
{
    const unsigned u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ inline float h2f(uint16_t h)                        /* rad_f16_to_f32 */
{
    const unsigned s = (unsigned)(h >> 15) << 31;
    const unsigned e = ((unsigned)h >> 10) & 0x1fu;
    unsigned m = (unsigned)h & 0x3ffu, u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3ffu;
            u = s | ((unsigned)(127 - 15 - sh + 1) << 23) | (m << 13);
        }
    } else if (e == 0x1fu) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e - 15u + 127u) << 23) | (m << 13);
    }
    return __uint_as_float(u);
}

__device__ inline uint16_t f2h(float f)                        /* rad_f32_to_f16 */
{
    const unsigned u = __float_as_uint(f);
    const unsigned s = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    if (a >= 0x7f800000u)
        return (uint16_t)(s | 0x7c00u | (a > 0x7f800000u ? ((a >> 13) & 0x3ffu) | 0x200u : 0u));
    if (a >= 0x47800000u) return (uint16_t)(s | 0x7c00u);
    if (a < 0x33000000u) return (uint16_t)s;
    const int e = (int)(a >> 23) - 127;
    unsigned m = a & 0x7fffffu;
    if (e < -14) {
        const int sh = -14 - e + 13;
        m |= 0x800000u;
        const unsigned lo = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        unsigned q = m >> sh;
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return (uint16_t)(s | q);
    }
    unsigned q = m >> 13, he = (unsigned)(e + 15);
    const unsigned lo = m & 0x1fffu;
    if (lo > 0x1000u || (lo == 0x1000u && (q & 1u))) ++q;
    if (q == 0x400u) { q = 0; ++he; }
    if (he >= 0x1fu) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | (he << 10) | q);
}

__device__ inline float e4m3f(uint8_t b)                       /* rad_fp8e4m3_to_f32 */
{
    const unsigned s = (unsigned)(b >> 7) << 31;
    const unsigned e = ((unsigned)b >> 3) & 0xfu;
    unsigned m = (unsigned)b & 0x7u, u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x8u)) { m <<= 1; ++sh; }
            m &= 0x7u;
            u = s | ((unsigned)(127 - 6 - sh) << 23) | (m << 20);
        }
    } else if (e == 0xfu && m == 0x7u) {
        u = s | 0x7fc00000u;
    } else {
        u = s | ((e - 7u + 127u) << 23) | (m << 20);
    }
    return __uint_as_float(u);
}

template <int ADT>
__device__ __forceinline__ float ld_act(const void* p, long long i)
{
    if (ADT == kBF16) return bf2f(((const uint16_t*)p)[i]);
    if (ADT == kF16)  return h2f(((const uint16_t*)p)[i]);
    if (ADT == kF32)  return ((const float*)p)[i];
    if (ADT == kE4M3) return e4m3f(((const uint8_t*)p)[i]);
    if (ADT == kE5M2) return h2f((uint16_t)((unsigned)((const uint8_t*)p)[i] << 8));
    return (float)((const int8_t*)p)[i];
}

/* The sum of a wave's 64 values, the same on every lane and in a fixed order: an xor butterfly.
 * Each step adds the same two values on both partners (a + b == b + a), so no lane drifts. */
__device__ __forceinline__ float wave_sum64(float v)
{
    for (int off = 32; off >= 1; off >>= 1) v = v + __shfl_xor(v, off, 64);
    return v;
}

/* ---------------------------------------------------------------- the kernels */

template <int ADT>
__global__ __launch_bounds__(kLT) void lora_shrink_kernel(ShrinkArgs A)
{
    const long long m = blockIdx.x;
    const int s = A.slot[m * A.slot_st];
    if (s < 0 || s >= A.S) return;                   /* a base row: no t written */
    const int lane = (int)(threadIdx.x & 63u), wave = (int)(threadIdx.x >> 6);
    const long long x0 = m * A.a_rs, s0 = m * A.s_rs;
    for (int j = wave; j < A.R; j += kLWaves) {
        const uint16_t* arow = A.la + (long long)s * A.la_s0 + (long long)j * A.la_s1;
        float acc = 0.0f;
        for (int k = lane; k < A.K; k += 64) {
            float x = ld_act<ADT>(A.a, x0 + (long long)k * A.a_cs);
            if (A.as) x = x * A.as[s0 + (long long)(k / A.group) * A.s_cs];
            acc += x * bf2f(arow[(long long)k * A.la_s2]);
        }
        acc = wave_sum64(acc);
        if (lane == 0) A.t[m * A.t_rs + (long long)j * A.t_cs] = shrink_out(A, s, j, acc);
    }
}

/* One thread an output element over a flat grid of M row strips of 256 columns. RT rounds t to
 * bf16 first (lora_expand_mm's contract). */
template <int YDT, bool RT>
__global__ __launch_bounds__(kLT) void lora_expand_kernel(ExpandArgs A)
{
    const long long b = blockIdx.x;
    const long long m = b / A.ntiles;
    const long long n = (b - m * A.ntiles) * kLT + threadIdx.x;
    if (n >= A.N) return;
    const int s = A.slot[m * A.slot_st];
    if (s < 0 || s >= A.S) return;                   /* a base row: y not read, not written */
    const float* trow = A.t + m * A.t_rs;
    const uint16_t* brow = A.lb + (long long)s * A.lb_s0 + n * A.lb_s1;
    float acc = 0.0f;
    for (int j = 0; j < A.R; ++j) {
        float tv = trow[(long long)j * A.t_cs];
        if (RT) tv = bf2f(f2bf(tv));
        acc += tv * bf2f(brow[(long long)j * A.lb_s2]);
    }
    const float d = A.sc[(long long)s * A.sc_rs + n * A.sc_cs] * acc;
    const long long o = m * A.y_rs + n * A.y_cs;
    if (YDT == kBF16) {
        uint16_t* y = (uint16_t*)A.y + o;
        *y = f2bf(bf2f(*y) + d);
    } else if (YDT == kF16) {
        uint16_t* y = (uint16_t*)A.y + o;
        *y = f2h(h2f(*y) + d);
    } else {
        float* y = (float*)A.y + o;
        *y = *y + d;
    }
}

/* ================================================================ the MFMA rows
 *
 * Both halves are skinny GEMMs on CDNA1's v_mfma_f32_16x16x8bf16 (cdna_common.h: A fragment row
 * m = lane & 15, k = 2 (lane >> 4) + e; B fragment column n = lane & 15, the same k; the
 * accumulator column n = lane & 15, rows 4 (lane >> 4) + e). A wave owns 16 rows. Over a 32-wide
 * chunk of the reduction, lane group g holds the 8 consecutive k at 8g and the chunk's four MFMAs
 * take its pairs 0..3 -- A and B use the same permutation, so every k is summed once, and the
 * loads are 16 bytes. The wave runs one pass per distinct live slot among its 16 rows, ascending
 * by lane, and a pass writes only its own slot's rows: a row's value comes from its own slot's
 * pass alone, the summation order is fixed by K (or R) and never by M or the other rows, and a
 * base row is neither read nor written.
 */
enum { kMRows = 16, kMChunk = 32 };

__device__ __forceinline__ v2short v2s(uint32_t u) { return __builtin_bit_cast(v2short, u); }

/* lora_shrink over bf16 `a`: t[m, j] = sum_k a[m, k] A[s, j, k]. Block = 4 waves = 64 rows. */
__global__ __launch_bounds__(kLT) void lora_shrink_mfma_kernel(ShrinkArgs A, int M)
{
    const int wave = (int)(threadIdx.x >> 6), lane = (int)(threadIdx.x & 63u);
    const int r = lane & 15, g = lane >> 4;
    const long long m0 = ((long long)blockIdx.x * kLWaves + wave) * kMRows;
    if (m0 >= M) return;
    const long long mr = m0 + r;
    const int sr = mr < M ? A.slot[mr * A.slot_st] : -1;
    const int live = sr >= 0 && sr < A.S;
    unsigned long long todo = __ballot(live && lane < kMRows);
    const uint16_t* xrow = (const uint16_t*)A.a + (mr < M ? mr : m0) * A.a_rs;
    while (todo) {
        const int lead = __ffsll((long long)todo) - 1;
        const int s = __shfl(sr, lead, 64);
        todo &= ~__ballot(live && sr == s && lane < kMRows);
        const uint16_t* pool = A.la + (long long)s * A.la_s0;
        #pragma unroll 1
        for (int j0 = 0; j0 < A.R; j0 += 64) {
            v4float acc[4];
#pragma unroll
            for (int jt = 0; jt < 4; ++jt) acc[jt] = v4float{ 0.f, 0.f, 0.f, 0.f };
            const int njt = (A.R - j0 + 15) / 16;
            const bool xok = mr < M;
            /* full chunks: one 16-byte load a lane an operand, pointers advanced, no index math */
            const uint16_t* xp = xrow + 8 * g;
            const uint16_t* wp[4];
#pragma unroll
            for (int jt = 0; jt < 4; ++jt) {
                const int j = j0 + jt * 16 + r;
                wp[jt] = pool + (long long)(j < A.R ? j : 0) * A.la_s1 + 8 * g;
            }
#pragma unroll 1
            for (int k0 = 0; k0 < A.K; k0 += kMChunk) {
                const uint4 xv = xok ? *(const uint4*)(xp + k0) : uint4{ 0u, 0u, 0u, 0u };
#pragma unroll
                for (int jt = 0; jt < 4; ++jt) {
                    if (jt >= njt) break;
                    const uint4 wv = *(const uint4*)(wp[jt] + k0);
                    acc[jt] = mfma_bf16(v2s(xv.x), v2s(wv.x), acc[jt]);
                    acc[jt] = mfma_bf16(v2s(xv.y), v2s(wv.y), acc[jt]);
                    acc[jt] = mfma_bf16(v2s(xv.z), v2s(wv.z), acc[jt]);
                    acc[jt] = mfma_bf16(v2s(xv.w), v2s(wv.w), acc[jt]);
                }
            }
            /* the accumulator: column j = lane & 15 of the tile, rows m0 + 4g + e */
            bool mine[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) mine[e] = __shfl(sr, 4 * g + e, 64) == s;
#pragma unroll
            for (int jt = 0; jt < 4; ++jt) {
                const int j = j0 + jt * 16 + r;
                if (j >= A.R) continue;
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const long long m = m0 + 4 * g + e;
                    if (m < M && mine[e])
                        A.t[m * A.t_rs + (long long)j * A.t_cs] = shrink_out(A, s, j, acc[jt][e]);
                }
            }
        }
    }
}

/* lora_expand_mm: y[m, n] += scale[s, n] * sum_j bf16(t[m, j]) B[s, n, j].
 *
 * The MFMA computes the transpose, D[n, m] = B[s] bf16(t)^T: B[s]'s rows are the A operand and t's
 * rows the B operand, so an accumulator's column is a row m (lane & 15) and its four rows are four
 * n. The n an MFMA row stands for is permuted over a pair of 16-column tiles -- row i of half h is
 * n = 8 (i >> 2) + 4 h + (i & 3) -- so lane group g holds the 8 consecutive n at 8g of the pair for
 * its row: y is read and written 16 bytes a lane. A wave is 2 x 16 rows by 4 pairs (128 columns);
 * a block's four waves are stacked down the rows over the same 128 columns, 128 x 128. */
enum { kExRowsW = 32, kExRowsB = kLWaves * kExRowsW, kExCols = 128 };

__device__ __forceinline__ uint32_t pack_bf2(float a, float b)
{
    return (uint32_t)f2bf(a) | ((uint32_t)f2bf(b) << 16);
}

__global__ __launch_bounds__(kLT) void lora_expand_mfma_kernel(ExpandArgs A, int M)
{
    const int wave = (int)(threadIdx.x >> 6), lane = (int)(threadIdx.x & 63u);
    const int r = lane & 15, g = lane >> 4;
    const long long m0 = (long long)blockIdx.y * kExRowsB + (long long)wave * kExRowsW;
    const long long n0 = (long long)blockIdx.x * kExCols;
    if (m0 >= M || n0 >= A.N) return;
    long long mrow[2];
    int sr[2], live[2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        mrow[mt] = m0 + mt * 16 + r;
        sr[mt] = mrow[mt] < M ? A.slot[mrow[mt] * A.slot_st] : -1;
        live[mt] = sr[mt] >= 0 && sr[mt] < A.S;
    }
    /* bits 0..15: the first tile's rows, 16..31: the second's */
    unsigned todo = (unsigned)(__ballot(live[0] && lane < 16) & 0xffffull) |
                    ((unsigned)(__ballot(live[1] && lane < 16) & 0xffffull) << 16);
    while (todo) {
        const int lead = __ffs((int)todo) - 1;
        const int s = lead < 16 ? __shfl(sr[0], lead, 64) : __shfl(sr[1], lead - 16, 64);
        todo &= ~((unsigned)(__ballot(live[0] && sr[0] == s && lane < 16) & 0xffffull) |
                  ((unsigned)(__ballot(live[1] && sr[1] == s && lane < 16) & 0xffffull) << 16));
        const uint16_t* pool = A.lb + (long long)s * A.lb_s0;
        v4float acc[2][8];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) acc[mt][nt] = v4float{ 0.f, 0.f, 0.f, 0.f };
                const float* tp[2];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) tp[mt] = A.t + (mrow[mt] < M ? mrow[mt] : m0) * A.t_rs + 8 * g;
        const uint16_t* bp[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int p = nt >> 1, h = nt & 1;
            const long long n = n0 + 32 * p + 8 * (r >> 2) + 4 * h + (r & 3);
            bp[nt] = pool + (n < A.N ? n : 0) * A.lb_s1 + 8 * g;
        }
        /* Lane group g holds j0 + 8 g .. + 7 of a 32-wide chunk, so R a multiple of 8 ends on a
         * group boundary: past R a group feeds zeros (t and B both, so nothing stale or past the
         * pool's row is read). The generators' quarter- and half-rank variants are multiples of
         * 16, not of 32. */
#pragma unroll 1
        for (int j0 = 0; j0 < A.R; j0 += kMChunk) {
            const bool in = j0 + 8 * g < A.R;
            uint32_t tw[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                float4 a = float4{ 0.f, 0.f, 0.f, 0.f }, b = a;
                if (in) { a = *(const float4*)(tp[mt] + j0); b = *(const float4*)(tp[mt] + j0 + 4); }
                tw[mt][0] = pack_bf2(a.x, a.y); tw[mt][1] = pack_bf2(a.z, a.w);
                tw[mt][2] = pack_bf2(b.x, b.y); tw[mt][3] = pack_bf2(b.z, b.w);
            }
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint4 bv = in ? *(const uint4*)(bp[nt] + j0) : uint4{ 0u, 0u, 0u, 0u };
                const uint32_t bw[4] = { bv.x, bv.y, bv.z, bv.w };
#pragma unroll
                for (int q = 0; q < 4; ++q)
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
                        acc[mt][nt] = mfma_bf16(v2s(bw[q]), v2s(tw[mt][q]), acc[mt][nt]);
            }
        }
        /* the epilogue: lane (r, g) owns row mrow[mt] and the 8 n at n0 + 32 p + 8 g; y bf16,
         * 16 bytes a lane (the host sends nothing else here) */
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const long long nb = n0 + 32 * p + 8 * g;
            const float4 sa = *(const float4*)(A.sc + (long long)s * A.sc_rs + nb);
            const float4 sb = *(const float4*)(A.sc + (long long)s * A.sc_rs + nb + 4);
            const float scv[8] = { sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w };
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                if (mrow[mt] >= M || sr[mt] != s) continue;
                uint4* yp = (uint4*)((uint16_t*)A.y + mrow[mt] * A.y_rs + nb);
                const uint4 yv = *yp;
                const uint32_t w[4] = { yv.x, yv.y, yv.z, yv.w };
                uint32_t o[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int e0 = 2 * q, e1 = 2 * q + 1;       /* n = nb + e: tile 2p rows e < 4 */
                    const float a0 = e0 < 4 ? acc[mt][2 * p][e0] : acc[mt][2 * p + 1][e0 - 4];
                    const float a1 = e1 < 4 ? acc[mt][2 * p][e1] : acc[mt][2 * p + 1][e1 - 4];
                    const float lo = bf2f((uint16_t)(w[q] & 0xffffu)) + scv[e0] * a0;
                    const float hi = bf2f((uint16_t)(w[q] >> 16)) + scv[e1] * a1;
                    o[q] = pack_bf2(lo, hi);
                }
                *yp = uint4{ o[0], o[1], o[2], o[3] };
            }
        }
    }
}

/* ---------------------------------------------------------------- operands (host) */

/* `t` read as [rows, cols]: the trailing axes spanning `cols` one dense run, the leading ones
 * folded to rows (libref's row_stride). False when no (rows, row stride, column stride) fits. */
bool as_rows(const RadTensor* t, int64_t cols, int64_t* rows, int64_t* rs, int64_t* cs)
{
    if (!t || t->rank < 1 || cols <= 0) return false;
    const int r = (int)t->rank;
    int i = r - 1;
    int64_t span = t->shape[i];
    while (span < cols && i > 0) {
        if (t->stride[i - 1] != t->stride[i] * t->shape[i]) return false;
        --i;
        span *= t->shape[i];
    }
    if (span != cols) return false;
    int64_t n = 1;
    for (int d = 0; d < i; ++d) n *= t->shape[d];
    for (int d = 0; d + 1 < i; ++d)
        if (t->shape[d + 1] > 1 && t->stride[d] != t->stride[d + 1] * t->shape[d + 1]) return false;
    *rows = n;
    *rs = i > 0 ? t->stride[i - 1] : cols;
    *cs = t->stride[r - 1];
    return true;
}

bool as_vec(const RadTensor* t, int64_t* n, int64_t* st)
{
    if (!t) return false;
    if (t->rank == 1) { *n = t->shape[0]; *st = t->stride[0]; return true; }
    int64_t cs = 0;
    return as_rows(t, 1, n, st, &cs);
}

void pool3(const RadTensor* t, int64_t rows, int64_t cols, long long* s0, long long* s1,
           long long* s2)
{
    if (t->rank == 3) { *s0 = t->stride[0]; *s1 = t->stride[1]; *s2 = t->stride[2]; return; }
    *s0 = rows * cols; *s1 = cols; *s2 = 1;
}

/* libref's grid_block: the power of two whose ceiling division gives `blocks`. */
int64_t grid_block(int64_t ext, int64_t blocks)
{
    if (ext <= 0) return 1;
    if (blocks <= 1) return ext;
    const int64_t lo = (ext + blocks - 1) / blocks;
    int64_t b = 1;
    while (b < lo) b <<= 1;
    return (ext + b - 1) / b == blocks ? b : lo;
}

/* The dtype parameter names the tensor's own dtype; a disagreement is refused, not followed. */
bool dtype_agrees(const RadArgs* a, uint32_t dt)
{
    const char* d = cdna_gets(a, "dtype");
    if (!d) return true;
    static const struct { const char* n; uint32_t dt; } kNames[] = {
        { "bf16", RAD_BF16 }, { "f16", RAD_F16 }, { "f32", RAD_F32 }, { "fp8_e4m3", RAD_F8E4M3 },
        { "fp8_e5m2", RAD_F8E5M2 }, { "i8", RAD_I8 },
    };
    for (const auto& e : kNames)
        if (!std::strcmp(d, e.n)) return e.dt == dt;
    return false;
}

const RadTensor* present(const RadArgs* a, int i)
{
    const RadTensor* t = cdna_opt(a, i);
    return t && t->data ? t : nullptr;
}

int shrink_operands(const RadArgs* a, ShrinkArgs* out, int* adt_out, int64_t* M_out)
{
    *M_out = 0;
    if (!a || a->n_t < 5) return CDNA_NO(RAD_E_INVAL);
    const RadTensor *X = present(a, 0), *XS = present(a, 1), *SL = present(a, 2);
    const RadTensor *LA = present(a, 3), *T = present(a, 4);
    if (!X || !SL || !LA || !T) return CDNA_NO(RAD_E_INVAL);
    const int64_t K = cdna_geti_or(a, "K", 0), R = cdna_geti_or(a, "R", 0);
    const int64_t S = cdna_geti_or(a, "S", 0);
    if (K <= 0 || K > 0x7fffffff || R <= 0 || S <= 0 || R > (1 << 16) || S > (1 << 20))
        return CDNA_NO(RAD_E_SHAPE);
    int adt;
    switch (X->dtype) {
        case RAD_BF16:   adt = kBF16; break;
        case RAD_F16:    adt = kF16;  break;
        case RAD_F32:    adt = kF32;  break;
        case RAD_F8E4M3: adt = kE4M3; break;
        case RAD_F8E5M2: adt = kE5M2; break;
        case RAD_I8:     adt = kI8;   break;
        default:         return CDNA_NO(RAD_E_DTYPE);
    }
    if (!dtype_agrees(a, X->dtype)) return CDNA_NO(RAD_E_DTYPE);
    if (adt >= kE4M3 && !XS) return CDNA_NO(RAD_E_INVAL);   /* a code without its scale */
    if (LA->dtype != RAD_BF16 || T->dtype != RAD_F32 || SL->dtype != RAD_I32)
        return CDNA_NO(RAD_E_DTYPE);

    int64_t M = 0, t_rs = 0, t_cs = 0, xr = 0, x_rs = 0, x_cs = 0, sr = 0, sl_st = 0;
    if (!as_rows(T, R, &M, &t_rs, &t_cs) || M <= 0) return CDNA_NO(RAD_E_SHAPE);
    const int64_t band = cdna_geti_or(a, "M", 0);
    if (band > 0 && M > band) return CDNA_NO(RAD_E_SHAPE);
    if (!as_rows(X, K, &xr, &x_rs, &x_cs) || xr < M) return CDNA_NO(RAD_E_SHAPE);
    if (!as_vec(SL, &sr, &sl_st) || sr < M) return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(LA) < S * R * K || M > 0x7fffffff) return CDNA_NO(RAD_E_SHAPE);

    ShrinkArgs P{};
    P.a = X->data; P.a_rs = x_rs; P.a_cs = x_cs;
    if (XS) {
        /* gemm_nt_q's reading of the stream: [rows, groups] with its own strides, or flat. */
        if (XS->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
        int64_t groups = 0;
        if (XS->rank >= 2) {
            if (XS->shape[XS->rank - 2] < M) return CDNA_NO(RAD_E_SHAPE);
            groups = XS->shape[XS->rank - 1];
            P.s_rs = XS->stride[XS->rank - 2];
            P.s_cs = XS->stride[XS->rank - 1];
        } else {
            const int64_t nel = cdna_numel(XS);
            if (nel < M) return CDNA_NO(RAD_E_SHAPE);
            groups = nel / M;
            P.s_rs = groups;
            P.s_cs = 1;
        }
        if (groups <= 0) return CDNA_NO(RAD_E_SHAPE);
        const int64_t group = grid_block(K, groups);
        const int64_t gp = cdna_geti_or(a, "group", 0);
        if (gp > 0 && (K + gp - 1) / gp != (K + group - 1) / group) return CDNA_NO(RAD_E_SHAPE);
        P.group = (int)group;
        P.as = (const float*)XS->data;
    }
    P.slot = (const int32_t*)SL->data; P.slot_st = sl_st;
    P.la = (const uint16_t*)LA->data;
    pool3(LA, R, K, &P.la_s0, &P.la_s1, &P.la_s2);
    P.t = (float*)T->data; P.t_rs = t_rs; P.t_cs = t_cs;
    /* operand 5, r_scale [S, R]: optional (a call without it, or with an empty one, has none). */
    const RadTensor* RS = a->n_t >= 6 ? present(a, 5) : nullptr;
    if (RS && RS->dtype != RAD_DT_INVALID) {
        if (RS->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
        if (cdna_numel(RS) < S * R) return CDNA_NO(RAD_E_SHAPE);
        P.rs = (const float*)RS->data;
        P.rs_rs = RS->rank >= 2 ? RS->stride[RS->rank - 2] : R;
        P.rs_cs = RS->rank >= 2 ? RS->stride[RS->rank - 1] : 1;
    }
    P.K = (int)K; P.R = (int)R; P.S = (int)S;
    if (!P.as) P.group = (int)K;
    *out = P;
    *adt_out = adt;
    *M_out = M;
    return RAD_OK;
}

int expand_operands(const RadArgs* a, ExpandArgs* out, int* ydt_out, int64_t* M_out)
{
    *M_out = 0;
    if (!a || a->n_t < 5) return CDNA_NO(RAD_E_INVAL);
    const RadTensor *T = present(a, 0), *SL = present(a, 1), *LB = present(a, 2);
    const RadTensor *SC = present(a, 3), *Y = present(a, 4);
    if (!T || !SL || !LB || !SC || !Y) return CDNA_NO(RAD_E_INVAL);
    const int64_t N = cdna_geti_or(a, "N", 0), R = cdna_geti_or(a, "R", 0);
    const int64_t S = cdna_geti_or(a, "S", 0);
    if (N <= 0 || R <= 0 || S <= 0 || R > (1 << 16) || S > (1 << 20)) return CDNA_NO(RAD_E_SHAPE);
    int ydt;
    switch (Y->dtype) {
        case RAD_BF16: ydt = kBF16; break;
        case RAD_F16:  ydt = kF16;  break;
        case RAD_F32:  ydt = kF32;  break;
        default:       return CDNA_NO(RAD_E_DTYPE);
    }
    if (!dtype_agrees(a, Y->dtype)) return CDNA_NO(RAD_E_DTYPE);
    if (T->dtype != RAD_F32 || SC->dtype != RAD_F32 || LB->dtype != RAD_BF16 ||
        SL->dtype != RAD_I32)
        return CDNA_NO(RAD_E_DTYPE);

    int64_t M = 0, y_rs = 0, y_cs = 0, tr = 0, t_rs = 0, t_cs = 0, sr = 0, sl_st = 0;
    if (!as_rows(Y, N, &M, &y_rs, &y_cs) || M <= 0) return CDNA_NO(RAD_E_SHAPE);
    const int64_t band = cdna_geti_or(a, "M", 0);
    if (band > 0 && M > band) return CDNA_NO(RAD_E_SHAPE);
    if (!as_rows(T, R, &tr, &t_rs, &t_cs) || tr < M) return CDNA_NO(RAD_E_SHAPE);
    if (!as_vec(SL, &sr, &sl_st) || sr < M) return CDNA_NO(RAD_E_SHAPE);
    if (cdna_numel(LB) < S * N * R || cdna_numel(SC) < S * N || M > 0x7fffffff)
        return CDNA_NO(RAD_E_SHAPE);

    ExpandArgs P{};
    P.t = (const float*)T->data; P.t_rs = t_rs; P.t_cs = t_cs;
    P.slot = (const int32_t*)SL->data; P.slot_st = sl_st;
    P.lb = (const uint16_t*)LB->data;
    pool3(LB, N, R, &P.lb_s0, &P.lb_s1, &P.lb_s2);
    P.sc = (const float*)SC->data;
    P.sc_rs = SC->rank >= 2 ? SC->stride[SC->rank - 2] : N;
    P.sc_cs = SC->rank >= 2 ? SC->stride[SC->rank - 1] : 1;
    P.y = Y->data; P.y_rs = y_rs; P.y_cs = y_cs;
    P.N = N; P.ntiles = (N + kLT - 1) / kLT; P.R = (int)R; P.S = (int)S;
    *out = P;
    *ydt_out = ydt;
    *M_out = M;
    return RAD_OK;
}

inline hipStream_t hs(RadStream s) { return (hipStream_t)(uintptr_t)s; }
inline int st_of(hipError_t e) { return e == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE); }

template <bool RT>
int expand_launch(const RadArgs* a, RadStream s)
{
    ExpandArgs P{};
    int ydt = 0;
    int64_t M = 0;
    const int rc = expand_operands(a, &P, &ydt, &M);
    if (rc != RAD_OK) return rc;
    if (M * P.ntiles > 0x7fffffff) return CDNA_NO(RAD_E_SHAPE);
    const dim3 grid((unsigned)(M * P.ntiles));
    switch (ydt) {
        case kBF16: CDNA_KLAUNCH(CDNA_KNAME((lora_expand_kernel<kBF16, RT>)), grid, dim3(kLT), hs(s), P); break;
        case kF16:  CDNA_KLAUNCH(CDNA_KNAME((lora_expand_kernel<kF16, RT>)),  grid, dim3(kLT), hs(s), P); break;
        default:    CDNA_KLAUNCH(CDNA_KNAME((lora_expand_kernel<kF32, RT>)),  grid, dim3(kLT), hs(s), P); break;
    }
    return st_of(hipGetLastError());
}

}  // namespace

/* operands: a, a_scale?, slot, lora_a, t */
extern "C" int cdna_rad_lora_shrink(const RadArgs* a, RadStream s)
{
    ShrinkArgs P{};
    int adt = 0;
    int64_t M = 0;
    const int rc = shrink_operands(a, &P, &adt, &M);
    if (rc != RAD_OK) return rc;
    /* The MFMA row: bf16 activations with no scale stream, K whole 32-wide chunks, and both
     * operands' rows 16-byte aligned. Anything else takes the scalar kernel below, whose bytes
     * libref's tolerance holds; the choice is the operands' layout, never M. */
    const bool mfma = adt == kBF16 && !P.as && P.K % kMChunk == 0 && P.a_cs == 1 && P.la_s2 == 1 &&
                      (uintptr_t)P.a % 16 == 0 && (uintptr_t)P.la % 16 == 0 && P.a_rs % 8 == 0 &&
                      P.la_s1 % 8 == 0 && P.la_s0 % 8 == 0;
    if (mfma) {
        const dim3 grid((unsigned)((M + kLWaves * kMRows - 1) / (kLWaves * kMRows)));
        CDNA_KLAUNCH(lora_shrink_mfma_kernel, grid, dim3(kLT), hs(s), P, (int)M);
        return st_of(hipGetLastError());
    }
    const dim3 grid((unsigned)M);
    switch (adt) {
        case kBF16: CDNA_KLAUNCH(CDNA_KNAME((lora_shrink_kernel<kBF16>)), grid, dim3(kLT), hs(s), P); break;
        case kF16:  CDNA_KLAUNCH(CDNA_KNAME((lora_shrink_kernel<kF16>)),  grid, dim3(kLT), hs(s), P); break;
        case kF32:  CDNA_KLAUNCH(CDNA_KNAME((lora_shrink_kernel<kF32>)),  grid, dim3(kLT), hs(s), P); break;
        case kE4M3: CDNA_KLAUNCH(CDNA_KNAME((lora_shrink_kernel<kE4M3>)), grid, dim3(kLT), hs(s), P); break;
        case kE5M2: CDNA_KLAUNCH(CDNA_KNAME((lora_shrink_kernel<kE5M2>)), grid, dim3(kLT), hs(s), P); break;
        default:    CDNA_KLAUNCH(CDNA_KNAME((lora_shrink_kernel<kI8>)),   grid, dim3(kLT), hs(s), P); break;
    }
    return st_of(hipGetLastError());
}

/* operands: t, slot, lora_b, scale, y (inout) */
extern "C" int cdna_rad_lora_expand(const RadArgs* a, RadStream s) { return expand_launch<false>(a, s); }

extern "C" int cdna_rad_lora_expand_mm(const RadArgs* a, RadStream s)
{
    ExpandArgs P{};
    int ydt = 0;
    int64_t M = 0;
    const int rc = expand_operands(a, &P, &ydt, &M);
    if (rc != RAD_OK) return rc;
    const long long rt = (M + kExRowsB - 1) / kExRowsB, nt = (P.N + kExCols - 1) / kExCols;
    if (rt > 65535 || nt > 0x7fffffff) return CDNA_NO(RAD_E_SHAPE);
    /* The MFMA row: bf16 y, R a multiple of 8 (a lane group's run), N whole 128-column tiles,
     * every operand's rows 16-byte aligned -- the generators' passes, including the quarter- and
     * half-rank variants a slot's small adapters run at. Otherwise the scalar kernel with t
     * rounded to bf16, the same contract; the choice is the operands' layout, never M. */
    const bool mfma = ydt == kBF16 && P.R % 8 == 0 && P.N % kExCols == 0 && P.lb_s2 == 1 &&
                      (uintptr_t)P.lb % 16 == 0 && P.lb_s1 % 8 == 0 && P.lb_s0 % 8 == 0 &&
                      P.t_cs == 1 && (uintptr_t)P.t % 16 == 0 && P.t_rs % 4 == 0 &&
                      P.y_cs == 1 && (uintptr_t)P.y % 16 == 0 && P.y_rs % 8 == 0 &&
                      P.sc_cs == 1 && (uintptr_t)P.sc % 16 == 0 && P.sc_rs % 4 == 0;
    if (!mfma) return expand_launch<true>(a, s);
    const dim3 grid((unsigned)nt, (unsigned)rt);
    CDNA_KLAUNCH(lora_expand_mfma_kernel, grid, dim3(kLT), hs(s), P, (int)M);
    return st_of(hipGetLastError());
}
