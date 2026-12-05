/* cdna_gdn_chunk.hip -- the gated delta net's chunked prefill on AMD CDNA1 (gfx908, Instinct MI100,
 * Wave64, MFMA): `gdn_kkt_solve` (the chunk preamble, a triangular inverse) and `gdn_chunk_scan`
 * (the chunked scan with the recurrent state held in MFMA accumulators).
 *
 * Both are compiled for head_k = head_v = 128 and chunk = 64; `chunk` is RAD_DERIVED and the rows
 * state it with C_EQ("chunk", 64). The arithmetic is libref's (libref/ref_gdn.cpp, file header):
 *
 *     kkt_solve   A  = (I + strict_lower(diag(beta) . K K^T . e^{g_i - g_j}))^{-1}
 *     chunk_scan  U  = K S^T        W  = beta . (V - e^{g} . U)     V' = A W
 *                 sA = scale . e^{g_i - g_j} . tril(Q K^T)
 *                 O  = scale . e^{g} . (Q S^T) + sA V'
 *                 S  = e^{g_last} S + V'^T (e^{g_last - g} . K)
 *
 * with g the gate cumsum restarted at every chunk boundary (non-increasing, never positive), so
 * every decay factor formed is a pair difference <= 0 and none can overflow.
 *
 * Matrix products use v_mfma_f32_16x16x16f16. bf16 activations widen to f16 exactly for the
 * l2-normalised q and k and for any |v| < 65504 (f16 keeps 11 significant bits to bf16's 8); the
 * intermediates (S, W, V', sA, the decayed K) are rounded to f16 once per chunk, which is finer
 * than the bf16 libr4d uses. Accumulation is fp32. The triangular inverse is fp32-grade: forward
 * substitution on the 16x16 diagonal blocks and split hi/lo f16 MFMA merges (see gdn_kkt_solve).
 * (A |v| or |S| above 65504 would overflow f16; bf16 values under 2^-14 lose bits as f16
 * subnormals. Neither occurs on l2-normalised q/k and model-scale v.)
 *
 * MFMA 16x16x16 f16 fragments (r = lane & 15, q = lane >> 4): A holds row r, k = 4q..4q+3; B holds
 * column r, k = 4q..4q+3; D holds column r, rows 4q..4q+3. Both operands are therefore read as
 * k-contiguous rows ([m][k] and [n][k]) from LDS.
 */

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

#include "cdna_plugin.h"
#include "cdna_common.h"
#include "cdna_codecs.h"
#include "cdna_args.h"
#include "cdna_launch.h"

namespace {

enum : int {
    kGdnK     = 128,           /* head_k */
    kGdnV     = 128,           /* head_v */
    kGdnC     = 64,            /* chunk */
    kGdnBV    = 64,            /* value columns per chunk-scan workgroup */
    kGdnThr   = 256,           /* four Wave64s */
    kGdnKP    = 136,           /* pitch of the [.][128] f16 buffers (272 B, 8-byte aligned) */
    kGdnCP    = 72,            /* pitch of the [.][64] f16 buffers (144 B, 16-byte aligned) */
};

/* A workgroup barrier that orders LDS only. __syncthreads(), and on gfx908 even a bare
 * __builtin_amdgcn_s_barrier, drains every memory counter first, which would wait out the next
 * chunk's prefetch (issued right after barrier (1)) at barrier (2). Neither kernel reads back global
 * memory written by its own workgroup. */
__device__ __forceinline__ void gdn_lds_barrier()
{
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#endif
}

/* ---------------------------------------------------------------- small helpers */

__device__ __forceinline__ v4half gdn_frag(const _Float16* base, int pitch, int row0, int k0,
                                           int lane)
{
    return *(const v4half*)(base + (row0 + (lane & 15)) * pitch + k0 + 4 * (lane >> 4));
}

__device__ __forceinline__ _Float16 gdn_h(float x) { return (_Float16)x; }

__device__ __forceinline__ float gdn_bf(uint32_t bits16) { return __uint_as_float(bits16 << 16); }

/* four bf16 (one uint2) widened to f16 */
__device__ __forceinline__ v4half gdn_bf4_h(uint2 u)
{
    v4half r;
    r[0] = gdn_h(gdn_bf(u.x & 0xffffu));
    r[1] = gdn_h(gdn_bf(u.x >> 16));
    r[2] = gdn_h(gdn_bf(u.y & 0xffffu));
    r[3] = gdn_h(gdn_bf(u.y >> 16));
    return r;
}

__device__ __forceinline__ void gdn_st4h(_Float16* p, float a, float b, float c, float d)
{
    v4half r;
    r[0] = gdn_h(a); r[1] = gdn_h(b); r[2] = gdn_h(c); r[3] = gdn_h(d);
    *(v4half*)p = r;
}

/* eight bf16 (one uint4) widened to f16 and stored as 16 bytes */
__device__ __forceinline__ void gdn_st8_bf(_Float16* p, uint4 u)
{
    *(v4half*)p       = gdn_bf4_h(make_uint2(u.x, u.y));
    *(v4half*)(p + 4) = gdn_bf4_h(make_uint2(u.z, u.w));
}

/* ================================================================ gdn_kkt_solve
 *
 * One workgroup per (chunk, k head). The gram K K^T (f16 MFMA, fp32 accumulate) is formed once
 * and kept in LDS as fp32; each v head of the group then forms M[i][l] = beta_i e^{g_i - g_l}
 * G[i][l] (i > l) and inverts the unit lower triangular I + M, blocked 16 -> 32 -> 64:
 *
 *   1. the four 16x16 diagonal blocks by fp32 forward substitution, one wave each, lane c owning
 *      column c;
 *   2. the two 32-merges   X10 = -D1 (M10 D0);
 *   3. the 64-merge        X[32:, :32] = -Q^-1 (R P^-1).
 *
 * The merge products are MFMA with each fp32 operand split into f16 hi + lo parts
 * (a b ~ ah bh + ah bl + al bh), about 22 bits, so the inverse stays fp32-grade. The decay is
 * applied per element, e^{g_i - g_l} with l < i, which is <= 1 and cannot overflow.
 */
/* Packed strictly lower gram: row i starts at i (i - 1) / 2. */
__device__ __forceinline__ int kkt_gidx(int i, int j) { return (i * (i - 1) >> 1) + j; }

/* 30.5 KB, so two workgroups share a CU. */
struct KktSmem {
    union {
        _Float16 k[kGdnC][kGdnKP];             /* the chunk's keys, f16 (dead after the gram) */
        float    X[kGdnC][kGdnC + 4];          /* M, then its inverse in place */
    } u;
    float G[kGdnC * (kGdnC - 1) / 2];          /* the gram's strictly lower part, fp32 */
    float T[32][36];                           /* the 64-merge's R P^-1 */
    float gg[kGdnC], bt[kGdnC];                /* this head's gate cumsum and beta */
};

/* acc += a b for fp32 a (row r of A, k = 4q..4q+3) and b (column r of B, same k), split. */
__device__ __forceinline__ v4float gdn_mfma_x3(const float a[4], const float b[4], v4float acc)
{
    v4half ah, al, bh, bl;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        ah[e] = gdn_h(a[e]); al[e] = gdn_h(a[e] - (float)ah[e]);
        bh[e] = gdn_h(b[e]); bl[e] = gdn_h(b[e] - (float)bh[e]);
    }
    acc = mfma_f16(al, bh, acc);
    acc = mfma_f16(ah, bl, acc);
    return mfma_f16(ah, bh, acc);
}

/* A operand: row (row0 + r) of X, columns col0 + 4q .. +3 (one float4). */
__device__ __forceinline__ void gdn_ldA(const float (*X)[kGdnC + 4], int row0, int col0, int lane,
                                        float a[4])
{
    const float4 v = *(const float4*)&X[row0 + (lane & 15)][col0 + 4 * (lane >> 4)];
    a[0] = v.x; a[1] = v.y; a[2] = v.z; a[3] = v.w;
}
/* B operand from a row-major [k][n] buffer: column (col0 + r), rows row0 + 4q .. +3. */
template <int P>
__device__ __forceinline__ void gdn_ldB(const float (*X)[P], int row0, int col0, int lane,
                                        float b[4])
{
    const int c = col0 + (lane & 15), r0 = row0 + 4 * (lane >> 4);
#pragma unroll
    for (int e = 0; e < 4; ++e) b[e] = X[r0 + e][c];
}

template <int ADT /* 0 = bf16 A, 1 = f32 A */>
__global__ __launch_bounds__(kGdnThr) CDNA_WAVES(2) void gdn_kkt_kernel(
    const uint16_t* __restrict__ k, long k_ld, const float* __restrict__ beta, long b_ld,
    const float* __restrict__ g, long g_ld, void* __restrict__ Ao, long a_ld,
    const int* __restrict__ cu, int N, int grp)
{
    __shared__ KktSmem s;
    const int tid = threadIdx.x, w = tid >> 6, lane = tid & 63;
    const int r = lane & 15, qd = lane >> 4;
    const int hk = blockIdx.y;

    /* The grid is an upper bound on the chunk count (no device-to-host read to size it); surplus
     * workgroups exit here. */
    int bos = 0, t0 = 0, rows = 0;
    {
        int acc = 0, n = -1;
        const int want = blockIdx.x;
        for (int i = 0; i < N; ++i) {
            const int b = cu[i], e = cu[i + 1];
            const int nc = e > b ? (e - b + kGdnC - 1) / kGdnC : 0;
            if (want < acc + nc) {
                n = i; bos = b; t0 = (want - acc) * kGdnC; rows = min(kGdnC, e - b - t0);
                break;
            }
            acc += nc;
        }
        if (n < 0) return;
    }
    const size_t tok0 = (size_t)bos + t0;

    /* ---- stage k (bf16 -> f16), rows past the chunk end zeroed */
    {
        const uint16_t* kp = k + tok0 * k_ld + (size_t)hk * kGdnK;
#pragma unroll
        for (int u = 0; u < kGdnC * kGdnK / 8 / kGdnThr; ++u) {
            const int idx = tid + u * kGdnThr;
            const int rr = idx >> 4, c = (idx & 15) * 8;
            uint4 val = make_uint4(0u, 0u, 0u, 0u);
            if (rr < rows) val = *(const uint4*)(kp + (size_t)rr * k_ld + c);
            gdn_st8_bf(&s.u.k[rr][c], val);
        }
    }
    gdn_lds_barrier();

    /* ---- the gram's lower tiles (mt >= nt): 10 tiles over 4 waves, strictly lower part kept */
    v4float gacc[3];
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        gacc[t] = (v4float){ 0.f, 0.f, 0.f, 0.f };
        const int ti = w + 4 * t;
        if (ti < 10) {
            int mt = 0, nt = ti;
            while (nt > mt) { nt -= mt + 1; ++mt; }
#pragma unroll
            for (int ks = 0; ks < kGdnK / 16; ++ks)
                gacc[t] = mfma_f16(gdn_frag(&s.u.k[0][0], kGdnKP, mt * 16, ks * 16, lane),
                                   gdn_frag(&s.u.k[0][0], kGdnKP, nt * 16, ks * 16, lane), gacc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < 3; ++t) {
        const int ti = w + 4 * t;
        if (ti < 10) {
            int mt = 0, nt = ti;
            while (nt > mt) { nt -= mt + 1; ++mt; }
            const int j = nt * 16 + r;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int i = mt * 16 + 4 * qd + e;
                if (j < i) s.G[kkt_gidx(i, j)] = gacc[t][e];
            }
        }
    }
    /* M overwrites k: the barrier after the first head's gates orders it after every wave's
     * gram */

    for (int hh = 0; hh < grp; ++hh) {
        const int hv = hk * grp + hh;
        if (tid < kGdnC) {
            const bool ok = tid < rows;
            s.gg[tid] = ok ? g[(tok0 + tid) * g_ld + hv] : 0.f;
            s.bt[tid] = ok ? beta[(tok0 + tid) * b_ld + hv] : 0.f;
        }
        gdn_lds_barrier();

        /* ---- M, strictly lower; padding rows and columns zero (they feed no live row) */
#pragma unroll
        for (int u = 0; u < kGdnC * kGdnC / kGdnThr; ++u) {
            const int idx = tid + u * kGdnThr;
            const int i = idx >> 6, j = idx & 63;
            float m = 0.f;
            if (j < i && i < rows) m = s.bt[i] * __expf(s.gg[i] - s.gg[j]) * s.G[kkt_gidx(i, j)];
            s.u.X[i][j] = m;
        }
        gdn_lds_barrier();

        /* ---- 1. diagonal block w: D = (I + N)^-1, lane c (< 16) owns column c */
        {
            const int b0 = w * 16;
            float x[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                float acc = (r == i) ? 1.f : 0.f;
#pragma unroll
                for (int l = 0; l < i; ++l) acc -= s.u.X[b0 + i][b0 + l] * x[l];
                x[i] = acc;
            }
            /* every lane of the wave has read the block before any writes it */
            __builtin_amdgcn_wave_barrier();
            if (lane < 16) {
#pragma unroll
                for (int i = 0; i < 16; ++i) s.u.X[b0 + i][b0 + r] = x[i];
            }
        }
        gdn_lds_barrier();

        /* ---- 2. the 32-merges: X10 = -D1 (M10 D0), waves 0 and 1 */
        if (w < 2) {
            const int r0 = w * 32;
            float a[4], b[4];
            v4float c1 = { 0.f, 0.f, 0.f, 0.f };
            gdn_ldA(s.u.X, r0 + 16, r0, lane, a);                  /* M10 */
            gdn_ldB<kGdnC + 4>(s.u.X, r0, r0, lane, b);            /* D0 */
            c1 = gdn_mfma_x3(a, b, c1);
            /* c1's D layout (column r, rows 4q..) is already a B operand */
            v4float c2 = { 0.f, 0.f, 0.f, 0.f };
            gdn_ldA(s.u.X, r0 + 16, r0 + 16, lane, a);             /* D1 */
            const float cb[4] = { c1[0], c1[1], c1[2], c1[3] };
            c2 = gdn_mfma_x3(a, cb, c2);
#pragma unroll
            for (int e = 0; e < 4; ++e) s.u.X[r0 + 16 + 4 * qd + e][r0 + r] = -c2[e];
        }
        gdn_lds_barrier();

        /* ---- 3. the 64-merge: Y = R P^-1 (tile w of 2x2), then X[32:, :32] = -Q^-1 Y */
        {
            const int mt = w >> 1, nt = w & 1;
            v4float y = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                if (ks < nt) continue;                           /* P^-1 is lower */
                float a[4], b[4];
                gdn_ldA(s.u.X, 32 + mt * 16, ks * 16, lane, a);
                gdn_ldB<kGdnC + 4>(s.u.X, ks * 16, nt * 16, lane, b);
                y = gdn_mfma_x3(a, b, y);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) s.T[mt * 16 + 4 * qd + e][nt * 16 + r] = y[e];
        }
        gdn_lds_barrier();
        {
            const int mt = w >> 1, nt = w & 1;
            v4float z = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                if (ks > mt) continue;                           /* Q^-1 is lower */
                float a[4], b[4];
                gdn_ldA(s.u.X, 32 + mt * 16, 32 + ks * 16, lane, a);
                gdn_ldB<36>(s.T, ks * 16, nt * 16, lane, b);
                z = gdn_mfma_x3(a, b, z);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) s.u.X[32 + mt * 16 + 4 * qd + e][nt * 16 + r] = -z[e];
        }
        gdn_lds_barrier();

        /* ---- store the live rows; one row of A is 64 contiguous elements */
        {
            const size_t obase = tok0 * a_ld + (size_t)hv * kGdnC;
#pragma unroll
            for (int u = 0; u < kGdnC * kGdnC / 4 / kGdnThr; ++u) {
                const int idx = tid + u * kGdnThr;
                const int i = idx >> 4, c = (idx & 15) * 4;
                if (i < rows) {
                    const float4 x = *(const float4*)&s.u.X[i][c];
                    const size_t off = obase + (size_t)i * a_ld + c;
                    if (ADT) *(float4*)((float*)Ao + off) = x;
                    else *(uint2*)((uint16_t*)Ao + off) =
                        make_uint2(f32x2_to_bf16x2(x.x, x.y), f32x2_to_bf16x2(x.z, x.w));
                }
            }
        }
        gdn_lds_barrier();
    }
}

/* ================================================================ gdn_chunk_scan
 *
 * One workgroup of eight Wave64s per (64 value columns, v head, sequence); the chunks of a
 * sequence run in order with the state [64 v][128 k] resident in fp32 MFMA accumulators (wave w
 * owns k tile w against all four v tiles). Wave w owns token tile mt = w & 3 and the half
 * hf = w >> 2 of the v tiles (and of the j tiles of P^T), so two waves share each SIMD and hide
 * each other's LDS latency.
 *
 *   main loop over d:   U = K S^T  (token x v)      O^T = S Q^T  (v x token)
 *                       P^T = K Q^T (j x i)
 *   W^T, sA      -> LDS                                   barrier (2)
 *   V' = A W     (A rows from HBM)  -> V'^T in LDS;  K *= e^{g_last - g}
 *                                                         barrier (3)
 *   O^T += V'^T sA^T, store;  S = e^{g_last} S + (gs K)^T V' -> f16 S in LDS   barrier (4)
 *
 * A is read only on and below the diagonal (libref reads A[i][j] for j <= i), so whatever a
 * caller left above it does not matter. The next chunk's operands are loaded into registers right
 * after barrier (1) and staged at the top of the next iteration.
 */
enum : int { kCsThr = 512 };

struct CsSmem {
    _Float16 k[kGdnC][kGdnKP];     /* K chunk [j][d]; scaled by e^{g_last - g_j} after (2) */
    _Float16 S[kGdnBV][kGdnKP];    /* the state, f16, [v][d] */
    _Float16 Wt[kGdnBV][kGdnCP];   /* W^T [v][j] */
    _Float16 Vt[kGdnC][kGdnCP];    /* V staged as [j][v]; then V'^T as [v][j] */
    _Float16 sA[kGdnC][kGdnCP];    /* sA [i][j] */
    float ge[kGdnC], gg[kGdnC], gs[kGdnC], bt[kGdnC];
};

template <int ADT, int SDT /* 0 = f32 state, 1 = f16 */, bool H0, bool HT>
__global__ __launch_bounds__(kCsThr) void gdn_chunk_scan_kernel(
    const uint16_t* __restrict__ q, long q_ld, const uint16_t* __restrict__ k, long k_ld,
    const uint16_t* __restrict__ v, long v_ld, const void* __restrict__ Am, long a_ld,
    const float* __restrict__ g, long g_ld, const float* __restrict__ beta, long b_ld,
    const void* __restrict__ h0, long h0_slot, long h0_head,
    void* __restrict__ ht, long ht_slot, long ht_head,
    uint16_t* __restrict__ o, long o_ld, const int* __restrict__ cu,
    const int* __restrict__ sidx, long sidx_ld, int grp, float scale)
{
    __shared__ CsSmem s;
    const int tid = threadIdx.x, lane = tid & 63;
    const int w = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int r = lane & 15, qd = lane >> 4;
    const int v0 = blockIdx.x * kGdnBV, h = blockIdx.y, n = blockIdx.z;
    const int hk = h / grp;
    const int tb = cu[n], te = cu[n + 1];
    const long slot = sidx ? (long)sidx[(size_t)n * sidx_ld] : (long)n;
    if (slot < 0) return;                                  /* a padded row owns no state */
    const int nchunk = te > tb ? (te - tb + kGdnC - 1) / kGdnC : 0;
    const int mt = w & 3, hf = w >> 2;

    /* ---- the state: St[vt] is tile (k tile w, v tile vt), D layout:
     *      column v = 16 vt + r, rows d = 16 w + 4 qd + e */
    v4float St[4];
#pragma unroll
    for (int vt = 0; vt < 4; ++vt) {
        const size_t off = (size_t)(v0 + vt * 16 + r) * kGdnK + w * 16 + 4 * qd;
        if constexpr (H0) {
            const size_t b0 = (size_t)slot * h0_slot + (size_t)h * h0_head;
            if constexpr (SDT) {
                const v4half x = *(const v4half*)((const _Float16*)h0 + b0 + off);
                St[vt] = (v4float){ (float)x[0], (float)x[1], (float)x[2], (float)x[3] };
            } else {
                const float4 x = *(const float4*)((const float*)h0 + b0 + off);
                St[vt] = (v4float){ x.x, x.y, x.z, x.w };
            }
        } else {
            St[vt] = (v4float){ 0.f, 0.f, 0.f, 0.f };
        }
    }
#define CS_SWRITE()                                                                          \
    _Pragma("unroll") for (int vt_ = 0; vt_ < 4; ++vt_)                                      \
        gdn_st4h(&s.S[vt_ * 16 + r][w * 16 + 4 * qd], St[vt_][0], St[vt_][1], St[vt_][2],    \
                 St[vt_][3]);
    CS_SWRITE();

    /* Next-chunk operands, loaded a chunk of compute ahead; rows past the chunk end load zero. */
    const int irow = mt * 16 + r;
    enum : int { NKB = kGdnC * kGdnK / 8 / kCsThr, NVB = kGdnC * kGdnBV / 8 / kCsThr };
    uint4 kb[NKB], vb[NVB];
    uint2 qb[kGdnK / 16];
    using ABuf = typename std::conditional<ADT != 0, float4, uint2>::type;
    ABuf ab[kGdnC / 16];
    float gr = 0.f, br = 0.f, glr = 0.f;
    auto prefetch = [&](int cj) {
        const int c0 = tb + cj * kGdnC, nv = min(kGdnC, te - c0);
        const uint16_t* kp = k + (size_t)c0 * k_ld + (size_t)hk * kGdnK;
#pragma unroll
        for (int u = 0; u < NKB; ++u) {
            const int idx = tid + u * kCsThr;
            const int rr = idx >> 4, c = (idx & 15) * 8;
            kb[u] = rr < nv ? *(const uint4*)(kp + (size_t)rr * k_ld + c) : make_uint4(0u, 0u, 0u, 0u);
        }
        const uint16_t* vp = v + (size_t)c0 * v_ld + (size_t)h * kGdnV + v0;
#pragma unroll
        for (int u = 0; u < NVB; ++u) {
            const int idx = tid + u * kCsThr;
            const int rr = idx >> 3, c = (idx & 7) * 8;
            vb[u] = rr < nv ? *(const uint4*)(vp + (size_t)rr * v_ld + c) : make_uint4(0u, 0u, 0u, 0u);
        }
        const uint16_t* qp = q + (size_t)(c0 + irow) * q_ld + (size_t)hk * kGdnK + 4 * qd;
#pragma unroll
        for (int ks = 0; ks < kGdnK / 16; ++ks)
            qb[ks] = irow < nv ? *(const uint2*)(qp + ks * 16) : make_uint2(0u, 0u);
#pragma unroll
        for (int ks = 0; ks < kGdnC / 16; ++ks) {
            const size_t off = (size_t)(c0 + irow) * a_ld + (size_t)h * kGdnC + ks * 16 + 4 * qd;
            if constexpr (ADT != 0)
                ab[ks] = (irow < nv && ks <= mt) ? *(const float4*)((const float*)Am + off)
                                                 : make_float4(0.f, 0.f, 0.f, 0.f);
            else
                ab[ks] = (irow < nv && ks <= mt) ? *(const uint2*)((const uint16_t*)Am + off)
                                                 : make_uint2(0u, 0u);
        }
        glr = g[(size_t)(c0 + nv - 1) * g_ld + h];
        /* unconditional (clamped) so the loads sit in no branch: a branch would drain vmcnt,
         * prefetch included, where it joins */
        const int tg = min(tid & (kGdnC - 1), nv - 1);
        gr = g[(size_t)(c0 + tg) * g_ld + h];
        br = beta[(size_t)(c0 + tg) * b_ld + h];
    };
    if (nchunk > 0) prefetch(0);

    for (int ci = 0; ci < nchunk; ++ci) {
        const int c0 = tb + ci * kGdnC, nval = min(kGdnC, te - c0);
        const float glast = glr;

        /* ---- stage K (f16, [j][d]) and V ([j][v]) */
#pragma unroll
        for (int u = 0; u < NKB; ++u) {
            const int idx = tid + u * kCsThr;
            gdn_st8_bf(&s.k[idx >> 4][(idx & 15) * 8], kb[u]);
        }
#pragma unroll
        for (int u = 0; u < NVB; ++u) {
            const int idx = tid + u * kCsThr;
            gdn_st8_bf(&s.Vt[idx >> 3][(idx & 7) * 8], vb[u]);
        }
        if (tid < kGdnC) {
            const bool ok = tid < nval;
            const float gv = ok ? gr : glast;
            /* A padding row takes g_last (the chunk minimum), so its pair exponents stay <= 0. */
            s.gg[tid] = gv;
            s.ge[tid] = __expf(gv);
            s.gs[tid] = ok ? __expf(glast - gv) : 0.f;
            s.bt[tid] = ok ? br : 0.f;
        }
        /* this wave's Q rows (token tile mt) and A rows; A only on and below the diagonal */
        v4half aq[kGdnK / 16];
#pragma unroll
        for (int ks = 0; ks < kGdnK / 16; ++ks) aq[ks] = gdn_bf4_h(qb[ks]);
        v4half aA[kGdnC / 16];
#pragma unroll
        for (int ks = 0; ks < kGdnC / 16; ++ks) {
            const int j0 = ks * 16 + 4 * qd;
            float x[4];
            if constexpr (ADT != 0) {
                x[0] = ab[ks].x; x[1] = ab[ks].y; x[2] = ab[ks].z; x[3] = ab[ks].w;
            } else {
                x[0] = gdn_bf(ab[ks].x & 0xffffu); x[1] = gdn_bf(ab[ks].x >> 16);
                x[2] = gdn_bf(ab[ks].y & 0xffffu); x[3] = gdn_bf(ab[ks].y >> 16);
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) if (j0 + e > irow) x[e] = 0.f;
            aA[ks] = (v4half){ gdn_h(x[0]), gdn_h(x[1]), gdn_h(x[2]), gdn_h(x[3]) };
        }
        gdn_lds_barrier();                                                 /* (1) */
        if (ci + 1 < nchunk) prefetch(ci + 1);

        /* ---- U = K S^T and O^T = S Q^T on v tiles 2hf, 2hf+1;  P^T = K Q^T on j tiles 2hf, 2hf+1.
         *      Tiles above the diagonal are computed and masked: a wave-dependent trip count
         *      would put branches in the loop. */
        v4float U[2], OT[2], PT[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            U[i] = (v4float){ 0.f, 0.f, 0.f, 0.f };
            OT[i] = U[i]; PT[i] = U[i];
        }
#pragma unroll
        for (int ks = 0; ks < kGdnK / 16; ++ks) {
            const v4half ak = gdn_frag(&s.k[0][0], kGdnKP, mt * 16, ks * 16, lane);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int t16 = (2 * hf + i) * 16;
                const v4half bs = gdn_frag(&s.S[0][0], kGdnKP, t16, ks * 16, lane);
                const v4half kj = gdn_frag(&s.k[0][0], kGdnKP, t16, ks * 16, lane);
                U[i]  = mfma_f16(ak, bs, U[i]);
                OT[i] = mfma_f16(bs, aq[ks], OT[i]);
                PT[i] = mfma_f16(kj, aq[ks], PT[i]);
            }
        }

        /* ---- W^T = (beta . (V - ge . U))^T  and  sA */
        {
            const int tok0 = mt * 16 + 4 * qd;
            const float4 bq = *(const float4*)&s.bt[tok0];
            const float4 gq = *(const float4*)&s.ge[tok0];
            const float bqa[4] = { bq.x, bq.y, bq.z, bq.w }, gqa[4] = { gq.x, gq.y, gq.z, gq.w };
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int vc = (2 * hf + i) * 16 + r;
                float wv[4];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    wv[e] = bqa[e] * ((float)s.Vt[tok0 + e][vc] - gqa[e] * U[i][e]);
                gdn_st4h(&s.Wt[vc][tok0], wv[0], wv[1], wv[2], wv[3]);
            }
            /* P^T tile: column i = 16 mt + r, rows j = 16 jt + 4 qd + e */
            const int ii = mt * 16 + r;
            const float gi = s.gg[ii];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int j0 = (2 * hf + i) * 16 + 4 * qd;
                const float4 gj = *(const float4*)&s.gg[j0];
                const float gja[4] = { gj.x, gj.y, gj.z, gj.w };
                float a4[4];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float ex = __expf(fminf(gi - gja[e], 0.f));
                    a4[e] = (j0 + e <= ii) ? scale * ex * PT[i][e] : 0.f;
                }
                gdn_st4h(&s.sA[ii][j0], a4[0], a4[1], a4[2], a4[3]);
            }
            /* O^T: column i = 16 mt + r, scaled by scale . e^{g_i} */
            const float og = scale * s.ge[ii];
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int e = 0; e < 4; ++e) OT[i][e] *= og;
        }
        gdn_lds_barrier();                                                 /* (2) */

        /* ---- V' = A W  ->  V'^T [v][i]  (V's staging is dead after (2)) */
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int t16 = (2 * hf + i) * 16;
            v4float d = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
            for (int ks = 0; ks < kGdnC / 16; ++ks)
                d = mfma_f16(aA[ks], gdn_frag(&s.Wt[0][0], kGdnCP, t16, ks * 16, lane), d);
            gdn_st4h(&s.Vt[t16 + r][mt * 16 + 4 * qd], d[0], d[1], d[2], d[3]);
        }
        /* ---- K <- e^{g_last - g_j} K in place, for the state update (raw K is dead after (2)) */
#pragma unroll
        for (int u = 0; u < kGdnC * kGdnK / 4 / kCsThr; ++u) {
            const int idx = tid + u * kCsThr;
            const int jj = idx >> 5, c = (idx & 31) * 4;
            const float f = s.gs[jj];
            const v4half x = *(const v4half*)&s.k[jj][c];
            gdn_st4h(&s.k[jj][c], (float)x[0] * f, (float)x[1] * f, (float)x[2] * f,
                     (float)x[3] * f);
        }
        gdn_lds_barrier();                                                 /* (3) */

        /* ---- O^T += V'^T sA^T, store */
        {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int t16 = (2 * hf + i) * 16;
#pragma unroll
                for (int ks = 0; ks < kGdnC / 16; ++ks)
                    OT[i] = mfma_f16(gdn_frag(&s.Vt[0][0], kGdnCP, t16, ks * 16, lane),
                                     gdn_frag(&s.sA[0][0], kGdnCP, mt * 16, ks * 16, lane), OT[i]);
            }
            const int ii = mt * 16 + r;
            if (ii < nval) {
                uint16_t* op = o + (size_t)(c0 + ii) * o_ld + (size_t)h * kGdnV + v0 + 4 * qd;
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    *(uint2*)(op + (2 * hf + i) * 16) =
                        make_uint2(f32x2_to_bf16x2(OT[i][0], OT[i][1]),
                                   f32x2_to_bf16x2(OT[i][2], OT[i][3]));
            }
        }

        /* ---- S = e^{g_last} S + (gs K)^T V'  (k tile w, all v tiles) */
        {
            const float el = __expf(glast);
#pragma unroll
            for (int vt = 0; vt < 4; ++vt)
#pragma unroll
                for (int e = 0; e < 4; ++e) St[vt][e] *= el;
            const int dcol = w * 16 + r;
#pragma unroll
            for (int ks = 0; ks < kGdnC / 16; ++ks) {
                const int j0 = ks * 16 + 4 * qd;
                const v4half ak = { s.k[j0][dcol], s.k[j0 + 1][dcol], s.k[j0 + 2][dcol],
                                    s.k[j0 + 3][dcol] };
#pragma unroll
                for (int vt = 0; vt < 4; ++vt)
                    St[vt] = mfma_f16(ak, gdn_frag(&s.Vt[0][0], kGdnCP, vt * 16, ks * 16, lane),
                                      St[vt]);
            }
        }
        /* s.S was last read before (2) */
        CS_SWRITE();
        gdn_lds_barrier();                                                 /* (4) */
    }
#undef CS_SWRITE

    if constexpr (HT) {
        const size_t b0 = (size_t)slot * ht_slot + (size_t)h * ht_head;
#pragma unroll
        for (int vt = 0; vt < 4; ++vt) {
            const size_t off = b0 + (size_t)(v0 + vt * 16 + r) * kGdnK + w * 16 + 4 * qd;
            if constexpr (SDT) {
                *(v4half*)((_Float16*)ht + off) = (v4half){ gdn_h(St[vt][0]), gdn_h(St[vt][1]),
                                                            gdn_h(St[vt][2]), gdn_h(St[vt][3]) };
            } else {
                *(float4*)((float*)ht + off) =
                    make_float4(St[vt][0], St[vt][1], St[vt][2], St[vt][3]);
            }
        }
    }
}

/* ================================================================ host-side operand checks */

/* [N+1] i32 cu, dense. */
static int gdn_seqs(const RadTensor* cu, int* N)
{
    if (!cu || cu->dtype != RAD_I32) return CDNA_NO(cu ? RAD_E_DTYPE : RAD_E_INVAL);
    if (cu->rank != 1 || cu->shape[0] < 2) return CDNA_NO(RAD_E_SHAPE);
    if (cu->stride[0] != 1) return CDNA_NO(RAD_E_STRIDE);
    *N = (int)(cu->shape[0] - 1);
    return RAD_OK;
}

/* A [tokens, heads, width] (or flattened [tokens, heads*width]) bf16/f32 view whose heads are
 * dense: token pitch out in *ld, head count in *nh, token count in *nt. */
static int gdn_heads(const RadTensor* t, long long width, long long* nt, long long* nh,
                     long long* ld)
{
    if (!t) return CDNA_NO(RAD_E_INVAL);
    if (t->rank >= 3 && t->shape[t->rank - 1] != width) return CDNA_NO(RAD_E_SHAPE);
    if (!cdna_head_rows(t, width, nt, nh, ld)) return CDNA_NO(RAD_E_STRIDE);
    if (*nt <= 0 || *nh <= 0) return CDNA_NO(RAD_E_SHAPE);
    return RAD_OK;
}

/* A [tokens, H] f32 gate or beta: token pitch. */
static int gdn_gate(const RadTensor* t, long long H, long long T, long long* ld)
{
    if (!t) return CDNA_NO(RAD_E_INVAL);
    if (t->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);
    long long rows = 0;
    *ld = cdna_rows_pitch(t, H, &rows);
    if (*ld < 0) return CDNA_NO(RAD_E_STRIDE);
    if (rows < T) return CDNA_NO(RAD_E_SHAPE);
    return RAD_OK;
}

static int gdn_chunk_param(const RadArgs* a)
{
    const long long c = cdna_geti_or(a, "chunk", kGdnC);
    return c == kGdnC ? RAD_OK : CDNA_NO(RAD_E_SHAPE);
}

}  /* namespace */

/* ================================================================ entry points */

enum { KS_K = 0, KS_BETA, KS_G, KS_CU, KS_A };

extern "C" int cdna_rad_gdn_kkt_solve(const RadArgs* a, RadStream stream)
{
    const RadTensor* k  = cdna_opt(a, KS_K);
    const RadTensor* bt = cdna_opt(a, KS_BETA);
    const RadTensor* g  = cdna_opt(a, KS_G);
    const RadTensor* cu = cdna_opt(a, KS_CU);
    const RadTensor* A  = cdna_opt(a, KS_A);
    if (!k || !bt || !g || !cu || !A) return CDNA_NO(RAD_E_INVAL);
    if (cdna_geti_or(a, "head_k", kGdnK) != kGdnK) return CDNA_NO(RAD_E_SHAPE);
    if (gdn_chunk_param(a) != RAD_OK) return CDNA_NO(RAD_E_SHAPE);
    if (k->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (A->dtype != RAD_BF16 && A->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);

    int N = 0;
    int rc = gdn_seqs(cu, &N);
    if (rc != RAD_OK) return rc;
    long long T = 0, Hg = 0, k_ld = 0, Ta = 0, H = 0, a_ld = 0;
    if ((rc = gdn_heads(k, kGdnK, &T, &Hg, &k_ld)) != RAD_OK) return rc;
    if ((rc = gdn_heads(A, kGdnC, &Ta, &H, &a_ld)) != RAD_OK) return rc;
    if (Ta < T || H % Hg) return CDNA_NO(RAD_E_SHAPE);
    long long b_ld = 0, g_ld = 0;
    if ((rc = gdn_gate(bt, H, T, &b_ld)) != RAD_OK) return rc;
    if ((rc = gdn_gate(g, H, T, &g_ld)) != RAD_OK) return rc;
    if (!cdna_aligned(k->data, 16) || (k_ld % 8) ||
        !cdna_aligned(A->data, A->dtype == RAD_F32 ? 16 : 8) || (a_ld % 4))
        return CDNA_NO(RAD_E_STRIDE);
    if (T > 0x7fffffffLL / 2) return CDNA_NO(RAD_E_SHAPE);

    const int grp = (int)(H / Hg);
    const long long nchunk_ub = (T + kGdnC - 1) / kGdnC + N;
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)nchunk_ub, (unsigned)Hg), block(kGdnThr);
#define KKT_LAUNCH(ADTV)                                                                      \
    CDNA_KLAUNCH(CDNA_KNAME(gdn_kkt_kernel<ADTV>), grid, block, s,                             \
                 (const uint16_t*)k->data, (long)k_ld, (const float*)bt->data, (long)b_ld,     \
                 (const float*)g->data, (long)g_ld, A->data, (long)a_ld,                       \
                 (const int*)cu->data, N, grp)
    if (A->dtype == RAD_F32) KKT_LAUNCH(1); else KKT_LAUNCH(0);
#undef KKT_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}

enum { CS_Q = 0, CS_K, CS_V, CS_A, CS_G, CS_BETA, CS_H0, CS_CU, CS_O, CS_HT, CS_SIDX };

extern "C" int cdna_rad_gdn_chunk_scan(const RadArgs* a, RadStream stream)
{
    const RadTensor* q  = cdna_opt(a, CS_Q);
    const RadTensor* k  = cdna_opt(a, CS_K);
    const RadTensor* v  = cdna_opt(a, CS_V);
    const RadTensor* A  = cdna_opt(a, CS_A);
    const RadTensor* g  = cdna_opt(a, CS_G);
    const RadTensor* bt = cdna_opt(a, CS_BETA);
    const RadTensor* h0 = cdna_opt(a, CS_H0);
    const RadTensor* cu = cdna_opt(a, CS_CU);
    const RadTensor* o  = cdna_opt(a, CS_O);
    const RadTensor* ht = cdna_opt(a, CS_HT);
    const RadTensor* sidx = cdna_opt(a, CS_SIDX);
    if (!q || !k || !v || !A || !g || !bt || !cu || !o) return CDNA_NO(RAD_E_INVAL);
    if (cdna_geti_or(a, "head_k", kGdnK) != kGdnK) return CDNA_NO(RAD_E_SHAPE);
    if (cdna_geti_or(a, "head_v", kGdnV) != kGdnV) return CDNA_NO(RAD_E_SHAPE);
    if (gdn_chunk_param(a) != RAD_OK) return CDNA_NO(RAD_E_SHAPE);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
        o->dtype != RAD_BF16) return CDNA_NO(RAD_E_DTYPE);
    if (A->dtype != RAD_BF16 && A->dtype != RAD_F32) return CDNA_NO(RAD_E_DTYPE);

    int N = 0;
    int rc = gdn_seqs(cu, &N);
    if (rc != RAD_OK) return rc;
    long long T = 0, Hg = 0, q_ld = 0, Tk = 0, Hgk = 0, k_ld = 0, Tv = 0, H = 0, v_ld = 0;
    long long To = 0, Ho = 0, o_ld = 0, Ta = 0, Ha = 0, a_ld = 0;
    if ((rc = gdn_heads(q, kGdnK, &T, &Hg, &q_ld)) != RAD_OK) return rc;
    if ((rc = gdn_heads(k, kGdnK, &Tk, &Hgk, &k_ld)) != RAD_OK) return rc;
    if ((rc = gdn_heads(v, kGdnV, &Tv, &H, &v_ld)) != RAD_OK) return rc;
    if ((rc = gdn_heads(o, kGdnV, &To, &Ho, &o_ld)) != RAD_OK) return rc;
    if ((rc = gdn_heads(A, kGdnC, &Ta, &Ha, &a_ld)) != RAD_OK) return rc;
    if (Tk != T || Tv != T || To < T || Ta < T) return CDNA_NO(RAD_E_SHAPE);
    if (Hgk != Hg || Ho != H || Ha != H || H % Hg) return CDNA_NO(RAD_E_SHAPE);
    long long b_ld = 0, g_ld = 0;
    if ((rc = gdn_gate(bt, H, T, &b_ld)) != RAD_OK) return rc;
    if ((rc = gdn_gate(g, H, T, &g_ld)) != RAD_OK) return rc;
    /* 16-byte staging loads of k and v, 8-byte loads of q, A and the o store */
    if (!cdna_aligned(k->data, 16) || (k_ld % 8) || !cdna_aligned(v->data, 16) || (v_ld % 8) ||
        !cdna_aligned(q->data, 8) || (q_ld % 4) || !cdna_aligned(o->data, 8) || (o_ld % 4) ||
        !cdna_aligned(A->data, A->dtype == RAD_F32 ? 16 : 8) || (a_ld % 4))
        return CDNA_NO(RAD_E_STRIDE);

    /* The state cache: f32 or f16 by the operand's dtype ([slots, H, V, K], each head's [V][K]
     * dense); `state_fp16`, when stated, must agree with it. */
    const uint32_t st_dt = h0 ? h0->dtype : (ht ? ht->dtype : (uint32_t)RAD_F32);
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return CDNA_NO(RAD_E_DTYPE);
    if ((h0 && h0->dtype != st_dt) || (ht && ht->dtype != st_dt)) return CDNA_NO(RAD_E_DTYPE);
    const long long sfp16 = cdna_geti_or(a, "state_fp16", -1);
    if (sfp16 >= 0 && (h0 || ht) && (sfp16 != 0) != (st_dt == RAD_F16))
        return CDNA_NO(RAD_E_DTYPE);
    long long h0_slot = 0, h0_head = 0, ht_slot = 0, ht_head = 0;
    const RadTensor* sts[2] = { h0, ht };
    long long* slots[2] = { &h0_slot, &ht_slot };
    long long* heads[2] = { &h0_head, &ht_head };
    for (int i = 0; i < 2; ++i) {
        const RadTensor* t = sts[i];
        if (!t) continue;
        if (t->rank != 4 || t->shape[1] != H || t->shape[2] != kGdnV || t->shape[3] != kGdnK)
            return CDNA_NO(RAD_E_SHAPE);
        if (t->stride[3] != 1 || t->stride[2] != kGdnK || (t->stride[1] % 4) || (t->stride[0] % 4))
            return CDNA_NO(RAD_E_STRIDE);
        if (!cdna_aligned(t->data, st_dt == RAD_F32 ? 16 : 8)) return CDNA_NO(RAD_E_STRIDE);
        if (!sidx && t->shape[0] < N) return CDNA_NO(RAD_E_SHAPE);
        *slots[i] = t->stride[0];
        *heads[i] = t->stride[1];
    }
    long long sidx_ld = 1;
    if (sidx) {
        if (sidx->dtype != RAD_I32) return CDNA_NO(RAD_E_DTYPE);
        if (sidx->rank < 1 || sidx->rank > 2 || sidx->shape[0] < N) return CDNA_NO(RAD_E_SHAPE);
        sidx_ld = sidx->stride[0];         /* [N] or [N, W]: column 0 of row n */
    }

    const float scale = (float)cdna_getf_or(a, "scale", 1.0);
    const int grp = (int)(H / Hg);
    hipStream_t s = (hipStream_t)(uintptr_t)stream;
    const dim3 grid((unsigned)(kGdnV / kGdnBV), (unsigned)H, (unsigned)N), block(kCsThr);
#define CS_LAUNCH(ADTV, SDTV, H0V, HTV)                                                       \
    CDNA_KLAUNCH(CDNA_KNAME(gdn_chunk_scan_kernel<ADTV, SDTV, H0V, HTV>), grid, block, s,      \
                 (const uint16_t*)q->data, (long)q_ld, (const uint16_t*)k->data, (long)k_ld,   \
                 (const uint16_t*)v->data, (long)v_ld, A->data, (long)a_ld,                    \
                 (const float*)g->data, (long)g_ld, (const float*)bt->data, (long)b_ld,        \
                 h0 ? h0->data : nullptr, (long)h0_slot, (long)h0_head,                        \
                 ht ? ht->data : nullptr, (long)ht_slot, (long)ht_head,                        \
                 (uint16_t*)o->data, (long)o_ld, (const int*)cu->data,                         \
                 sidx ? (const int*)sidx->data : nullptr, (long)sidx_ld, grp, scale)
#define CS_PICK_H(ADTV, SDTV)                                                                 \
    do { if (h0 && ht) CS_LAUNCH(ADTV, SDTV, true, true);                                      \
         else if (h0)  CS_LAUNCH(ADTV, SDTV, true, false);                                     \
         else if (ht)  CS_LAUNCH(ADTV, SDTV, false, true);                                     \
         else          CS_LAUNCH(ADTV, SDTV, false, false); } while (0)
    const int sdt = st_dt == RAD_F16;
    if (A->dtype == RAD_F32) { if (sdt) CS_PICK_H(1, 1); else CS_PICK_H(1, 0); }
    else                     { if (sdt) CS_PICK_H(0, 1); else CS_PICK_H(0, 0); }
#undef CS_PICK_H
#undef CS_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : CDNA_NO(RAD_E_DEVICE);
}
