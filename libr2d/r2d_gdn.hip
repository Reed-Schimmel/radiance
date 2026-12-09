/* r2d_gdn.hip -- gated delta net chunked prefill on RDNA2: gdn_kkt_solve and gdn_chunk_scan.
 *
 * Three of Qwen3.5's four layers are linear attention, and a prefill chunk runs them through these
 * two ops (decode uses gdn_recurrent_update, which libgeneric serves, so a row here and there is
 * the whole difference between the model running and not). The geometry is what the model
 * declares and what both kernels are instantiated for: head_k 128, head_v 128, chunk 64.
 *
 *   gdn_kkt_solve   A = (I + strict_lower(diag(beta) K K^T e^{g_i - g_j}))^{-1}, per 64-row chunk
 *                   and per value head, by a blocked forward substitution 16 -> 32 -> 64.
 *   gdn_chunk_scan  W = beta (V - e^g K S^T), V' = A W, O = scale e^g (Q S^T) + sA V',
 *                   sA = scale e^{g_i - g_j} tril(Q K^T), S = e^{g_last} S + V'^T (e^{g_last - g} K),
 *                   one chunk at a time from an f32 state held in registers.
 *
 * Ported from libv20/v20_gdn_prefill.hip (gfx906, strictly wave64). Nothing in either algorithm
 * changed: every work split in it was already a `tid` or a `lane` split, and the one place that
 * named a wave count -- the four 16x16 diagonal blocks of the solve -- now spreads two waves per
 * block (eight lanes a wave) instead of one, so a 256-thread block keeps all eight waves busy.
 *
 * Numerics: f32 throughout with MACs in ascending order and -ffp-contract=off, which is what libref
 * does (a forward substitution, not a merge of matrix products); the decays are expf, and only the
 * bf16 operands and the bf16 A / o are rounded. A chunk that starts mid-sequence is handled by the
 * same `cu` scan both kernels do, and cu[0] > 0 is ordinary here -- a step that mixes a prefill
 * chunk with decode rows looks exactly like that.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_plugin.h"

namespace {

constexpr int kGdnK     = 128;
constexpr int kGdnV     = 128;
constexpr int kGdnChunk = 64;

/* Both kernels: 256 threads, eight waves. */
constexpr int kGdnThr = 256;

static inline int gdn_seqs_of(const RadTensor* cu, int* out) {
    if (!cu || cu->rank < 1 || cu->shape[cu->rank - 1] < 2) return RAD_E_SHAPE;
    if (cu->dtype != RAD_I32 && cu->dtype != RAD_U32) return RAD_E_DTYPE;
    if (cu->stride[cu->rank - 1] != 1) return RAD_E_STRIDE;
    *out = (int)(cu->shape[cu->rank - 1] - 1);
    return RAD_OK;
}

/* ================================================================== 1. gdn_kkt_solve
 *
 * One block per (chunk, key head).
 *   1. The strictly lower triangle of P = K K^T, computed once into 8,064 B of LDS (2016 floats).
 *   2. Then per value head of this key head:
 *      - the strictly lower M = beta_i e^{g_i - g_j} P_ij into A[64][65] f32 (16,640 B, sharing a
 *        union with the K tile it replaces);
 *      - step 1: the four diagonal 16x16 inverses, two waves each, one lane a column;
 *      - step 2: two 32-merges M10 = -D1 (A10 D0), 128 threads each;
 *      - step 3: the 64-merge M[32:, :32] = -Q^-1 (R P^-1), 256 threads;
 *      - step 4: the live rows of A stored as bf16.
 *
 * LDS: 8,064 + 16,896 + 4,224 + 512 = 29,696 B, so two blocks a CU.
 */
struct KktSmem {
    float P_tri[kGdnChunk * (kGdnChunk - 1) / 2];  /* 2016 floats = 8,064 B */
    union {
        uint16_t K[kGdnChunk][kGdnK + 4];          /* 64 * 132 * 2 = 16,896 B */
        float    A[kGdnChunk][kGdnChunk + 1];      /* 64 * 65 * 4  = 16,640 B */
    } u;
    float TMP[32][33];                             /* 4,224 B */
    float g[kGdnChunk];                            /* 256 B */
    float bt[kGdnChunk];                           /* 256 B */
};

__device__ __forceinline__ int kkt_tri_idx(int i, int j) { return (i * (i - 1)) / 2 + j; }

__global__ __launch_bounds__(kGdnThr) void gdn_kkt_solve_kernel(
    const uint16_t* __restrict__ k, const float* __restrict__ beta, const float* __restrict__ g,
    uint16_t* __restrict__ Ao, const int32_t* __restrict__ cu, int N, int H, int Hg) {
    __shared__ KktSmem s;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int hg   = (int)blockIdx.y;
    const int G    = H / Hg;

    int bos = 0, t0 = 0, rows = 0;
    {
        int acc = 0;
        const int want = (int)blockIdx.x;
        for (int i = 0; i < N; ++i) {
            const int b = *(const int32_t*)(cu + i);
            const int e = *(const int32_t*)(cu + i + 1);
            const int sl = e - b;
            const int nc = (sl > 0) ? ((sl + kGdnChunk - 1) / kGdnChunk) : 0;
            if (want < acc + nc) {
                bos  = b;
                t0   = (want - acc) * kGdnChunk;
                rows = (kGdnChunk < sl - t0) ? kGdnChunk : (sl - t0);
                break;
            }
            acc += nc;
        }
        if (rows <= 0) return;
    }

    /* ---- the chunk's K tile, 32 bf16 a thread, zero past the live rows ---- */
    {
        const uint16_t* kp = k + ((size_t)(bos + t0) * (size_t)Hg + (size_t)hg) * (size_t)kGdnK;
        const size_t krow  = (size_t)Hg * (size_t)kGdnK;
        const int r  = tid >> 2;          /* 0..63 */
        const int c0 = (tid & 3) * 32;    /* 0, 32, 64, 96 */
        if (r < rows) {
            const uint16_t* src = kp + (size_t)r * krow + (size_t)c0;
#pragma unroll
            for (int e = 0; e < 32; ++e) s.u.K[r][c0 + e] = (uint16_t)ldg_u16(src + e);
        } else {
#pragma unroll
            for (int e = 0; e < 32; ++e) s.u.K[r][c0 + e] = 0u;
        }
    }
    __syncthreads();

    /* ---- the strictly lower triangle of P = K K^T in 2x4 tiles (272 of them) ---- */
    for (int idx = tid; idx < 272; idx += kGdnThr) {
        const int u   = idx >> 1;
        const int sub = idx & 1;
        int r4 = (int)((sqrtf(8.0f * (float)u + 1.0f) - 1.0f) * 0.5f);
        while ((r4 + 1) * (r4 + 2) / 2 <= u) ++r4;
        while (r4 * (r4 + 1) / 2 > u) --r4;
        const int c4 = u - r4 * (r4 + 1) / 2;

        const int i0 = r4 * 4 + sub * 2;
        const int j0 = c4 * 4;

        float acc00 = 0.0f, acc01 = 0.0f, acc02 = 0.0f, acc03 = 0.0f;
        float acc10 = 0.0f, acc11 = 0.0f, acc12 = 0.0f, acc13 = 0.0f;

        if (i0 + 1 < rows && j0 < rows) {
            for (int d = 0; d < kGdnK; ++d) {
                const float a0 = bf16_to_f32(s.u.K[i0 + 0][d]);
                const float a1 = bf16_to_f32(s.u.K[i0 + 1][d]);
                const float b0 = bf16_to_f32(s.u.K[j0 + 0][d]);
                const float b1 = bf16_to_f32(s.u.K[j0 + 1][d]);
                const float b2 = bf16_to_f32(s.u.K[j0 + 2][d]);
                const float b3 = bf16_to_f32(s.u.K[j0 + 3][d]);
                acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;
                acc10 += a1 * b0; acc11 += a1 * b1; acc12 += a1 * b2; acc13 += a1 * b3;
            }
        } else if (i0 < rows && j0 < rows) {
            for (int d = 0; d < kGdnK; ++d) {
                const float a0 = bf16_to_f32(s.u.K[i0 + 0][d]);
                const float b0 = bf16_to_f32(s.u.K[j0 + 0][d]);
                const float b1 = bf16_to_f32(s.u.K[j0 + 1][d]);
                const float b2 = bf16_to_f32(s.u.K[j0 + 2][d]);
                const float b3 = bf16_to_f32(s.u.K[j0 + 3][d]);
                acc00 += a0 * b0; acc01 += a0 * b1; acc02 += a0 * b2; acc03 += a0 * b3;
            }
        }

        const float rv[2][4] = {
            { acc00, acc01, acc02, acc03 },
            { acc10, acc11, acc12, acc13 }
        };
#pragma unroll
        for (int dr = 0; dr < 2; ++dr) {
            const int ii = i0 + dr;
#pragma unroll
            for (int dc = 0; dc < 4; ++dc) {
                const int jj = j0 + dc;
                if (ii > jj) s.P_tri[kkt_tri_idx(ii, jj)] = rv[dr][dc];
            }
        }
    }
    __syncthreads();  /* the K tile is dead; A takes over the union */

    for (int hh = 0; hh < G; ++hh) {
        const int hv = hg * G + hh;

        if (tid < kGdnChunk) {
            const bool live = (tid < rows);
            const size_t off = (size_t)(bos + t0 + (live ? tid : (rows - 1))) * (size_t)H +
                               (size_t)hv;
            s.g[tid]  = live ? *(const float*)(g + off)    : 0.0f;
            s.bt[tid] = live ? *(const float*)(beta + off) : 0.0f;
        }
        __syncthreads();

        /* M's strictly lower block: beta_i e^{g_i - g_j} P_ij, per element in f32. */
        for (int idx = tid; idx < kGdnChunk * kGdnChunk; idx += kGdnThr) {
            const int i = idx >> 6;
            const int j = idx & 63;
            float val = 0.0f;
            if (i < rows && j < i) {
                val = s.bt[i] * expf(s.g[i] - s.g[j]) * s.P_tri[kkt_tri_idx(i, j)];
            }
            s.u.A[i][j] = val;
        }
        __syncthreads();

        /* Step 1: the four diagonal 16x16 inverses, two waves a block, one lane a column.
         * Columns 0..7 and 8..15 live in separate wave32s, so every wave must finish reading the
         * strictly-lower block M from s.u.A before either wave overwrites s.u.A with D. */
        {
            const int b0 = (wave >> 1) * 16;    /* the block */
            const int c  = (wave & 1) * 8 + lane;  /* the column inside it, 0..15 */
            float d[16];
            if (lane < 8) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        if (j < i) acc += s.u.A[b0 + i][b0 + j] * d[j];
                    }
                    d[i] = ((c == i) ? 1.0f : 0.0f) - acc;
                }
            }
            __syncthreads();
            if (lane < 8) {
#pragma unroll
                for (int i = 0; i < 16; ++i) s.u.A[b0 + i][b0 + c] = d[i];
            }
        }
        __syncthreads();

        /* Step 2: two 32-merges, M10 = -D1 (A10 D0), 128 threads a 16x16 block, 2 elements each. */
        {
            const int blk   = tid >> 7;
            const int local = tid & 127;
            const int r0    = blk * 32;
            const int r     = local >> 3;
            const int cbase = (local & 7) * 2;

            float x0 = 0.0f, x1 = 0.0f;
            for (int k_ = cbase; k_ < 16; ++k_) {
                const float aik = s.u.A[r0 + 16 + r][r0 + k_];
                x0 += aik * s.u.A[r0 + k_][r0 + cbase];
                if (k_ >= cbase + 1) x1 += aik * s.u.A[r0 + k_][r0 + cbase + 1];
            }
            s.TMP[blk * 16 + r][cbase]     = x0;
            s.TMP[blk * 16 + r][cbase + 1] = x1;
        }
        __syncthreads();
        {
            const int blk   = tid >> 7;
            const int local = tid & 127;
            const int r0    = blk * 32;
            const int r     = local >> 3;
            const int cbase = (local & 7) * 2;

            float y0 = 0.0f, y1 = 0.0f;
            for (int k_ = 0; k_ <= r; ++k_) {
                const float d1 = s.u.A[r0 + 16 + r][r0 + 16 + k_];
                y0 += d1 * s.TMP[blk * 16 + k_][cbase];
                y1 += d1 * s.TMP[blk * 16 + k_][cbase + 1];
            }
            s.u.A[r0 + 16 + r][r0 + cbase]     = -y0;
            s.u.A[r0 + 16 + r][r0 + cbase + 1] = -y1;
        }
        __syncthreads();

        /* Step 3: the 64-merge, M[32:, :32] = -Q^-1 (R P^-1), 32x32 over 256 threads. */
        {
            const int r     = tid >> 3;
            const int cbase = (tid & 7) * 4;

            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
            for (int k_ = cbase; k_ < 32; ++k_) {
                const float rk = s.u.A[32 + r][k_];
                y0 += rk * s.u.A[k_][cbase + 0];
                if (k_ >= cbase + 1) y1 += rk * s.u.A[k_][cbase + 1];
                if (k_ >= cbase + 2) y2 += rk * s.u.A[k_][cbase + 2];
                if (k_ >= cbase + 3) y3 += rk * s.u.A[k_][cbase + 3];
            }
            s.TMP[r][cbase + 0] = y0;
            s.TMP[r][cbase + 1] = y1;
            s.TMP[r][cbase + 2] = y2;
            s.TMP[r][cbase + 3] = y3;
        }
        __syncthreads();
        {
            const int r     = tid >> 3;
            const int cbase = (tid & 7) * 4;

            float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
            for (int k_ = 0; k_ <= r; ++k_) {
                const float qk = s.u.A[32 + r][32 + k_];
                z0 += qk * s.TMP[k_][cbase + 0];
                z1 += qk * s.TMP[k_][cbase + 1];
                z2 += qk * s.TMP[k_][cbase + 2];
                z3 += qk * s.TMP[k_][cbase + 3];
            }
            s.u.A[32 + r][cbase + 0] = -z0;
            s.u.A[32 + r][cbase + 1] = -z1;
            s.u.A[32 + r][cbase + 2] = -z2;
            s.u.A[32 + r][cbase + 3] = -z3;
        }
        __syncthreads();

        /* The live rows of A as bf16. */
        {
            uint16_t* op = Ao + ((size_t)(bos + t0) * (size_t)H + (size_t)hv) * (size_t)kGdnChunk;
            const size_t orow = (size_t)H * (size_t)kGdnChunk;
            const int r  = tid >> 2;
            const int c0 = (tid & 3) * 16;
            if (r < rows) {
                uint16_t* dst = op + (size_t)r * orow + (size_t)c0;
#pragma unroll
                for (int e = 0; e < 16; ++e) dst[e] = f32_to_bf16(s.u.A[r][c0 + e]);
            }
        }
        if (hh + 1 < G) __syncthreads();
    }
}

/* ================================================================== 2. gdn_chunk_scan
 *
 * Grid (V / BV = 4, heads, sequences), 256 threads, BV = 32 V rows a workgroup. The state is
 * S[32][128] in registers, 16 floats a thread (vr = tid >> 3 in 0..31 owns a V row, kc = tid & 7
 * owns 16 contiguous K elements), and every intermediate matrix stays f32 in 26 KiB of LDS.
 *
 * h0 / ht are the [N, heads, head_v, head_k] state cache, f32 or f16, at their own slot and head
 * strides; state_idx remaps a sequence to its slot, and both are optional (a null h0 is a zero
 * state, a null ht is not written).
 */
constexpr int kCsBV = 32;

template <int SDT> struct CsStateType { using T = float; };
template <>        struct CsStateType<1> { using T = _Float16; };

struct CsSmem {
    float ge[kGdnChunk];
    float gg[kGdnChunk];
    float gs[kGdnChunk];
    float bt[kGdnChunk];
    union {
        struct {
            float S[kCsBV][33];          /* 4,224 B */
            float K[kGdnChunk][33];      /* 8,448 B */
            float Q[kGdnChunk][33];      /* 8,448 B */
        } p1;                            /* 21,120 B */
        struct {
            float W[kGdnChunk][kCsBV + 1];           /* 8,448 B: W, then V' */
            union {
                float    sA[kGdnChunk][kGdnChunk + 1];  /* 16,640 B */
                uint16_t Kraw[kGdnChunk][kGdnK];        /* 16,384 B */
            };
        } p2;                            /* 25,088 B */
    };
};

template <int SDT, bool H0, bool HT>
__global__ __launch_bounds__(kGdnThr) void gdn_chunk_scan_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v, const uint16_t* __restrict__ Amat,
    const float* __restrict__ gcs, const float* __restrict__ beta,
    const typename CsStateType<SDT>::T* __restrict__ h0, uint16_t* __restrict__ o,
    typename CsStateType<SDT>::T* __restrict__ ht, const int32_t* __restrict__ cu,
    const int32_t* __restrict__ sidx, long long sidx_stride,
    long long st_slot, long long st_head, int H, int Hg, float scale) {
    using ST = typename CsStateType<SDT>::T;
    __shared__ CsSmem s;

    const int bv  = (int)blockIdx.x;
    const int hv  = (int)blockIdx.y;
    const int nq  = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;

    const int hq  = hv / (H / Hg);
    const int v0  = bv * kCsBV;
    const int tb  = *(const int32_t*)(cu + nq);
    const int te  = *(const int32_t*)(cu + nq + 1);
    const int slen = te - tb;
    if (slen <= 0 && !HT) return;

    const long long si = sidx ? (long long)*(const int32_t*)(sidx + (size_t)nq *
                                                             (size_t)sidx_stride)
                              : (long long)nq;
    if (si < 0) return;

    const size_t st_base = (size_t)si * (size_t)st_slot + (size_t)hv * (size_t)st_head;

    /* The state this thread owns: V row vr, K elements k0..k0+15. */
    const int vr = tid >> 3;
    const int kc = tid & 7;
    const int k0 = kc * 16;

    /* The tiles: 64x32 for U/W/V'/O (m0 = 4 rows, n0 = 2 V columns) and 64x64 for P/sA. */
    const int m0  = (tid >> 4) * 4;
    const int n0  = (tid & 15) * 2;
    const int pc0 = (tid & 15) * 4;

    float st[16];
    if constexpr (!H0) {
#pragma unroll
        for (int e = 0; e < 16; ++e) st[e] = 0.0f;
    } else {
        const ST* hp = h0 + st_base + (size_t)(v0 + vr) * (size_t)kGdnK + (size_t)k0;
        if constexpr (SDT) {
#pragma unroll
            for (int e = 0; e < 16; ++e) st[e] = (float)hp[e];
        } else {
#pragma unroll
            for (int e = 0; e < 16; ++e) st[e] = *(const float*)(hp + e);
        }
    }

    const int nchunk = slen > 0 ? (slen + kGdnChunk - 1) / kGdnChunk : 0;

    for (int ci = 0; ci < nchunk; ++ci) {
        const int c0 = tb + ci * kGdnChunk;
        const int L  = (kGdnChunk < (te - c0)) ? kGdnChunk : (te - c0);
        const float gl = *(const float*)(gcs + (size_t)(c0 + L - 1) * (size_t)H + (size_t)hv);

        if (tid < kGdnChunk) {
            const bool live = (tid < L);
            const size_t off = (size_t)(c0 + (live ? tid : (L - 1))) * (size_t)H + (size_t)hv;
            const float gv = live ? *(const float*)(gcs + off)   : 0.0f;
            const float bv_ = live ? *(const float*)(beta + off) : 0.0f;
            s.gg[tid] = live ? gv : gl;
            s.ge[tid] = live ? expf(gv) : 0.0f;
            s.gs[tid] = live ? expf(gl - gv) : 0.0f;
            s.bt[tid] = bv_;
        }

        /* ---- phase 1: U = K S^T, QS = Q S^T, P = Q K^T, over four 32-wide K slabs ---- */
        float u_acc[4][2] = {};
        float o_acc[4][2] = {};
        float p_acc[4][4] = {};

        const uint16_t* qg = q + ((size_t)c0 * (size_t)Hg + (size_t)hq) * (size_t)kGdnK;
        const uint16_t* kg = k + ((size_t)c0 * (size_t)Hg + (size_t)hq) * (size_t)kGdnK;
        const size_t qk_rs = (size_t)Hg * (size_t)kGdnK;
        const int lr  = tid >> 2;         /* 0..63 */
        const int lc0 = (tid & 3) * 8;    /* 0, 8, 16, 24 */

        for (int ks = 0; ks < kGdnK; ks += 32) {
            if (k0 == ks || k0 == ks + 16) {
                const int dbase = k0 - ks;
#pragma unroll
                for (int e = 0; e < 16; ++e) s.p1.S[vr][dbase + e] = st[e];
            }
            if (lr < L) {
                const uint16_t* kr = kg + (size_t)lr * qk_rs + (size_t)(ks + lc0);
                const uint16_t* qr = qg + (size_t)lr * qk_rs + (size_t)(ks + lc0);
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    s.p1.K[lr][lc0 + e] = bf16_to_f32((uint16_t)ldg_u16(kr + e));
                    s.p1.Q[lr][lc0 + e] = bf16_to_f32((uint16_t)ldg_u16(qr + e));
                }
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    s.p1.K[lr][lc0 + e] = 0.0f;
                    s.p1.Q[lr][lc0 + e] = 0.0f;
                }
            }
            __syncthreads();

            const bool do_p = (m0 + 3 >= pc0);
            for (int d = 0; d < 32; ++d) {
                const float q0 = s.p1.Q[m0 + 0][d], q1 = s.p1.Q[m0 + 1][d];
                const float q2 = s.p1.Q[m0 + 2][d], q3 = s.p1.Q[m0 + 3][d];
                const float k0_ = s.p1.K[m0 + 0][d], k1_ = s.p1.K[m0 + 1][d];
                const float k2_ = s.p1.K[m0 + 2][d], k3_ = s.p1.K[m0 + 3][d];
                const float s0 = s.p1.S[n0 + 0][d], s1 = s.p1.S[n0 + 1][d];

                u_acc[0][0] += k0_ * s0; u_acc[0][1] += k0_ * s1;
                u_acc[1][0] += k1_ * s0; u_acc[1][1] += k1_ * s1;
                u_acc[2][0] += k2_ * s0; u_acc[2][1] += k2_ * s1;
                u_acc[3][0] += k3_ * s0; u_acc[3][1] += k3_ * s1;

                o_acc[0][0] += q0 * s0; o_acc[0][1] += q0 * s1;
                o_acc[1][0] += q1 * s0; o_acc[1][1] += q1 * s1;
                o_acc[2][0] += q2 * s0; o_acc[2][1] += q2 * s1;
                o_acc[3][0] += q3 * s0; o_acc[3][1] += q3 * s1;

                if (do_p) {
                    const float p0 = s.p1.K[pc0 + 0][d], p1 = s.p1.K[pc0 + 1][d];
                    const float p2 = s.p1.K[pc0 + 2][d], p3 = s.p1.K[pc0 + 3][d];
                    p_acc[0][0] += q0 * p0; p_acc[0][1] += q0 * p1;
                    p_acc[0][2] += q0 * p2; p_acc[0][3] += q0 * p3;
                    p_acc[1][0] += q1 * p0; p_acc[1][1] += q1 * p1;
                    p_acc[1][2] += q1 * p2; p_acc[1][3] += q1 * p3;
                    p_acc[2][0] += q2 * p0; p_acc[2][1] += q2 * p1;
                    p_acc[2][2] += q2 * p2; p_acc[2][3] += q2 * p3;
                    p_acc[3][0] += q3 * p0; p_acc[3][1] += q3 * p1;
                    p_acc[3][2] += q3 * p2; p_acc[3][3] += q3 * p3;
                }
            }
            __syncthreads();
        }

        /* ---- phase 2: W = beta (V - e^g U), sA = scale e^{g_i - g_j} tril(P), o *= scale e^g */
        {
            const uint16_t* vg = v + ((size_t)c0 * (size_t)H + (size_t)hv) * (size_t)kGdnV +
                                 (size_t)v0;
            const size_t v_rs  = (size_t)H * (size_t)kGdnV;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ii = m0 + r;
                const bool live = (ii < L);
                const float gei = live ? s.ge[ii] : 0.0f;
                const float bti = live ? s.bt[ii] : 0.0f;
                const float sgi = scale * gei;
                o_acc[r][0] *= sgi;
                o_acc[r][1] *= sgi;
                if (live) {
                    const uint16_t* vr_ptr = vg + (size_t)ii * v_rs + (size_t)n0;
                    const float vv0 = bf16_to_f32((uint16_t)ldg_u16(vr_ptr));
                    const float vv1 = bf16_to_f32((uint16_t)ldg_u16(vr_ptr + 1));
                    s.p2.W[ii][n0 + 0] = bti * (vv0 - gei * u_acc[r][0]);
                    s.p2.W[ii][n0 + 1] = bti * (vv1 - gei * u_acc[r][1]);
                } else {
                    s.p2.W[ii][n0 + 0] = 0.0f;
                    s.p2.W[ii][n0 + 1] = 0.0f;
                }

                const float gi = live ? s.gg[ii] : 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int jj = pc0 + c;
                    s.p2.sA[ii][jj] = (live && jj <= ii)
                        ? (scale * expf(gi - s.gg[jj]) * p_acc[r][c])
                        : 0.0f;
                }
            }
        }
        __syncthreads();

        /* ---- phase 3: V' = A W (A is unit lower triangular) ---- */
        {
            const uint16_t* ag = Amat + ((size_t)c0 * (size_t)H + (size_t)hv) * (size_t)kGdnChunk;
            const size_t a_rs  = (size_t)H * (size_t)kGdnChunk;
            float vp_acc[4][2] = {};
            const int jlim = (m0 + 4 < L) ? (m0 + 4) : L;
            for (int j = 0; j < jlim; ++j) {
                const float w0 = s.p2.W[j][n0 + 0];
                const float w1 = s.p2.W[j][n0 + 1];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int ii = m0 + r;
                    if (ii < L && j <= ii) {
                        const float aij =
                            bf16_to_f32((uint16_t)ldg_u16(ag + (size_t)ii * a_rs + (size_t)j));
                        vp_acc[r][0] += aij * w0;
                        vp_acc[r][1] += aij * w1;
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s.p2.W[m0 + r][n0 + 0] = vp_acc[r][0];
                s.p2.W[m0 + r][n0 + 1] = vp_acc[r][1];
            }
        }
        __syncthreads();

        /* ---- phase 4: O += sA V', stored as bf16 ---- */
        {
            const int jlim = (m0 + 4 < L) ? (m0 + 4) : L;
            for (int j = 0; j < jlim; ++j) {
                const float vp0 = s.p2.W[j][n0 + 0];
                const float vp1 = s.p2.W[j][n0 + 1];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float aij = s.p2.sA[m0 + r][j];
                    o_acc[r][0] += aij * vp0;
                    o_acc[r][1] += aij * vp1;
                }
            }
            uint16_t* og = o + ((size_t)c0 * (size_t)H + (size_t)hv) * (size_t)kGdnV + (size_t)v0;
            const size_t o_rs = (size_t)H * (size_t)kGdnV;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int ii = m0 + r;
                if (ii < L) {
                    uint16_t* dst = og + (size_t)ii * o_rs + (size_t)n0;
                    dst[0] = f32_to_bf16(o_acc[r][0]);
                    dst[1] = f32_to_bf16(o_acc[r][1]);
                }
            }
        }
        __syncthreads();  /* sA is dead; Kraw takes the union slot */

        /* ---- phase 5: S = e^{g_last} S + V'^T (e^{g_last - g} K) ---- */
        {
            const int kr_row = tid >> 2;        /* 0..63 */
            const int kc0    = (tid & 3) * 32;  /* 0, 32, 64, 96 */
            if (kr_row < L) {
                const uint16_t* src = kg + (size_t)kr_row * qk_rs + (size_t)kc0;
#pragma unroll
                for (int e = 0; e < 32; ++e) s.p2.Kraw[kr_row][kc0 + e] = (uint16_t)ldg_u16(src + e);
            }
        }
        __syncthreads();
        {
            const float el = expf(gl);
#pragma unroll
            for (int e = 0; e < 16; ++e) st[e] *= el;
            for (int j = 0; j < L; ++j) {
                const float vgs = s.p2.W[j][vr] * s.gs[j];
                const uint16_t* kr = &s.p2.Kraw[j][k0];
#pragma unroll
                for (int e = 0; e < 16; ++e) st[e] += vgs * bf16_to_f32(kr[e]);
            }
        }
        __syncthreads();
    }

    if constexpr (!HT) return;
    ST* dst = ht + st_base + (size_t)(v0 + vr) * (size_t)kGdnK + (size_t)k0;
    if constexpr (SDT) {
#pragma unroll
        for (int e = 0; e < 16; ++e) dst[e] = (ST)st[e];
    } else {
#pragma unroll
        for (int e = 0; e < 16; ++e) dst[e] = st[e];
    }
}

}  /* namespace */

/* ================================================================== entry points */

/* ------------------------------------------------------------------ gdn_kkt_solve
 * [k, beta, g, cu, A]: k [T, Hg, head_k] bf16, beta and g [T, H] f32, A [T, H, chunk] bf16. */
extern "C" int r2d_rad_gdn_kkt_solve(const RadArgs* a, RadStream stream) {
    const RadTensor* k  = r2d_opt(a, 0);
    const RadTensor* bt = r2d_opt(a, 1);
    const RadTensor* g  = r2d_opt(a, 2);
    const RadTensor* cu = r2d_opt(a, 3);
    const RadTensor* A  = r2d_opt(a, 4);
    if (!k || !bt || !g || !cu || !A) return R2D_NO(RAD_E_INVAL);
    if (k->dtype != RAD_BF16 || A->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    if (bt->dtype != RAD_F32 || g->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);

    int N = 0;
    const int rc = gdn_seqs_of(cu, &N);
    if (rc != RAD_OK) return R2D_NO(rc);

    long long T = 0, Hg = 0, Hbt = 0, Hgb = 0, Tbt = 0, Tgb = 0;
    if (!r2d_view3(k, kGdnK, &T, &Hg)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_view2(bt, &Tbt, &Hbt)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_view2(g, &Tgb, &Hgb) || Tbt != T || Tgb != T) return R2D_NO(RAD_E_SHAPE);
    if (Hgb != Hbt) return R2D_NO(RAD_E_SHAPE);
    if (Hbt <= 0 || Hg <= 0 || Hbt % Hg != 0) return R2D_NO(RAD_E_SHAPE);

    long long Ta = 0, Ha = 0;
    if (!r2d_view3(A, kGdnChunk, &Ta, &Ha)) return R2D_NO(RAD_E_SHAPE);
    if (Ta != T || Ha != Hbt) return R2D_NO(RAD_E_SHAPE);
    if (r2d_geti_or(a, "head_k", kGdnK) != kGdnK) return R2D_NO(RAD_E_UNSUPPORTED);

    const int nchunk_ub = (int)((T + kGdnChunk - 1) / kGdnChunk) + N;
    const dim3 grid((unsigned)nchunk_ub, (unsigned)Hg);
    const dim3 blk((unsigned)kGdnThr);
    gdn_kkt_solve_kernel<<<grid, blk, 0, (hipStream_t)stream>>>(
        (const uint16_t*)k->data, (const float*)bt->data, (const float*)g->data,
        (uint16_t*)A->data, (const int32_t*)cu->data, N, (int)Hbt, (int)Hg);
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

/* ------------------------------------------------------------------ gdn_chunk_scan
 * [q, k, v, A, g, beta, h0?, cu, o, ht?, state_idx?] */
extern "C" int r2d_rad_gdn_chunk_scan(const RadArgs* a, RadStream stream) {
    const RadTensor* q    = r2d_opt(a, 0);
    const RadTensor* k    = r2d_opt(a, 1);
    const RadTensor* v    = r2d_opt(a, 2);
    const RadTensor* A    = r2d_opt(a, 3);
    const RadTensor* g    = r2d_opt(a, 4);
    const RadTensor* bt   = r2d_opt(a, 5);
    const RadTensor* h0   = r2d_opt(a, 6);
    const RadTensor* cu   = r2d_opt(a, 7);
    const RadTensor* o    = r2d_opt(a, 8);
    const RadTensor* ht   = r2d_opt(a, 9);
    const RadTensor* sidx = r2d_opt(a, 10);
    if (!q || !k || !v || !A || !g || !bt || !cu || !o) return R2D_NO(RAD_E_INVAL);
    if (q->dtype != RAD_BF16 || k->dtype != RAD_BF16 || v->dtype != RAD_BF16 ||
        A->dtype != RAD_BF16 || o->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    if (g->dtype != RAD_F32 || bt->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);

    int N = 0;
    const int rc = gdn_seqs_of(cu, &N);
    if (rc != RAD_OK) return R2D_NO(rc);

    long long T = 0, Hg = 0, Tk = 0, Hgk = 0, Tv = 0, Hv = 0, To = 0, Ho = 0, Ta = 0, Ha = 0;
    if (!r2d_view3(q, kGdnK, &T, &Hg)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_view3(k, kGdnK, &Tk, &Hgk) || Tk != T || Hgk != Hg) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_view3(v, kGdnV, &Tv, &Hv) || Tv != T) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_view3(o, kGdnV, &To, &Ho) || To != T || Ho != Hv) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_view3(A, kGdnChunk, &Ta, &Ha) || Ta != T || Ha != Hv) return R2D_NO(RAD_E_SHAPE);

    long long Tg = 0, Hg2 = 0, Tb2 = 0, Hb2 = 0;
    if (!r2d_view2(g, &Tg, &Hg2) || Tg != T || Hg2 != Hv) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_view2(bt, &Tb2, &Hb2) || Tb2 != T || Hb2 != Hv) return R2D_NO(RAD_E_SHAPE);
    if (Hg <= 0 || Hv <= 0 || Hv % Hg != 0) return R2D_NO(RAD_E_SHAPE);
    if (r2d_geti_or(a, "head_k", kGdnK) != kGdnK) return R2D_NO(RAD_E_UNSUPPORTED);
    if (r2d_geti_or(a, "head_v", kGdnV) != kGdnV) return R2D_NO(RAD_E_UNSUPPORTED);

    uint32_t st_dt = RAD_F32;
    if (h0) st_dt = h0->dtype;
    else if (ht) st_dt = ht->dtype;
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return R2D_NO(RAD_E_DTYPE);
    if (h0 && h0->dtype != st_dt) return R2D_NO(RAD_E_DTYPE);
    if (ht && ht->dtype != st_dt) return R2D_NO(RAD_E_DTYPE);

    /* The state cache, [N, heads, head_v, head_k] at its own slot and head strides. */
    long long st_slot = Hv * kGdnV * kGdnK, st_head = kGdnV * kGdnK;
    const long long st_n = sidx ? 1 : (long long)N;
    if (h0 && !r2d_state_strides(h0, kGdnK, st_n, Hv, &st_slot, &st_head))
        return R2D_NO(RAD_E_STRIDE);
    if (ht) {
        long long ht_slot = st_slot, ht_head = st_head;
        if (!r2d_state_strides(ht, kGdnK, st_n, Hv, &ht_slot, &ht_head))
            return R2D_NO(RAD_E_STRIDE);
        if (h0 && (ht_slot != st_slot || ht_head != st_head)) return R2D_NO(RAD_E_STRIDE);
        st_slot = ht_slot;
        st_head = ht_head;
    }

    long long sidx_str = 1;
    if (sidx) {
        if (sidx->dtype != RAD_I32 && sidx->dtype != RAD_U32) return R2D_NO(RAD_E_DTYPE);
        if (sidx->rank < 1 || sidx->shape[0] < N) return R2D_NO(RAD_E_SHAPE);
        if (sidx->stride[sidx->rank - 1] != 1) return R2D_NO(RAD_E_STRIDE);
        sidx_str = sidx->stride[0];
    }

    const float scale = (float)rad_args_getf_or(a, "scale", 1.0);
    const int state_fp16 = (st_dt == RAD_F16) ? 1 : 0;

    const dim3 grid((unsigned)(kGdnV / kCsBV), (unsigned)Hv, (unsigned)N);
    const dim3 blk((unsigned)kGdnThr);
    const hipStream_t hs = (hipStream_t)stream;
    const int32_t* sidx_p = sidx ? (const int32_t*)sidx->data : nullptr;

#define R2D_CS_LAUNCH(SDTC, H0C, HTC)                                                             \
    gdn_chunk_scan_kernel<SDTC, H0C, HTC><<<grid, blk, 0, hs>>>(                                  \
        (const uint16_t*)q->data, (const uint16_t*)k->data, (const uint16_t*)v->data,              \
        (const uint16_t*)A->data, (const float*)g->data, (const float*)bt->data,                   \
        h0 ? (const CsStateType<SDTC>::T*)h0->data : nullptr, (uint16_t*)o->data,                  \
        ht ? (CsStateType<SDTC>::T*)ht->data : nullptr, (const int32_t*)cu->data, sidx_p,          \
        sidx_str, st_slot, st_head, (int)Hv, (int)Hg, scale)
#define R2D_CS_PICK(SDTC)                                                                         \
    do {                                                                                          \
        if (h0 && ht)      R2D_CS_LAUNCH(SDTC, true,  true);                                       \
        else if (h0)       R2D_CS_LAUNCH(SDTC, true,  false);                                      \
        else if (ht)       R2D_CS_LAUNCH(SDTC, false, true);                                       \
        else               R2D_CS_LAUNCH(SDTC, false, false);                                      \
    } while (0)

    if (state_fp16) R2D_CS_PICK(1);
    else            R2D_CS_PICK(0);

#undef R2D_CS_PICK
#undef R2D_CS_LAUNCH
    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
