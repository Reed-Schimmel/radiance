/* r2d_gdn_conv_recurrent.hip -- the gated delta net's decode step on RDNA2, fused: the depthwise
 * causal convolution, the rank-1 delta-rule recurrence against the paged state cache, and -- for
 * gdn_conv_recurrent_update_had -- had_quant_act_i8g's rotated int8 codes of the layer's output.
 *
 *   y[t, c] = silu( conv_b[c] + sum_j conv_w[c][j] x[t - 3 + j, c] )      (width 4)
 *   g  = -exp(A_log[h]) softplus(a[t, h] + dt_bias[h])                    beta = sigmoid(b[t, h])
 *   q^ = q[t, hk] * scale / sqrt(q.q + l2_eps)     k^ = k[t, hk] / sqrt(k.k + l2_eps)
 *   S  = e^g S;  u = beta (v[t, h] - S k^);  S += u k^T
 *   o  = rmsnorm(S^T q^) * norm_w * act(z)        (bf16, then its rotated int8 codes)
 *
 * One workgroup owns one (sequence, value head), as in r2d_gdn_recurrent.hip: the 128 x 128 f32
 * state lives in registers, four threads to a V row and 32 of the 128 K columns each, so a token's
 * two passes over it cross only a quad for the d reduction and a wave for the norm. What the
 * fusion adds is the convolution: the workgroup convolves its key head's q and k and its own v
 * head -- 384 channels of `x` -- into LDS, so q, k and v are never written to memory and read
 * back.
 *
 * The staged q and k are bf16 exactly as the unfused pair stores them, and the l2 norm reads that
 * rounded value: a fused kernel that normalised the f32 accumulator would answer a different
 * question from gdn_conv_update followed by gdn_recurrent_update, and the two must agree to the
 * byte because a caller substitutes one for the other.
 *
 * The convolution's rolling window is gdn_conv_update's (docs/OPS.md, `state_form`): a step reads
 * its history at offset num_accepted[s] - 1 and rewrites the buffer shifted down by one, this
 * step's token t landing at slot t + conv_width - 2. Both value heads of a key head convolve that
 * head's q and k channels and would write the same bytes, so only the first of the pair writes
 * them; each value head always writes its own v channels.
 *
 * The rotated int8 epilogue. `group` 128 puts one scale on each (token, value head) row -- one
 * workgroup's own output, so it quantises in place. `group` 256 is IQ8R's: one scale over two
 * value heads, each still rotated on its own 128, and a workgroup cannot see its neighbour's row.
 * The pair therefore arrives at a counter in this library's own zeroed block (keyed by `o`, as
 * libr4d's is), and whichever of the two arrives second -- after a device-wide fence, so both
 * rows are stored -- quantises BOTH heads' rows for every token of the sequence from the stored
 * `o` and resets the counter. No workgroup waits on another, so no launch can deadlock on
 * residency, and the codes are the quantiser's own bytes because the second arrival runs the same
 * routine had_quant_act_i8g does (r2d_q8.h).
 *
 * Numerics: f32 throughout, expf and log1pf as libref evaluates them, MACs in ascending k per lane
 * with the lanes' partials combined by a quad butterfly, one bf16 rounding on `o` and none after.
 *
 * State forms (`state_form`), which say what the state cache MEANS. `per_candidate`, the default:
 * the state is read from state_idx[s, num_accepted - 1] and every candidate token writes a slot of
 * its own, since which candidate survives is unknown until verification. `anchor`: one committed
 * state a sequence, with each step's rank-1 factors recorded beside it and replayed on the next
 * (abi/rad_gdn_anchor.h, docs/OPS.md). state_idx then carries six columns -- three copies of the
 * committed state, then three factor blocks -- a paged window being able to shift by a page a
 * step; the block a sequence replays from is column 4's, whose stamp names the copy the last step
 * published (rounded to 1, 2 or 3 it is column 3 - (stamp - 1), a block no step has written 0 and
 * column 2, where every step publishes). The accepted prefix is replayed out of that block onto
 * the state, the state is published at column 2, all three blocks are stamped 1, 2, 3, and this
 * step's tokens then run as they do above -- except that each writes its own record into all three
 * factor blocks (they are the pages a paged window can shift onto, so whichever the next step's
 * stamp names must hold it) instead of a state slot. A record is the token's normalised k once per
 * 32-row group of head_v, then its raw v, then (decay exponent, beta) a group; every group replays
 * from its own copy, with the token loop's own arithmetic, so a replay is the update the same
 * tokens would have made.
 * Everything but the state is shared with `per_candidate`: the convolution still reads its history
 * at num_accepted - 1 and still shifts it down by one, and `o` is the same number from the same
 * operands, which is what lets a caller substitute one form for the other. A sequence with no rows
 * in the step is left as it is -- no replay, no publication -- as the per_candidate path leaves it,
 * the convolution half having no run to advance; the band gives every sequence a row of its own.
 *
 * Ported from libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip (the same fusion and
 * the same pair protocol), with libref/ref_gdn.cpp's arithmetic as the oracle.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_plugin.h"
#include "r2d_q8.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <vector>

namespace {

constexpr int kCrK     = 128;             /* head_k */
constexpr int kCrV     = 128;             /* head_v */
constexpr int kCrW     = 4;               /* conv_width */
constexpr int kCrThr   = 512;             /* 16 waves: 4 threads a V row, 32 K columns each */
constexpr int kCrNW    = kCrThr / kWave;
constexpr int kCrQ     = kCrK / 4;        /* K elements a thread owns */
constexpr int kCrCV    = 2 * kCrK + kCrV; /* the channels this workgroup convolves: q | k | v */

/* The longest step this row serves, in tokens a sequence: the fold stages the whole window in LDS
 * (sWin) and the whole convolution in LDS (sCV). The arch bands the op at eight (rad_block_gdn_q.h
 * cuts the fold's `q_len` at 8 and keeps the pair above it), so eight is what is compiled for and
 * a wider call is refused at launch rather than launched with a truncated window. */
constexpr int kCrTMax  = 8;

/* The `anchor` form's record block, inside one head's [head_v, head_k] block of a state slot
 * (abi/rad_gdn_anchor.h): the normalised k once per 32-row group of head_v, then the raw v, then
 * (decay exponent, beta) a group, and the shift stamp past the last record. At 128 x 128 a record
 * is 648 elements and the block holds libr4d's sixteen, so the stamp sits at 10368 -- libr4d's
 * layout byte for byte, which is the one a drafter's cache is written in. */
constexpr int kCrAGrp  = kCrV / 32;                             /* 32-row groups of head_v */
constexpr int kCrARec  = 16;                                    /* records before the stamp */
constexpr int kCrFstr  = kCrAGrp * kCrK + kCrV + 2 * kCrAGrp;   /* 648 elements a record */
constexpr int kCrAVb   = kCrAGrp * kCrK;                        /* where its raw v row starts */
constexpr int kCrAGb   = kCrAGrp * kCrK + kCrV;                 /* and its (decay, beta) pairs */
constexpr int kCrAMark = kCrARec * kCrFstr;                     /* the shift stamp */

/* Counters for the `group` 256 pairs (first half) and the shared q/k conv_state arrival barrier
 * when Hv > Hg (second half). Fixed per output buffer so a launch never allocates. */
constexpr int kCrPairCap = 4096;

/* The state cache's element type (0 f32, 1 f16); all arithmetic is f32. */
template <int SDT> struct CrStateType { using T = float; };
template <>        struct CrStateType<1> { using T = _Float16; };

/* One element of the state cache, whichever dtype a slot holds. The anchor form reaches single
 * elements of a slot (a record's v, its decay exponent and beta, the shift stamp), which the
 * whole-row copies the per_candidate path stores do not. */
template <int SDT>
__device__ __forceinline__ float cr_sld(const typename CrStateType<SDT>::T* p) {
    if constexpr (SDT) return (float)*p;
    else               return *(const float*)p;
}
template <int SDT>
__device__ __forceinline__ void cr_sst(typename CrStateType<SDT>::T* p, float v) {
    using ST = typename CrStateType<SDT>::T;
    if constexpr (SDT) *p = (ST)v;
    else               *(float*)p = v;
}

/* An operand that may arrive f32 or bf16: libref's ldt reads either, and a bf16 model mixes bf16
 * columns of a fused projection with f32 per-head scalars. */
__device__ __forceinline__ float cr_ld(const void* p, long long i, int bf16) {
    return bf16 ? bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)p + i))
                : *(const float*)((const float*)p + i);
}

/* softplus as libref computes it (ref_common.h act_softplus), same expf and log1p. */
__device__ __forceinline__ float cr_softplus(float x, float thr) {
    if (x > thr) return x;
    return x > 0.0f ? x + log1pf(expf(-x)) : log1pf(expf(x));
}

/* act_silu / act_sigmoid as libref writes them: sigmoid is a division, and silu multiplies by it.
 * x / (1 + e^-x) would differ in the last bit on some rows. */
__device__ __forceinline__ float cr_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float cr_silu(float x) { return x * cr_sigmoid(x); }

/* The fused row's channel c of `x`, in the workgroup's q | k | v staging order: the head's key_k
 * channels, then its key_k again as k, then its value head's head_v. */
__device__ __forceinline__ int cr_col(int c, int hk, int h, int Hg, int K, int V) {
    if (c < K) return hk * K + c;
    if (c < 2 * K) return Hg * K + hk * K + (c - K);
    return 2 * Hg * K + h * V + (c - 2 * K);
}

template <int SDT>
__global__ __launch_bounds__(kCrThr) void gdn_conv_recurrent_kernel(
    const uint16_t* __restrict__ x, long long x_pitch,
    const void* __restrict__ cw, long long cw_pitch, int cw_f32,
    const void* __restrict__ cb, int cb_f32,
    uint16_t* __restrict__ cs, long long cs_slot, long long cs_dim, long long cs_tok,
    const int32_t* __restrict__ cidx,
    const void* __restrict__ av, long long a_p,
    const void* __restrict__ bv, long long b_p,
    const void* __restrict__ a_log, long long al_s,
    const void* __restrict__ dt_bias, long long dt_s, int dt_flags,
    typename CrStateType<SDT>::T* __restrict__ state, long long st_slot, long long st_head,
    const int32_t* __restrict__ sidx, int sw, long long sidx_p, int anchor,
    const int32_t* __restrict__ nacc, const int32_t* __restrict__ cu,
    const void* __restrict__ z, long long z_hs, long long z_ts,
    const void* __restrict__ nw, long long nw_s,
    uint16_t* __restrict__ o, long long o_hs, long long o_ts,
    int8_t* __restrict__ oq, long long oq_pitch,
    float* __restrict__ os, long long os_pitch,
    unsigned int* __restrict__ pair_ctr,
    unsigned int* __restrict__ conv_ctr,
    int had, int Hg, int Hv, float scale, float l2eps, float eps, float spthr, int act) {
    using ST = typename CrStateType<SDT>::T;
    /* sWin holds the (tokens + conv_width - 1) rows of `x` the sequence's convolution reads, sCV
     * the convolution's own output for every token, both as the bf16 the unfused pair stores. */
    __shared__ uint16_t sWin[(kCrTMax + kCrW - 1) * kCrCV];
    __shared__ uint16_t sCV[kCrTMax * kCrCV];
    __shared__ float sQf[kCrK];
    __shared__ float sKf[kCrK];
    __shared__ float sWave[kCrNW];
    __shared__ float sGT[kCrTMax], sBT[kCrTMax];
    __shared__ float sQS, sKS, sNorm;
    __shared__ float sSh[2];
    __shared__ unsigned int sArrive;   /* the pair protocol's arrival count */

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int vr   = tid >> 2;            /* the V row this thread owns */
    const int qk   = tid & 3;             /* and its quarter of K */
    const int d0   = qk * kCrQ;

    const int h   = (int)blockIdx.x;
    const int n   = (int)blockIdx.y;
    const int grp = Hv / Hg;
    const int hk  = h / grp;

    const int bos  = *(const int32_t*)(cu + n);
    const int qlen = *(const int32_t*)(cu + n + 1) - bos;
    if (qlen <= 0 && !anchor) return;
    /* The launcher bounds every run by the band's ceiling, which is what sWin and sCV are staged
     * for; a `cu` that says otherwise is a caller past it, and staging that run would walk out of
     * LDS. Nothing is written for the sequence rather than corrupting a neighbour's window. */
    if (qlen > kCrTMax) return;

    /* The convolution's window: num_accepted - 1 is the token the last accepted one left. A
     * sequence with no slot (`conv_idx` negative) has no history to advance, and the recurrent
     * half skips it the same way. Under anchor mode a 0-row sequence still replays and publishes
     * its accepted prefix without touching conv state. */
    const int na   = nacc ? *(const int32_t*)(nacc + n) : 1;
    const int off  = na > 0 ? na - 1 : 0;
    const int cslot = cidx ? *(const int32_t*)(cidx + n) : n;
    if (qlen > 0 && cslot < 0) return;
    const int rd = na > 0 ? na - 1 : 0;
    int slot_in = sidx
        ? *(const int32_t*)(sidx + (size_t)n * (size_t)sidx_p + (rd < sw ? rd : sw - 1))
        : n;
    /* The `anchor` form's six columns, and the copy of the committed state the stamp at the read
     * factor block picks out: a stamp of 1, 2 or 3 (the column its writer published from) puts the
     * anchor at column 3 - (stamp - 1), and a block no step has written yet -- a zero -- at
     * column 2, where every step publishes. A column the caller left negative is a sequence with
     * no state, as a negative slot is below, and nothing is written for it. A prefix longer than
     * the block's sixteen records cannot be replayed, so it is not half-replayed either. */
    int acol[6] = { 0, 0, 0, 0, 0, 0 };
    if (anchor) {
        if (na > kCrARec) return;
        int pad = 0;
        for (int c = 0; c < 6; ++c) {
            acol[c] = sidx ? *(const int32_t*)(sidx + (size_t)n * (size_t)sidx_p + (size_t)c) : -1;
            pad |= (acol[c] < 0);
        }
        if (pad) return;
        const int mv = (int)(cr_sld<SDT>(state + (size_t)acol[4] * (size_t)st_slot +
                                         (size_t)h * (size_t)st_head + (size_t)kCrAMark) + 0.5f);
        slot_in = acol[(mv >= 1 && mv <= 3) ? 3 - (mv - 1) : 2];
    }
    if (slot_in < 0) return;

    if (qlen > 0) {
        /* ---- 1. the window: conv_width - 1 entries of history, then this step's `x` rows ----- */
        if (tid < kCrCV) {
            const int c   = tid;
            const int col = cr_col(c, hk, h, Hg, kCrK, kCrV);
            /* History first, as the unfused pair reads it: the old window at `off`, then the step's
             * own inputs. A slot the cache does not have reads as zeros, as an unwritten window
             * would. */
            for (int i = 0; i < kCrW - 1; ++i)
                sWin[i * kCrCV + c] = cs ? cs[(size_t)cslot * (size_t)cs_slot +
                                             (size_t)col * (size_t)cs_dim +
                                             (size_t)(off + i) * (size_t)cs_tok]
                                         : (uint16_t)0;
        }
        for (int i = tid; i < qlen * kCrCV; i += kCrThr) {
            const int t = i / kCrCV, c = i % kCrCV;
            sWin[(t + kCrW - 1) * kCrCV + c] =
                x[(size_t)(bos + t) * (size_t)x_pitch + (size_t)cr_col(c, hk, h, Hg, kCrK, kCrV)];
        }
        __syncthreads();

        /* ---- 2. the convolution, silu'd and rounded to bf16 as the pair's staging tensor ----- */
        if (tid < kCrCV) {
            const int c   = tid;
            const int col = cr_col(c, hk, h, Hg, kCrK, kCrV);
            float bias = 0.0f;
            if (cb) bias = cr_ld(cb, col, cb_f32 == 0);
            float w[kCrW];
#pragma unroll
            for (int j = 0; j < kCrW; ++j) w[j] = cr_ld(cw, (long long)col * cw_pitch + j, cw_f32 == 0);
            for (int t = 0; t < qlen; ++t) {
                float acc = bias;
#pragma unroll
                for (int j = 0; j < kCrW; ++j)
                    acc += bf16_to_f32(sWin[(t + j) * kCrCV + c]) * w[j];
                sCV[t * kCrCV + c] = f32_to_bf16(cr_silu(acc));
            }
        }
        /* The window shifts down by one: the tail of the old history, then this step's inputs. Read
         * out of LDS, so each value head's own v channels are safe in place. The q and k channels are
         * one key head's, shared by all `grp` value heads in its group: arrive on `conv_ctr` after all
         * reads into sWin have finished so only the LAST arriving workgroup overwrites q/k in `cs`
         * (preventing an inter-workgroup WAR data race against slower sibling value heads). */
        bool write_qk = (grp == 1);
        if (grp > 1 && cs) {
            __threadfence();
            unsigned int* const cc = conv_ctr + (size_t)n * (size_t)Hg + (size_t)hk;
            if (tid == 0)
                sArrive = __hip_atomic_fetch_add(cc, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            __syncthreads();
            if (sArrive == (unsigned int)(grp - 1)) {
                if (tid == 0) atomicExch(cc, 0u);
                __threadfence();
                write_qk = true;
            }
        }
        if (tid < kCrCV && (tid >= 2 * kCrK || write_qk) && cs) {
            const int c   = tid;
            uint16_t* base = cs + (size_t)cslot * (size_t)cs_slot +
                             (size_t)cr_col(c, hk, h, Hg, kCrK, kCrV) * (size_t)cs_dim;
            for (int i = 0; i + 1 < kCrW - 1; ++i) base[(size_t)i * (size_t)cs_tok] = sWin[(i + 1) * kCrCV + c];
            for (int t = 0; t < qlen; ++t)
                base[(size_t)(t + kCrW - 2) * (size_t)cs_tok] = sWin[(t + kCrW - 1) * kCrCV + c];
        }
    }

    const int f_a = dt_flags & 1, f_z = (dt_flags >> 1) & 1, f_nw = (dt_flags >> 2) & 1;
    const int f_b = (dt_flags >> 5) & 1;
    const float alog = a_log ? cr_ld(a_log, (long long)h * al_s, (dt_flags >> 3) & 1) : 0.0f;
    const float dtb  = dt_bias ? cr_ld(dt_bias, (long long)h * dt_s, (dt_flags >> 4) & 1) : 0.0f;
    const float dec0 = -expf(alog);

    /* The decay and beta of every token, once for the workgroup: they are per (token, value head),
     * and every thread of the workgroup would otherwise read the same two words. */
    if (tid < qlen) {
        const int tok = bos + tid;
        const float ai = cr_ld(av, (long long)tok * a_p + h, f_a);
        const float bi = cr_ld(bv, (long long)tok * b_p + h, f_b);
        sGT[tid] = dec0 * cr_softplus(ai + dtb, spthr);
        sBT[tid] = cr_sigmoid(bi);
    }

    /* The state this thread owns: V row vr, K elements d0..d0+31, at whatever slot and head
     * strides the cache declares. */
    const size_t st_base = (size_t)slot_in * (size_t)st_slot + (size_t)h * (size_t)st_head;
    ST* __restrict__ sp = state + st_base + (size_t)vr * (size_t)kCrK + (size_t)d0;
    float St[kCrQ];
    if constexpr (SDT) {
#pragma unroll
        for (int i = 0; i < kCrQ; ++i) St[i] = (float)sp[i];
    } else {
#pragma unroll
        for (int i = 0; i < kCrQ; ++i) St[i] = *(const float*)(sp + i);
    }
    __syncthreads();

    /* `anchor`: fold the accepted prefix in -- one record's rank-1 update a token, each 32-row
     * group of head_v from its own copy of k and its own (decay, beta), in the token loop's own
     * arithmetic -- then publish the state the step starts from and stamp the three factor blocks
     * so the next step reads this publication. The barriers are here because the six columns are
     * the caller's: a slot that is both the anchor's and a factor block would otherwise be
     * overwritten under another thread's replay, and the stamp (which sits inside the block) under
     * a publication of its own. */
    if (anchor) {
        const ST* const fb = state + (size_t)acol[4] * (size_t)st_slot + (size_t)h * (size_t)st_head;
        const int agi = vr >> 5;              /* the record's group of this thread's V row */
        for (int t = 0; t < na; ++t) {
            const ST* const f = fb + (size_t)t * (size_t)kCrFstr;
            const float dec = expf(cr_sld<SDT>(f + kCrAGb + 2 * agi));
            const float bt  = cr_sld<SDT>(f + kCrAGb + 2 * agi + 1);
            const float ve  = cr_sld<SDT>(f + kCrAVb + vr);
            float sk2 = 0.0f;
#pragma unroll
            for (int i = 0; i < kCrQ; ++i) {
                St[i] *= dec;
                sk2 += St[i] * cr_sld<SDT>(f + agi * kCrK + d0 + i);
            }
            sk2 = r2d_xor_sum<4>(sk2);
            const float au = bt * (ve - sk2);
#pragma unroll
            for (int i = 0; i < kCrQ; ++i) St[i] += au * cr_sld<SDT>(f + agi * kCrK + d0 + i);
        }
        __syncthreads();
        ST* const ap = state + (size_t)acol[2] * (size_t)st_slot + (size_t)h * (size_t)st_head +
                       (size_t)vr * (size_t)kCrK + (size_t)d0;
#pragma unroll
        for (int i = 0; i < kCrQ; ++i) cr_sst<SDT>(ap + i, St[i]);
        __syncthreads();
        if (tid == 0) {
            for (int c = 0; c < 3; ++c)
                cr_sst<SDT>(state + (size_t)acol[c + 3] * (size_t)st_slot +
                            (size_t)h * (size_t)st_head + (size_t)kCrAMark, (float)(c + 1));
        }
    }

    for (int t = 0; t < qlen; ++t) {
        const int tok = bos + t;

        /* The token's normalised q^ and k^, from the convolution's rounded output: one quad of
         * threads sums a quarter each and the quartet's butterfly closes both norms. */
        if (tid < 4) {
            float sq = 0.0f, sk = 0.0f;
#pragma unroll
            for (int i = 0; i < kCrQ; ++i) {
                const float qq = bf16_to_f32(sCV[t * kCrCV + d0 + i]);
                const float kk = bf16_to_f32(sCV[t * kCrCV + kCrK + d0 + i]);
                sq += qq * qq;
                sk += kk * kk;
            }
            sq = r2d_xor_sum<4>(sq);
            sk = r2d_xor_sum<4>(sk);
            if (tid == 0) {
                sQS = 1.0f / sqrtf(sq + l2eps) * scale;
                sKS = 1.0f / sqrtf(sk + l2eps);
            }
        }
        __syncthreads();
        {
            const float qs = sQS, ks = sKS;
#pragma unroll
            for (int i = 0; i < kCrQ; ++i) {
                sQf[d0 + i] = bf16_to_f32(sCV[t * kCrCV + d0 + i]) * qs;
                sKf[d0 + i] = bf16_to_f32(sCV[t * kCrCV + kCrK + d0 + i]) * ks;
            }
        }
        __syncthreads();

        const float gv = sGT[t];
        const float bt = sBT[t];
        const float dec = expf(gv);

        /* S = e^g S, then u = beta (v - S k^) with the d reduction across the quad. */
        float sk2 = 0.0f;
#pragma unroll
        for (int i = 0; i < kCrQ; ++i) {
            St[i] *= dec;
            sk2 += St[i] * sKf[d0 + i];
        }
        sk2 = r2d_xor_sum<4>(sk2);
        const float ve = bf16_to_f32(sCV[t * kCrCV + 2 * kCrK + vr]);
        const float uu = bt * (ve - sk2);

        /* S += u k^ and o = S^T q^ in the same pass over the registers. */
        float opart = 0.0f;
#pragma unroll
        for (int i = 0; i < kCrQ; ++i) {
            St[i] += uu * sKf[d0 + i];
            opart += St[i] * sQf[d0 + i];
        }
        opart = r2d_xor_sum<4>(opart);

        /* The gated RMS norm, over the head's V channels: four threads hold each row. */
        const float wsum = r2d_wave_sum(opart * opart);
        if (lane == 0) sWave[wave] = wsum;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < kCrNW; ++i) s += sWave[i];
            sNorm = s * 0.25f;
        }
        __syncthreads();

        if (qk == 0) {
            const float sc = 1.0f / sqrtf(sNorm / (float)kCrV + eps);
            float r = opart * sc;
            if (nw) r *= cr_ld(nw, (long long)vr * nw_s, f_nw);
            if (z) {
                const float zz = cr_ld(z, (long long)tok * z_ts + (long long)h * z_hs + vr, f_z);
                r *= (act == 1) ? cr_sigmoid(zz) : cr_silu(zz);
            }
            o[(size_t)tok * (size_t)o_ts + (size_t)h * (size_t)o_hs + vr] = f32_to_bf16(r);
        }

        /* This token's own slot: survivors are unknown until verification, so every candidate
         * writes one (docs/OPS.md). Under `anchor` there is one state and a record a token
         * instead, in the same order as the layout: the first row of each 32-row group of head_v
         * writes the group's copy of the normalised k^, whose 128 columns its four threads hold,
         * and that row's first thread the group's (decay, beta); every row's first thread writes
         * its own raw v. A record goes into all three factor blocks, which are the pages a paged
         * window can shift onto -- the next step reads whichever its stamp names, so all three
         * have to hold it (and when the three columns name one slot the writes are one). */
        if (anchor) {
            const int agi = vr >> 5;
            for (int c = 0; c < 3; ++c) {
                ST* const f = state + (size_t)acol[c + 3] * (size_t)st_slot +
                              (size_t)h * (size_t)st_head + (size_t)t * (size_t)kCrFstr;
                if ((vr & 31) == 0) {
#pragma unroll
                    for (int i = 0; i < kCrQ; ++i) cr_sst<SDT>(f + agi * kCrK + d0 + i, sKf[d0 + i]);
                    if (qk == 0) {
                        cr_sst<SDT>(f + kCrAGb + 2 * agi, gv);
                        cr_sst<SDT>(f + kCrAGb + 2 * agi + 1, bt);
                    }
                }
                if (qk == 0) cr_sst<SDT>(f + kCrAVb + vr, ve);
            }
        } else {
            const int so = sidx
                ? *(const int32_t*)(sidx + (size_t)n * (size_t)sidx_p + (t < sw ? t : sw - 1))
                : n;
            if (so >= 0) {
                ST* dp = state + (size_t)so * (size_t)st_slot + (size_t)h * (size_t)st_head +
                         (size_t)vr * (size_t)kCrK + (size_t)d0;
                if constexpr (SDT) {
#pragma unroll
                    for (int i = 0; i < kCrQ; ++i) dp[i] = (ST)St[i];
                } else {
#pragma unroll
                    for (int i = 0; i < kCrQ; ++i) dp[i] = St[i];
                }
            }
        }

        /* `group` 128: the row this workgroup just stored, quantised in place. Read back through
         * the store, so the codes are the quantiser's over the bf16 `o` and not over the f32
         * behind it. */
        if (had == 1) {
            __threadfence_block();
            __syncthreads();
            r2d_q8_group<128>(o + (size_t)tok * (size_t)o_ts + (size_t)h * (size_t)o_hs,
                              oq + (size_t)tok * (size_t)oq_pitch + (size_t)h * kCrV,
                              os + (size_t)tok * (size_t)os_pitch + (size_t)h, sSh, tid);
        }
        __syncthreads();
    }

    /* `group` 256: one scale over a pair of value heads, which no single workgroup can see. The
     * pair arrives at a counter; the second arrival quantises both heads' rows for every token
     * from the stored `o` and clears the counter for the next launch. Nothing waits, so a
     * workgroup whose partner has not been scheduled yet cannot hold a CU. */
    if (had == 2 && qlen > 0) {
        __threadfence();
        __syncthreads();
        unsigned int* const pc = pair_ctr + (size_t)n * (size_t)(Hv / 2) + (size_t)(h >> 1);
        if (tid == 0) sArrive = atomicAdd(pc, 1u);
        __syncthreads();
        if (sArrive == 1u) {
            if (tid == 0) atomicExch(pc, 0u);
            __threadfence();
            const int h0 = h & ~1;
            for (int t = 0; t < qlen; ++t) {
                const size_t tok = (size_t)(bos + t);
                r2d_q8_group<256>(o + tok * (size_t)o_ts + (size_t)h0 * (size_t)o_hs,
                                  oq + tok * (size_t)oq_pitch + (size_t)h0 * kCrV,
                                  os + tok * (size_t)os_pitch + (size_t)(h0 >> 1), sSh, tid);
            }
        }
    }
}

/* ================================================================== the pair counters
 *
 * A block of counters per `o` buffer, made zero at its first launch and kept between launches --
 * libr4d's arrangement (r4d_keyed.hip) and for the same reason: the plugin scratch is handed to a
 * launch without a promise that it is zero, and a pair counter that starts at one would silently
 * skip a layer's quantisation. Keyed by device and `o`, dropped when the core frees that memory. */

namespace {

struct CrBlock { unsigned int* p; int dev; };
using CrKey = std::pair<int, const void*>;

std::mutex& cr_mu() { static std::mutex m; return m; }
std::map<CrKey, CrBlock>& cr_blocks() { static std::map<CrKey, CrBlock> b; return b; }

unsigned int* cr_pair_ctr(RadStream s, const void* out) {
    (void)s;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return nullptr;
    const CrKey key{ dev, out };
    {
        std::lock_guard<std::mutex> lk(cr_mu());
        auto it = cr_blocks().find(key);
        if (it != cr_blocks().end()) return it->second.p;
    }
    void* p = nullptr;
    const size_t nbytes = (size_t)(2 * kCrPairCap) * sizeof(unsigned int);
    if (hipMalloc(&p, nbytes) != hipSuccess) return nullptr;
    if (hipMemset(p, 0, nbytes) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
        (void)hipFree(p);
        return nullptr;
    }
    const unsigned int* kept = nullptr;
    {
        std::lock_guard<std::mutex> lk(cr_mu());
        const auto ins = cr_blocks().emplace(key, CrBlock{ (unsigned int*)p, dev });
        if (ins.second) return ins.first->second.p;
        kept = ins.first->second.p;
    }
    (void)hipFree(p);   /* another thread made this key's block first */
    return const_cast<unsigned int*>(kept);
}

}  /* namespace */

/* ================================================================== launch */

/* What the two entry points share. `had` is 0 for gdn_conv_recurrent_update, 1 for the `_had` op
 * at `group` 128 and 2 at 256. */
static int conv_recurrent_launch(const RadArgs* a, RadStream stream, int had) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const RadTensor* X   = r2d_opt(a, 0);
    const RadTensor* CW  = r2d_opt(a, 1);
    const RadTensor* CB  = r2d_opt(a, 2);
    const RadTensor* CST = r2d_opt(a, 3);
    const RadTensor* CID = r2d_opt(a, 4);
    const RadTensor* AV  = r2d_opt(a, 5);
    const RadTensor* BV  = r2d_opt(a, 6);
    const RadTensor* AL  = r2d_opt(a, 7);
    const RadTensor* DT  = r2d_opt(a, 8);
    const RadTensor* S   = r2d_opt(a, 9);
    const RadTensor* SI  = r2d_opt(a, 10);
    const RadTensor* NA  = r2d_opt(a, 11);
    const RadTensor* CU  = r2d_opt(a, 12);
    const RadTensor* Z   = r2d_opt(a, 13);
    const RadTensor* NW  = r2d_opt(a, 14);
    const RadTensor* O   = r2d_opt(a, 15);
    const RadTensor* OQ  = r2d_opt(a, 16);
    const RadTensor* OS  = r2d_opt(a, 17);
    if (!X || !CW || !CST || !CID || !AV || !BV || !AL || !DT || !S || !SI || !CU || !Z ||
        !NW || !O)
        return R2D_NO(RAD_E_INVAL);

    /* The epilogue is all-or-nothing, and required on the `_had` op. The base op has the same two
     * optional outputs for an fp8 out projection, which is not this row's: a call that asks for
     * them is left to the library that writes them. */
    if ((OQ != nullptr) != (OS != nullptr)) return R2D_NO(RAD_E_INVAL);
    if (had != 0 && !OQ) return R2D_NO(RAD_E_INVAL);
    if (had == 0 && OQ) return R2D_NO(RAD_E_UNSUPPORTED);

    /* Which contract about the state cache this call asks for (see the header): the per-candidate
     * form is the default and what libref serves; `anchor` is the second, a different cache layout
     * over the same operands. Any other name is a form this row cannot answer. */
    const char* sf = r2d_gets(a, "state_form");
    const int anchor = sf != nullptr && std::strcmp(sf, "anchor") == 0;
    if (sf && !anchor && std::strcmp(sf, "per_candidate") != 0) return R2D_NO(RAD_E_UNSUPPORTED);

    /* The geometry the kernels are instantiated for: head_k 128, head_v 128, conv_width 4. */
    if (r2d_geti_or(a, "head_k", kCrK) != kCrK || r2d_geti_or(a, "head_v", kCrV) != kCrV)
        return R2D_NO(RAD_E_UNSUPPORTED);
    if (r2d_geti_or(a, "conv_width", kCrW) != kCrW) return R2D_NO(RAD_E_UNSUPPORTED);

    /* The step's height. `q_len` is the BAND's ceiling, not this call's token count: a decode step
     * inside a `q_len` 1..8 band carries one row per sequence, so the scheduler issues the op at
     * q_len 1 while the resolved geometry -- and the buffers, which are sized for the band -- still
     * say 8. What the step really is, the operands say: `o`'s rows are its tokens in all and `cu`
     * its runs, so no run can be taller than T - (n_seq - 1). Only extents that must merely be big
     * enough are measured against that bound; the ceiling stays where it belongs, as the LDS
     * budget's bound (the window and the convolution are staged per token), because a band is a
     * promise about every call inside it. */
    const long long q_len = r2d_geti_or(a, "q_len", 0);
    if (q_len <= 0 || q_len > kCrTMax) return R2D_NO(RAD_E_UNSUPPORTED);

    if (X->dtype != RAD_BF16 || O->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    if (O->rank != 3 || O->shape[2] != kCrV) return R2D_NO(RAD_E_SHAPE);
    const long long T  = O->shape[0];
    const long long Hv = O->shape[1];
    if (T <= 0 || Hv <= 0 || r2d_row_pitch(O) < 0) return R2D_NO(RAD_E_SHAPE);
    const long long o_ts = O->stride[0], o_hs = O->stride[1];

    /* The sequences come from `cu` alone, as on gdn_conv_update, which reads the same tensor on the
     * same step. Read here because `cu` is also what says how tall the step is. */
    if (CU->dtype != RAD_I32 || CU->rank < 1 || CU->stride[CU->rank - 1] != 1 ||
        CU->shape[CU->rank - 1] < 2)
        return R2D_NO(RAD_E_SHAPE);
    const long long n_seq = CU->shape[CU->rank - 1] - 1;
    if (n_seq > 65535) return R2D_NO(RAD_E_UNSUPPORTED);
    /* Sequences may have qlen == 0 (e.g. 0-row anchor replays or padded entries in `cu`), so a
     * single sequence can own up to all `T` rows regardless of `n_seq`. */
    const long long hmax = std::min<long long>(q_len, T);
    if (hmax > kCrTMax) return R2D_NO(RAD_E_UNSUPPORTED);

    /* Head geometry from `o` ([tokens, Hv, head_v]) and `x` ([q | k | v] columns, 2 Hg head_k +
     * Hv head_v wide), the two tensors that state it. */
    if (X->rank < 2 || X->stride[X->rank - 1] != 1) return R2D_NO(RAD_E_STRIDE);
    if (X->shape[X->rank - 2] < T) return R2D_NO(RAD_E_SHAPE);
    const long long conv_dim = X->shape[X->rank - 1];
    const long long x_pitch  = X->stride[X->rank - 2];
    if (conv_dim <= Hv * kCrV || (conv_dim - Hv * kCrV) % (2 * kCrK)) return R2D_NO(RAD_E_SHAPE);
    const long long Hg = (conv_dim - Hv * kCrV) / (2 * kCrK);
    if (Hv % Hg) return R2D_NO(RAD_E_SHAPE);
    if (r2d_geti_or(a, "n_head_v", Hv) != Hv) return R2D_NO(RAD_E_SHAPE);
    /* The pair and conv arrival counters are one block for every step of a model; beyond it there
     * is nothing to arrive at, so the call is refused rather than launched against a short block. */
    if (had == 2 && n_seq * (Hv / 2) > kCrPairCap) return R2D_NO(RAD_E_UNSUPPORTED);
    if (Hv > Hg && n_seq * Hg > kCrPairCap) return R2D_NO(RAD_E_UNSUPPORTED);
    /* At `group` 256 a value head's scale is its pair's, so the heads must pair: an odd one would
     * arrive at a counter no partner reaches, leaving its codes unwritten and the counter at one
     * for the next step's first arrival. The row's constraints refuse it first; this is what a
     * caller that skipped them meets. */
    if (had == 2 && (Hv & 1)) return R2D_NO(RAD_E_UNSUPPORTED);

    /* The convolution's weight and bias: [conv_dim, conv_width] and [conv_dim], bf16 (what a
     * checkpoint holds) or f32 (what a converted one holds). */
    if (CW->dtype != RAD_BF16 && CW->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
    if (CW->rank < 1 || CW->stride[CW->rank - 1] != 1) return R2D_NO(RAD_E_STRIDE);
    if (CW->shape[CW->rank - 1] < kCrW) return R2D_NO(RAD_E_SHAPE);
    const long long cw_pitch = CW->rank >= 2 ? CW->stride[CW->rank - 2] : kCrW;
    if (r2d_numel(CW) < conv_dim * kCrW) return R2D_NO(RAD_E_SHAPE);
    if (CB && CB->dtype != RAD_BF16 && CB->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);

    /* The convolution's cache: [slots, conv_dim, state_len], last stride 1, and deep enough for
     * the read this step makes and the write it leaves behind. */
    if (CST->dtype != RAD_BF16) return R2D_NO(RAD_E_DTYPE);
    if (CST->rank != 3 || CST->stride[2] != 1) return R2D_NO(RAD_E_STRIDE);
    if (CST->shape[1] != conv_dim) return R2D_NO(RAD_E_SHAPE);
    /* Deep enough for both ends of the rolling window: the write leaves the run's last token at
     * h + conv_width - 3 for a run of h, and the next step's read starts at most h - 1 entries in
     * (a num_accepted of h). Measured against this step's height, so a cache sized for the band
     * serves a one-row decode. A shorter cache is a caller bug, not something to clamp. */
    const long long cs_len = CST->shape[2];
    if (cs_len < hmax + kCrW - 2) return R2D_NO(RAD_E_SHAPE);
    if (CID->dtype != RAD_I32 || CID->rank < 1 || CID->stride[CID->rank - 1] != 1)
        return R2D_NO(RAD_E_DTYPE);

    /* The gate, beta, A_log, dt_bias, z and the norm gain each arrive f32 or bf16, independently:
     * libref reads them all through ldt. */
    auto fl = [](const RadTensor* t, int bit) {
        const int bf = t && t->dtype == RAD_BF16;
        return (!t || t->dtype == RAD_F32 || bf) ? (bf << bit) : -1;
    };
    if (fl(AV, 0) < 0 || fl(BV, 0) < 0) return R2D_NO(RAD_E_DTYPE);
    const int dt_flags = fl(AV, 0) | fl(Z, 1) | fl(NW, 2) | fl(AL, 3) | fl(DT, 4) | fl(BV, 5);
    if (dt_flags < 0) return R2D_NO(RAD_E_DTYPE);

    int dact = 0;
    if (const char* acts = r2d_gets(a, "act")) {
        if (std::strcmp(acts, "silu") == 0)          dact = 0;
        else if (std::strcmp(acts, "sigmoid") == 0)  dact = 1;
        else return R2D_NO(RAD_E_UNSUPPORTED);
    }

    long long a_p = 0, b_p = 0;
    {
        long long Ta = 0, Ha = 0, Tb = 0, Hb = 0;
        if (!r2d_pitch2(AV, &Ta, &Ha, &a_p) || Ta != T || Ha != Hv) return R2D_NO(RAD_E_SHAPE);
        if (!r2d_pitch2(BV, &Tb, &Hb, &b_p) || Tb != T || Hb != Hv) return R2D_NO(RAD_E_SHAPE);
    }

    /* z is the right `head_v` columns of the fused in-projection in some models, so its token
     * pitch is the row's, not heads * head_v. */
    long long z_hs = 0, z_ts = 0;
    if (Z->rank == 2) {
        if (Z->stride[1] != 1 || Z->shape[1] < Hv * kCrV || Z->shape[0] < T)
            return R2D_NO(RAD_E_SHAPE);
        z_ts = Z->stride[0];
        z_hs = kCrV * Z->stride[1];
    } else {
        long long Tz = 0, Hz = 0;
        if (!r2d_plane3(Z, kCrV, &Tz, &Hz, &z_hs, &z_ts) || Tz != T || Hz != Hv)
            return R2D_NO(RAD_E_SHAPE);
    }
    const long long al_s = AL->stride[AL->rank - 1];
    const long long dt_s = DT->stride[DT->rank - 1];
    const long long nw_s = NW->stride[NW->rank - 1];

    if ((long long)r2d_numel(CID) < n_seq) return R2D_NO(RAD_E_SHAPE);
    if (NA && (NA->dtype != RAD_I32 || r2d_numel(NA) < n_seq)) return R2D_NO(RAD_E_SHAPE);
    if (had == 2 && n_seq * (Hv / 2) > kCrPairCap) return R2D_NO(RAD_E_UNSUPPORTED);

    const uint32_t st_dt = S->dtype;
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return R2D_NO(RAD_E_DTYPE);
    const long long sf16 = r2d_geti_or(a, "state_fp16", st_dt == RAD_F16 ? 1 : 0);
    if ((sf16 != 0) != (st_dt == RAD_F16)) return R2D_NO(RAD_E_DTYPE);
    long long st_slot = 0, st_head = 0;
    if (!r2d_state_strides(S, kCrK, 1, Hv, &st_slot, &st_head)) return R2D_NO(RAD_E_STRIDE);
    /* `anchor` names six slots a sequence -- three copies of the committed state and three factor
     * blocks -- so a state with no slot dimension would have every column read and written through
     * one block, which is not that contract. */
    if (anchor && st_slot <= 0) return R2D_NO(RAD_E_SHAPE);

    int sw = 1;
    long long sidx_p = 1;
    if (SI->dtype != RAD_I32 && SI->dtype != RAD_U32) return R2D_NO(RAD_E_DTYPE);
    if (SI->rank < 1 || SI->stride[SI->rank - 1] != 1) return R2D_NO(RAD_E_STRIDE);
    sw = (int)(SI->rank >= 2 ? SI->shape[SI->rank - 1] : 1);
    sidx_p = SI->rank >= 2 ? SI->stride[SI->rank - 2] : SI->stride[0];
    if (SI->rank >= 2 && SI->shape[SI->rank - 2] < n_seq) return R2D_NO(RAD_E_SHAPE);
    if (SI->rank == 1 && SI->shape[0] < n_seq) return R2D_NO(RAD_E_SHAPE);
    /* One entry a row of a run: a table shorter than the tallest run would give two rows the same
     * state slot and one of them would be lost. `anchor` reads its six columns instead, whatever
     * the step's height, and needs no column a row. */
    if (anchor ? (sw < 6) : ((long long)sw < hmax)) return R2D_NO(RAD_E_SHAPE);

    /* The epilogue's two outputs: one scale a (token, value head) for `group` 128, one a pair for
     * 256, and the codes laid out as [tokens, n_head_v * head_v]. */
    long long oq_pitch = 0, os_pitch = 0;
    if (OQ) {
        if (OQ->dtype != RAD_I8 || OS->dtype != RAD_F32) return R2D_NO(RAD_E_DTYPE);
        oq_pitch = r2d_row_pitch(OQ);
        os_pitch = r2d_row_pitch(OS);
        const long long qgrp = had == 2 ? 2 * kCrV : kCrV;
        if (oq_pitch < Hv * kCrV) return R2D_NO(RAD_E_STRIDE);
        if (os_pitch < (qgrp == 2 * kCrV ? Hv / 2 : Hv)) return R2D_NO(RAD_E_STRIDE);
        if (((uintptr_t)OQ->data & 3u) != 0 || (oq_pitch & 3) != 0) return R2D_NO(RAD_E_STRIDE);
        if (Hv % 2 && had == 2) return R2D_NO(RAD_E_SHAPE);
    }

    /* The counters the pair protocol and shared q/k conv_state barrier arrive at. Made here so a
     * launch never allocates. */
    unsigned int* pair_ctr = nullptr;
    unsigned int* conv_ctr = nullptr;
    if (had == 2 || Hv > Hg) {
        unsigned int* ctr = cr_pair_ctr(stream, O->data);
        if (!ctr) return R2D_NO(RAD_E_NOMEM);
        pair_ctr = ctr;
        conv_ctr = ctr + kCrPairCap;
    }

    const float fscale = (float)rad_args_getf_or(a, "scale", 1.0);
    const float l2eps  = (float)rad_args_getf_or(a, "l2_eps", 1e-6);
    const float neps   = (float)rad_args_getf_or(a, "eps", 1e-6);
    const float spthr  = (float)rad_args_getf_or(a, "softplus_thr", 20.0);

    const dim3 grid((unsigned)Hv, (unsigned)n_seq);
    const dim3 blk((unsigned)kCrThr);
    const hipStream_t hs = (hipStream_t)stream;

#define R2D_CR(SDTC, STT)                                                                          \
    gdn_conv_recurrent_kernel<SDTC><<<grid, blk, 0, hs>>>(                                         \
        (const uint16_t*)X->data, x_pitch, CW->data, cw_pitch, CW->dtype == RAD_F32,               \
        CB ? CB->data : nullptr, CB && CB->dtype == RAD_F32,                                       \
        (uint16_t*)CST->data, CST->stride[0], CST->stride[1], CST->stride[2],                      \
        (const int32_t*)CID->data, AV->data, a_p, BV->data, b_p,                                   \
        AL->data, al_s, DT->data, dt_s, dt_flags,                                                  \
        (STT*)S->data, st_slot, st_head,                                                           \
        (const int32_t*)SI->data, sw, sidx_p, anchor, NA ? (const int32_t*)NA->data : nullptr,      \
        (const int32_t*)CU->data, Z->data, z_hs, z_ts, NW->data, nw_s,                             \
        (uint16_t*)O->data, o_hs, o_ts,                                                            \
        OQ ? (int8_t*)OQ->data : nullptr, oq_pitch, OS ? (float*)OS->data : nullptr, os_pitch,     \
        pair_ctr, conv_ctr, had, (int)Hg, (int)Hv, fscale, l2eps, neps, spthr, dact)

    if (st_dt == RAD_F16) R2D_CR(1, _Float16);
    else                  R2D_CR(0, float);
#undef R2D_CR

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}

}  /* namespace */

/* gdn_conv_recurrent_update's schema: [x, conv_w, conv_b?, conv_state, conv_idx, a, b, A_log,
 * dt_bias, state, state_idx, num_accepted, cu, z, norm_w, o, o_q?, o_scale?]. */
extern "C" int r2d_rad_gdn_conv_recurrent_update(const RadArgs* a, RadStream stream) {
    return conv_recurrent_launch(a, stream, 0);
}

/* gdn_conv_recurrent_update_had: the same launch, its epilogue writing had_quant_act_i8g's codes
 * of `o` at the op's `group` (128, or 256 for IQ8R's one scale over two value heads). */
extern "C" int r2d_rad_gdn_conv_recurrent_update_had(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const long long grp = r2d_geti_or(a, "group", kCrV);
    if (grp != kCrV && grp != 2 * kCrV) return R2D_NO(RAD_E_UNSUPPORTED);
    return conv_recurrent_launch(a, stream, grp == 2 * kCrV ? 2 : 1);
}

/* What this row is a fusion OF: gdn_conv_recurrent_update, then had_quant_act_i8g over the `o` it
 * wrote. The chain is exact -- the base row is this kernel with the epilogue off, and the codes are
 * r2d_q8.h's, the routine the quantiser's own row runs -- so it is declared, and a caller reading
 * the claim learns what the op means.
 *
 * It cannot be handed over as a RadFuseStep chain, though, and the hook says so rather than
 * describing something else: the first step's operand list is gdn_conv_recurrent_update's
 * eighteen (x, conv_w, conv_b, conv_state, conv_idx, a, b, A_log, dt_bias, state, state_idx,
 * num_accepted, cu, z, norm_w, o, o_q, o_scale), and RadFuseStep::from holds RAD_MAX_FUSE_OPD =
 * 16. rad-kbench therefore records the fold as a chain it could not walk -- and still launches it,
 * which is the coverage this row has from the tool: libref implements the base op and the
 * quantiser separately and has no row for their fold, so it is the oracle of neither. */
extern "C" int r2d_fuse_gdn_conv_recurrent_update_had(const RadParam* p, int n_p, uint64_t present,
                                                      int step, RadFuseStep* out) {
    (void)p; (void)n_p; (void)present; (void)step; (void)out;
    return RAD_E_UNSUPPORTED;
}

/* The counters live in this library's own block rather than the launch's scratch (see above), but
 * the row still states the bytes a step asks for: it is what tells the engine the launch keeps
 * state between calls, so it must not be run beside another. */
extern "C" int64_t r2d_rad_gdn_conv_recurrent_scratch(const RadArgs* a) {
    if (!a) return 0;
    return (int64_t)(2 * kCrPairCap) * (int64_t)sizeof(unsigned int);
}

/* The core has freed [base, base + bytes): drop the counter blocks kept for outputs inside it, as
 * libr4d's r4d_keyed.hip does. */
extern "C" void rad_plugin_freed(const void* base, int64_t bytes) {
    if (!base || bytes <= 0) return;
    const char* lo = (const char*)base;
    const char* hi = lo + bytes;
    std::vector<CrBlock> gone;
    {
        std::lock_guard<std::mutex> lk(cr_mu());
        for (auto it = cr_blocks().begin(); it != cr_blocks().end();) {
            const char* out = (const char*)it->first.second;
            if (out >= lo && out < hi) {
                gone.push_back(it->second);
                it = cr_blocks().erase(it);
            } else {
                ++it;
            }
        }
    }
    if (gone.empty()) return;
    int was = -1;
    const bool have_was = hipGetDevice(&was) == hipSuccess;
    for (const CrBlock& b : gone) {
        (void)hipSetDevice(b.dev);
        (void)hipFree(b.p);
    }
    if (have_was) (void)hipSetDevice(was);
}
