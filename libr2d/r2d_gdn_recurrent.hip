/* r2d_gdn_recurrent.hip -- the gated delta net's decode recurrence on RDNA2
 * (gdn_recurrent_update, head_k 128, head_v 128, `state_form` per_candidate or anchor).
 *
 * Every generated token runs this once per linear layer: the rank-1 delta-rule update against the
 * paged state cache, with the gated RMS norm folded into the epilogue. One workgroup owns one
 * (sequence, value head): its 128 x 128 f32 state lives in registers (512 threads, 32 K elements
 * each: thread (vr, qk) holds V row vr's dwords [32 qk, 32 qk + 32)), so a token's two passes over
 * the state cross only a quad for the d reduction and a wave for the norm.
 *
 *   g  = -exp(A_log[h]) softplus(a[t, h] + dt_bias[h])
 *   q^ = q[t, hk] * scale / sqrt(q.q + l2_eps)     k^ = k[t, hk] / sqrt(k.k + l2_eps)
 *   S  = e^g S;  u = beta (v[t, h] - S k^);  S += u k^T          (beta = sigmoid(b[t, h]))
 *   o  = rmsnorm(S^T q^) * norm_w * act(z)
 *
 * State forms (`state_form`), which say what the state cache MEANS. `per_candidate`, the default:
 * the state is read from state_idx[n, num_accepted - 1] and every candidate token writes a slot of
 * its own, so a step that drafts n needs 1 + n slots. `anchor`: one committed state a sequence,
 * with each step's rank-1 factors recorded beside it and replayed on the next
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
 * tokens would have made, and a step whose prefix is empty leaves `o` and the state the bytes the
 * per_candidate form leaves. A sequence with no rows in the step is left as it is by the
 * per_candidate form; under `anchor` its accepted prefix is still folded in and the anchor
 * published, since the replay is the whole of what such a step asks for (libref's reading).
 *
 * Numerics: f32 throughout, expf and log1p as libref evaluates them, MACs in ascending k per lane
 * with the lanes' partials combined by a quad butterfly, and one bf16 rounding on `o`.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_plugin.h"

namespace {

constexpr int kRecK   = 128;
constexpr int kRecV   = 128;
constexpr int kRecThr = 512;              /* 16 waves: 4 threads a V row, 32 K elements each */
constexpr int kRecNW  = kRecThr / kWave;
constexpr int kRecQ   = kRecK / 4;        /* K elements a thread owns */

/* The `anchor` form's record block, inside one head's [head_v, head_k] block of a state slot
 * (abi/rad_gdn_anchor.h): the normalised k once per 32-row group of head_v, then the raw v, then
 * (decay exponent, beta) a group, and the shift stamp past the last record. At 128 x 128 a record
 * is 648 elements and the block holds libr4d's sixteen, so the stamp sits at 10368 -- libr4d's
 * layout byte for byte, which is the one a drafter's cache is written in. */
constexpr int kRecGrp  = kRecV / 32;                            /* 32-row groups of head_v */
constexpr int kRecRec  = 16;                                    /* records before the stamp */
constexpr int kRecFstr = kRecGrp * kRecK + kRecV + 2 * kRecGrp;  /* 648 elements a record */
constexpr int kRecVb   = kRecGrp * kRecK;                       /* where its raw v row starts */
constexpr int kRecGb   = kRecGrp * kRecK + kRecV;               /* and its (decay, beta) pairs */
constexpr int kRecMark = kRecRec * kRecFstr;                    /* the shift stamp */

template <int SDT> struct RecStateType { using T = float; };
template <>        struct RecStateType<1> { using T = _Float16; };

/* One element of the state cache, whichever dtype a slot holds. The anchor form reaches single
 * elements of a slot (a record's v, its decay exponent and beta, the shift stamp), which the
 * whole-row copies the per_candidate path stores do not. */
template <int SDT>
__device__ __forceinline__ float rec_sld(const typename RecStateType<SDT>::T* p) {
    if constexpr (SDT) return (float)*p;
    else               return *(const float*)p;
}
template <int SDT>
__device__ __forceinline__ void rec_sst(typename RecStateType<SDT>::T* p, float v) {
    using ST = typename RecStateType<SDT>::T;
    if constexpr (SDT) *p = (ST)v;
    else               *(float*)p = v;
}

/* An operand that may arrive f32 or bf16 (the model's gate and beta are bf16 columns of a fused
 * projection; libref's ldt reads either). */
__device__ __forceinline__ float rec_ld(const void* p, long long i, int bf16) {
    return bf16 ? bf16_to_f32((uint16_t)ldg_u16((const uint16_t*)p + i))
                : *(const float*)((const float*)p + i);
}

/* softplus as libref computes it (ref_common.h act_softplus), same expf and log1p. */
__device__ __forceinline__ float rec_softplus(float x, float thr) {
    if (x > thr) return x;
    return x > 0.0f ? x + log1pf(expf(-x)) : log1pf(expf(x));
}

template <int SDT>
__global__ __launch_bounds__(kRecThr) void gdn_recurrent_kernel(
    const uint16_t* __restrict__ q, long long q_hs, long long q_ts,
    const uint16_t* __restrict__ k, long long k_hs, long long k_ts,
    const uint16_t* __restrict__ v, long long v_hs, long long v_ts,
    const void* __restrict__ av, long long a_p, const void* __restrict__ bv, long long b_p,
    const void* __restrict__ a_log, long long al_s, const void* __restrict__ dt_bias, long long dt_s,
    int dt_flags,
    typename RecStateType<SDT>::T* __restrict__ state, long long st_slot, long long st_head,
    const int32_t* __restrict__ sidx, int sw, long long sidx_p, int anchor,
    const int32_t* __restrict__ nacc, const int32_t* __restrict__ cu,
    const void* __restrict__ z, long long z_hs, long long z_ts,
    const void* __restrict__ nw, long long nw_s,
    uint16_t* __restrict__ o, long long o_hs, long long o_ts,
    int Hg, int Hv, float scale, float l2eps, float eps, float spthr, int act) {
    using ST = typename RecStateType<SDT>::T;
    __shared__ float sQ[kRecK];
    __shared__ float sK[kRecK];
    __shared__ float sQS, sKS, sNorm, sWave[kRecNW];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int vr   = tid >> 2;            /* the V row this thread owns */
    const int qk   = tid & 3;             /* and its quarter of K */
    const int d0   = qk * kRecQ;

    const int h = (int)blockIdx.x;
    const int n = (int)blockIdx.y;
    const int grp = Hv / Hg;
    const int hk  = h / grp;

    const int bos   = *(const int32_t*)(cu + n);
    const int qlen  = *(const int32_t*)(cu + n + 1) - bos;
    if (qlen <= 0 && !anchor) return;
    /* `anchor` records this step's tokens past the block's sixteen, so a longer step has nowhere
     * to put them; the launcher refuses the calls it can see that in, and this the rest. */
    if (anchor && qlen > kRecRec) return;

    const int na = nacc ? *(const int32_t*)(nacc + n) : 1;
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
        if (na > kRecRec) return;
        int pad = 0;
        for (int c = 0; c < 6; ++c) {
            acol[c] = sidx ? *(const int32_t*)(sidx + (size_t)n * (size_t)sidx_p + (size_t)c) : -1;
            pad |= (acol[c] < 0);
        }
        if (pad) return;
        const int mv = (int)(rec_sld<SDT>(state + (size_t)acol[4] * (size_t)st_slot +
                                         (size_t)h * (size_t)st_head + (size_t)kRecMark) + 0.5f);
        slot_in = acol[(mv >= 1 && mv <= 3) ? 3 - (mv - 1) : 2];
    }
    if (slot_in < 0) return;

    /* The state this thread owns: V row vr, K elements d0..d0+31, at whatever slot and head
     * strides the cache declares. */
    const size_t st_base = (size_t)slot_in * (size_t)st_slot + (size_t)h * (size_t)st_head;
    ST* __restrict__ sp = state + st_base + (size_t)vr * (size_t)kRecK + (size_t)d0;
    float St[kRecQ];
    if constexpr (SDT) {
#pragma unroll
        for (int i = 0; i < kRecQ; ++i) St[i] = (float)sp[i];
    } else {
#pragma unroll
        for (int i = 0; i < kRecQ; ++i) St[i] = *(const float*)(sp + i);
    }

    /* Bit 0 the gate, 1 z, 2 the norm gain, 3 A_log, 4 dt_bias, 5 beta: each arrives f32 or
     * bf16 independently. */
    const int f_a = dt_flags & 1, f_z = (dt_flags >> 1) & 1, f_nw = (dt_flags >> 2) & 1;
    const int f_b = (dt_flags >> 5) & 1;
    const float alog = a_log ? rec_ld(a_log, (long long)h * al_s, (dt_flags >> 3) & 1) : 0.0f;
    const float dtb  = dt_bias ? rec_ld(dt_bias, (long long)h * dt_s, (dt_flags >> 4) & 1) : 0.0f;
    const float dec0 = -expf(alog);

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
            const ST* const f = fb + (size_t)t * (size_t)kRecFstr;
            const float dec = expf(rec_sld<SDT>(f + kRecGb + 2 * agi));
            const float bt  = rec_sld<SDT>(f + kRecGb + 2 * agi + 1);
            const float ve  = rec_sld<SDT>(f + kRecVb + vr);
            float sk2 = 0.0f;
#pragma unroll
            for (int i = 0; i < kRecQ; ++i) {
                St[i] *= dec;
                sk2 += St[i] * rec_sld<SDT>(f + agi * kRecK + d0 + i);
            }
            sk2 = r2d_xor_sum<4>(sk2);
            const float au = bt * (ve - sk2);
#pragma unroll
            for (int i = 0; i < kRecQ; ++i) St[i] += au * rec_sld<SDT>(f + agi * kRecK + d0 + i);
        }
        __syncthreads();
        ST* const ap = state + (size_t)acol[2] * (size_t)st_slot + (size_t)h * (size_t)st_head +
                       (size_t)vr * (size_t)kRecK + (size_t)d0;
#pragma unroll
        for (int i = 0; i < kRecQ; ++i) rec_sst<SDT>(ap + i, St[i]);
        __syncthreads();
        if (tid == 0) {
            for (int c = 0; c < 3; ++c)
                rec_sst<SDT>(state + (size_t)acol[c + 3] * (size_t)st_slot +
                             (size_t)h * (size_t)st_head + (size_t)kRecMark, (float)(c + 1));
        }
    }

    for (int t = 0; t < qlen; ++t) {
        const int tok = bos + t;

        /* The token's normalised q^ and k^, one quad of threads at a time in LDS. */
        if (tid < 4) {
            const uint16_t* qp = q + (size_t)tok * (size_t)q_ts + (size_t)hk * (size_t)q_hs + d0;
            const uint16_t* kp = k + (size_t)tok * (size_t)k_ts + (size_t)hk * (size_t)k_hs + d0;
            float sq = 0.0f, sk = 0.0f;
#pragma unroll
            for (int i = 0; i < kRecQ; ++i) {
                const float qq = bf16_to_f32((uint16_t)ldg_u16(qp + i));
                const float kk = bf16_to_f32((uint16_t)ldg_u16(kp + i));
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
            const uint16_t* qp = q + (size_t)tok * (size_t)q_ts + (size_t)hk * (size_t)q_hs + d0;
            const uint16_t* kp = k + (size_t)tok * (size_t)k_ts + (size_t)hk * (size_t)k_hs + d0;
            const float qs = sQS, ks = sKS;
#pragma unroll
            for (int i = 0; i < kRecQ; ++i) {
                sQ[d0 + i] = bf16_to_f32((uint16_t)ldg_u16(qp + i)) * qs;
                sK[d0 + i] = bf16_to_f32((uint16_t)ldg_u16(kp + i)) * ks;
            }
        }
        __syncthreads();

        const float ai = rec_ld(av, (long long)tok * a_p + h, f_a);
        const float bi = rec_ld(bv, (long long)tok * b_p + h, f_b);
        const float gv = dec0 * rec_softplus(ai + dtb, spthr);
        const float bt = 1.0f / (1.0f + expf(-bi));
        const float dec = expf(gv);

        /* S = e^g S, then u = beta (v - S k^) with the d reduction across the quad. */
        float sk2 = 0.0f;
#pragma unroll
        for (int i = 0; i < kRecQ; ++i) {
            St[i] *= dec;
            sk2 += St[i] * sK[d0 + i];
        }
        sk2 = r2d_xor_sum<4>(sk2);
        const float ve = bf16_to_f32(
            (uint16_t)ldg_u16(v + (size_t)tok * (size_t)v_ts + (size_t)h * (size_t)v_hs + vr));
        const float uu = bt * (ve - sk2);

        /* S += u k^ and o = S^T q^ in the same pass over the registers. */
        float opart = 0.0f;
#pragma unroll
        for (int i = 0; i < kRecQ; ++i) {
            St[i] += uu * sK[d0 + i];
            opart += St[i] * sQ[d0 + i];
        }
        opart = r2d_xor_sum<4>(opart);

        /* The gated RMS norm, over the head's V channels: four threads hold each row. */
        const float wsum = r2d_wave_sum(opart * opart);
        if (lane == 0) sWave[wave] = wsum;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < kRecNW; ++i) s += sWave[i];
            sNorm = s * 0.25f;
        }
        __syncthreads();

        if (qk == 0) {
            const float sc = 1.0f / sqrtf(sNorm / (float)kRecV + eps);
            float r = opart * sc;
            if (nw) r *= rec_ld(nw, (long long)vr * nw_s, f_nw);
            if (z) {
                const float zz = rec_ld(z, (long long)tok * z_ts + (long long)h * z_hs + vr, f_z);
                r *= (act == 1) ? (1.0f / (1.0f + expf(-zz))) : (zz / (1.0f + expf(-zz)));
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
                              (size_t)h * (size_t)st_head + (size_t)t * (size_t)kRecFstr;
                if ((vr & 31) == 0) {
#pragma unroll
                    for (int i = 0; i < kRecQ; ++i) rec_sst<SDT>(f + agi * kRecK + d0 + i, sK[d0 + i]);
                    if (qk == 0) {
                        rec_sst<SDT>(f + kRecGb + 2 * agi, gv);
                        rec_sst<SDT>(f + kRecGb + 2 * agi + 1, bt);
                    }
                }
                if (qk == 0) rec_sst<SDT>(f + kRecVb + vr, ve);
            }
        } else {
            const int so = sidx
                ? *(const int32_t*)(sidx + (size_t)n * (size_t)sidx_p + (t < sw ? t : sw - 1))
                : n;
            if (so >= 0) {
                ST* dp = state + (size_t)so * (size_t)st_slot + (size_t)h * (size_t)st_head +
                         (size_t)vr * (size_t)kRecK + (size_t)d0;
                if constexpr (SDT) {
#pragma unroll
                    for (int i = 0; i < kRecQ; ++i) dp[i] = (ST)St[i];
                } else {
#pragma unroll
                    for (int i = 0; i < kRecQ; ++i) dp[i] = St[i];
                }
            }
        }
        __syncthreads();
    }
}

}  /* namespace */

/* gdn_recurrent_update schema: [q, k, v, a, b, A_log, dt_bias, state, state_idx, num_accepted, cu,
 * z?, norm_w?, o, o_q?, o_scale?]. */
extern "C" int r2d_rad_gdn_recurrent_update(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const RadTensor* Q  = r2d_opt(a, 0);
    const RadTensor* K  = r2d_opt(a, 1);
    const RadTensor* V  = r2d_opt(a, 2);
    const RadTensor* AV = r2d_opt(a, 3);
    const RadTensor* BV = r2d_opt(a, 4);
    const RadTensor* AL = r2d_opt(a, 5);
    const RadTensor* DT = r2d_opt(a, 6);
    const RadTensor* S  = r2d_opt(a, 7);
    const RadTensor* SI = r2d_opt(a, 8);
    const RadTensor* NA = r2d_opt(a, 9);
    const RadTensor* CU = r2d_opt(a, 10);
    const RadTensor* Z  = r2d_opt(a, 11);
    const RadTensor* NW = r2d_opt(a, 12);
    const RadTensor* O  = r2d_opt(a, 13);
    const RadTensor* OQ = r2d_opt(a, 14);
    const RadTensor* OS = r2d_opt(a, 15);
    if (!Q || !K || !V || !AV || !BV || !S || !CU || !O) return R2D_NO(RAD_E_INVAL);
    /* The folded fp8 out-projection quantiser is not this row's; a call that asks for it is left
     * to the library that has it. */
    if (OQ || OS) return R2D_NO(RAD_E_UNSUPPORTED);

    /* Which contract about the state cache this call asks for (see the header): the per-candidate
     * form is the default; `anchor` is the second, a different cache layout over the same
     * operands. Any other name is a form this row cannot answer. */
    const char* sf = r2d_gets(a, "state_form");
    const int anchor = sf != nullptr && std::strcmp(sf, "anchor") == 0;
    if (sf && !anchor && std::strcmp(sf, "per_candidate") != 0) return R2D_NO(RAD_E_UNSUPPORTED);

    const long long hk_par = r2d_geti_or(a, "head_k", kRecK);
    const long long hv_par = r2d_geti_or(a, "head_v", kRecV);
    if (hk_par != kRecK || hv_par != kRecV) return R2D_NO(RAD_E_UNSUPPORTED);
    if (Q->dtype != RAD_BF16 || K->dtype != RAD_BF16 || V->dtype != RAD_BF16 ||
        O->dtype != RAD_BF16)
        return R2D_NO(RAD_E_DTYPE);
    /* The gate, beta, A_log, dt_bias, z and the norm gain each arrive f32 or bf16, independently:
     * libref reads them all through ldt, and a bf16 model mixes bf16 columns of a fused
     * projection with f32 per-head scalars. */
    auto fl = [](const RadTensor* t, int bit) {
        const int bf = t && t->dtype == RAD_BF16;
        return (!t || t->dtype == RAD_F32 || bf) ? (bf << bit) : -1;
    };
    if (fl(AV, 0) < 0 || fl(BV, 0) < 0) return R2D_NO(RAD_E_DTYPE);
    const int dt_flags = fl(AV, 0) | fl(Z, 1) | fl(NW, 2) | fl(AL, 3) | fl(DT, 4) | fl(BV, 5);
    if (dt_flags < 0) return R2D_NO(RAD_E_DTYPE);

    int dact = 0;
    if (const char* acts = r2d_gets(a, "act")) {
        if (std::strcmp(acts, "silu") == 0)       dact = 0;
        else if (std::strcmp(acts, "sigmoid") == 0) dact = 1;
        else return R2D_NO(RAD_E_UNSUPPORTED);
    }

    /* q [T, Hg, head_k], k likewise, v and o [T, Hv, head_v]: pitched planes, since the head is a
     * column slice of a fused projection in some models. */
    long long T = 0, Hg = 0, q_hs = 0, q_ts = 0;
    long long Tk = 0, Hgk = 0, k_hs = 0, k_ts = 0;
    long long Tv = 0, Hv = 0, v_hs = 0, v_ts = 0;
    long long To = 0, Ho = 0, o_hs = 0, o_ts = 0;
    if (!r2d_plane3(Q, kRecK, &T, &Hg, &q_hs, &q_ts)) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_plane3(K, kRecK, &Tk, &Hgk, &k_hs, &k_ts) || Tk != T || Hgk != Hg)
        return R2D_NO(RAD_E_SHAPE);
    if (!r2d_plane3(V, kRecV, &Tv, &Hv, &v_hs, &v_ts) || Tv != T) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_plane3(O, kRecV, &To, &Ho, &o_hs, &o_ts) || To != T || Ho != Hv)
        return R2D_NO(RAD_E_SHAPE);
    const long long hv_par2 = r2d_geti_or(a, "n_head_v", Hv);
    if (hv_par2 != Hv) return R2D_NO(RAD_E_SHAPE);
    if (Hg <= 0 || Hv <= 0 || Hv % Hg != 0) return R2D_NO(RAD_E_SHAPE);

    long long Ta = 0, Ha = 0, a_p = 0, Tb = 0, Hb = 0, b_p = 0;
    if (!r2d_pitch2(AV, &Ta, &Ha, &a_p) || Ta != T || Ha != Hv) return R2D_NO(RAD_E_SHAPE);
    if (!r2d_pitch2(BV, &Tb, &Hb, &b_p) || Tb != T || Hb != Hv) return R2D_NO(RAD_E_SHAPE);

    long long Tz = 0, Hz = 0, z_hs = 0, z_ts = 0;
    if (Z && (!r2d_plane3(Z, kRecV, &Tz, &Hz, &z_hs, &z_ts) || Tz != T || Hz != Hv))
        return R2D_NO(RAD_E_SHAPE);

    if (!CU || CU->dtype != RAD_I32 || CU->rank < 1 || CU->stride[CU->rank - 1] != 1 ||
        CU->shape[CU->rank - 1] < 2)
        return R2D_NO(RAD_E_SHAPE);
    const long long n_seq = CU->shape[CU->rank - 1] - 1;
    if (NA && (NA->dtype != RAD_I32 || r2d_numel(NA) < n_seq)) return R2D_NO(RAD_E_SHAPE);

    const uint32_t st_dt = S->dtype;
    if (st_dt != RAD_F32 && st_dt != RAD_F16) return R2D_NO(RAD_E_DTYPE);
    long long st_slot = 0, st_head = 0;
    if (!r2d_state_strides(S, kRecK, SI ? 1 : n_seq, Hv, &st_slot, &st_head))
        return R2D_NO(RAD_E_STRIDE);
    /* `anchor` names six slots a sequence -- three copies of the committed state and three factor
     * blocks -- so a state with no slot dimension would have every column read and written through
     * one block, which is not that contract. */
    if (anchor && st_slot <= 0) return R2D_NO(RAD_E_SHAPE);
    /* `anchor` writes one record a token into a block of sixteen, so a step deeper than that has
     * nowhere to put them (libref's `tmax` is the same bound). The host sees only the step's
     * total, so this refuses the calls no split fits; the kernel refuses one sequence that the
     * total leaves room for but the sequence's own share does not. */
    if (anchor && T > (long long)kRecRec * n_seq) return R2D_NO(RAD_E_SHAPE);

    int sw = 1;
    long long sidx_p = 1;
    if (SI) {
        if (SI->dtype != RAD_I32 && SI->dtype != RAD_U32) return R2D_NO(RAD_E_DTYPE);
        if (SI->rank < 1 || SI->stride[SI->rank - 1] != 1) return R2D_NO(RAD_E_STRIDE);
        sw = (int)(SI->rank >= 2 ? SI->shape[SI->rank - 1] : 1);
        sidx_p = SI->rank >= 2 ? SI->stride[SI->rank - 2] : SI->stride[0];
        if (SI->rank >= 2 && SI->shape[SI->rank - 2] < n_seq) return R2D_NO(RAD_E_SHAPE);
        if (SI->rank == 1 && SI->shape[0] < n_seq) return R2D_NO(RAD_E_SHAPE);
    }
    /* `anchor` reads its six columns whatever the step's height, so it needs six of them (and no
     * table at all is a cache with no anchor to name). */
    if (anchor && (sw < 6 || !SI)) return R2D_NO(RAD_E_SHAPE);

    const float scale  = (float)rad_args_getf_or(a, "scale", 1.0);
    const float l2eps  = (float)rad_args_getf_or(a, "l2_eps", 1e-6);
    const float neps   = (float)rad_args_getf_or(a, "eps", 1e-6);
    const float spthr  = (float)rad_args_getf_or(a, "softplus_thr", 20.0);

    const long long al_s = AL ? AL->stride[AL->rank - 1] : 1;
    const long long dt_s = DT ? DT->stride[DT->rank - 1] : 1;
    const long long nw_s = NW ? NW->stride[NW->rank - 1] : 1;

    const dim3 grid((unsigned)Hv, (unsigned)n_seq);
    const dim3 blk((unsigned)kRecThr);
    const hipStream_t hs = (hipStream_t)stream;

#define R2D_REC(SDTC, STT)                                                                         \
    gdn_recurrent_kernel<SDTC><<<grid, blk, 0, hs>>>(                                              \
        (const uint16_t*)Q->data, q_hs, q_ts, (const uint16_t*)K->data, k_hs, k_ts,                \
        (const uint16_t*)V->data, v_hs, v_ts, AV->data, a_p, BV->data, b_p,                        \
        AL ? AL->data : nullptr, al_s, DT ? DT->data : nullptr, dt_s, dt_flags,                    \
        (STT*)S->data,                                                                            \
        st_slot, st_head, SI ? (const int32_t*)SI->data : nullptr, sw, sidx_p, anchor,           \
        NA ? (const int32_t*)NA->data : nullptr, (const int32_t*)CU->data,                         \
        Z ? Z->data : nullptr, z_hs, z_ts,                                                       \
        NW ? NW->data : nullptr, nw_s, (uint16_t*)O->data, o_hs, o_ts,                             \
        (int)Hg, (int)Hv, scale, l2eps, neps, spthr, dact)

    if (st_dt == RAD_F16) R2D_REC(1, _Float16);
    else                  R2D_REC(0, float);
#undef R2D_REC

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
