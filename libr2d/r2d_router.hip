/* r2d_router.hip -- the routed mixture's router as one op on RDNA2 (router_gemm_topk_scatter).
 *
 *   logits[m, e] = sum_k a[m, k] * b[e, k]    gemm_nt over the router's [n_expert, K] weight
 *   gate[m]      = sum_k a[m, k] * gate_b[k]  the same product at N = 1, when the shared arm's
 *                                             gate weight and its output are both handed
 *   then router_topk_scatter over those logits: softmax over all n_expert of them, the top_k by
 *   probability with ties to the lower expert id, renormalised when `norm`, then the stable
 *   counting sort of those ids into this rank's slice of `n_local` experts.
 *
 * Why the op matters beyond saving launches: the planner places a weight by the site of the ops
 * that read it, so while the router had no device row its arithmetic ran on the host and the
 * weight -- and every weight sharing its move unit, which is the whole layer's norms -- was
 * pinned to the container's mapping. A mapped weight is read where it lies, so a member that is
 * widened or narrowed at load cannot be served at all, and the container refuses to start. One
 * device row is the whole difference: the unit is planned into a pool, and the router runs on the
 * card instead of the CPU.
 *
 * Numerics. The logits have to be libref's BITS, not merely close, because everything after them
 * is a decision: `expert_ids`, `sorted_tok`, the offsets and the counts are integers compared
 * exactly, and a router's near-tie is not rare (a bf16 row of 256 logits over a range of tens
 * rounds to a few hundred distinct values, so exact ties happen). So the product is one lane's
 * serial chain over ascending k from 0.f -- libref's quant_dot for an unscaled bf16 pair, one
 * rounding an add, -ffp-contract=off so the compiler cannot fold a multiply-add -- and each output
 * belongs to that lane for the whole K. That is why this is not r2d_gemm_bf16's decode arm: that
 * arm splits K over eight lanes and sums the partials in a tree, which is four decimal places of
 * the same number and a different bf16 logit whenever a value sits near a rounding boundary. It is
 * that arm's tall sibling, r2d_tile64.h, whose 32 chains a lane are both the independent work a
 * stream of weight bytes needs and one output's ascending chain.
 *
 * The selection runs on the bf16 logits, as libref's does, so its ids are exact. Two places differ
 * in the last bits and neither can move an id: the softmax sum is a wave butterfly where libref
 * adds in expert order, and `expf` stands in for libref's exp-in-double-rounded-once. Both move a
 * probability by an ulp, which the bf16 weight rounds away or does not; the order the ids come in
 * is decided on the logits alone. `norm`'s renormalisation then multiplies the stored bf16, as
 * libref's does, so its one extra rounding is libref's too. A row of NaN logits is the one
 * disagreement left, and it is deliberate: a NaN never wins a comparison here, where libref's
 * selection -- whose `best_i < 0` test admits the first index it sees -- would repeat one index in
 * every round. Neither is a router output; a finite A and B cannot produce a NaN.
 *
 * Three dispatches, which is right here: the router's product and the gate's want different
 * geometries (a tile, and one column that a tile would leave 63/64 idle), the selection and the
 * sort need every logit of a row in the block that ranks it, and at the op's ceiling (M = 64,
 * K = 2048, 256 experts) the product is 33.5M MACs, so a dispatch is not what this op costs. It is
 * one op all the same: one launch sequence on the caller's stream, one resolved band, one claim in
 * the graph.
 */
#include "r2d_args.h"
#include "r2d_common.h"
#include "r2d_moe_sort.h"
#include "r2d_plugin.h"
#include "r2d_tile64.h"

namespace {

using namespace r2d_sort;

/* Rows the op serves: four 16-row groups, the decode band and a verify step at most. Above it the
 * architecture issues the unfused pair, whose sort has a three-pass arm for larger slot counts;
 * here every slot is ranked in one workgroup, so T = M * top_k <= kSmallSlots is also required. */
constexpr int kRouterRows = 64;

/* The ranking workgroup: eight waves, one row a wave in turn, the same 256 threads moe_scatter's
 * one-workgroup arm uses (the sort's barrier chain is the cost, and this is what a CU runs in one
 * go). */
constexpr int kSelectWaves   = 8;
constexpr int kSelectThreads = kSelectWaves * kWave;

/* ================================================================== the products */

/* The sixteen bytes of a bf16 row: one vector load where the geometry allows it, else four scalar
 * pairs. Callers reach it with eight elements in bounds, so nothing here is guarded; the steps that
 * can meet the end of a row go through ld16 below, which zeroes the tail. */
template <bool ALIGNED16>
__device__ __forceinline__ void ld16f(const uint16_t* __restrict__ p, uint32_t (&w)[4]) {
    if constexpr (ALIGNED16) {
        const r2d_u32x4 v = *(const __attribute__((address_space(1))) r2d_u32x4*)p;
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = ldg_u16(p + 2 * i);
            const uint32_t hi = ldg_u16(p + 2 * i + 1);
            w[i] = lo | (hi << 16);
        }
    }
}

/* The same step where the row may end inside it: zeros past K, which contributes nothing (both
 * sides of that product are zero), so a K that is not a whole number of steps needs no geometry of
 * its own. */
template <bool ALIGNED16>
__device__ __forceinline__ void ld16(const uint16_t* __restrict__ p, int k, int K,
                                     uint32_t (&w)[4]) {
    if (ALIGNED16 && k + 8 <= K) {
        ld16f<true>(p + k, w);
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = (k + 2 * i < K) ? ldg_u16(p + k + 2 * i) : 0u;
            const uint32_t hi = (k + 2 * i + 1 < K) ? ldg_u16(p + k + 2 * i + 1) : 0u;
            w[i] = lo | (hi << 16);
        }
    }
}

/* Eight products of one step, added in ascending k: the one place the gate's chain order is
 * written, so it cannot drift from the tile's. */
__device__ __forceinline__ float mac8(float acc, const uint32_t (&a)[4], const uint32_t (&b)[4]) {
    acc = acc + bf16w_lo(a[0]) * bf16w_lo(b[0]);
    acc = acc + bf16w_hi(a[0]) * bf16w_hi(b[0]);
    acc = acc + bf16w_lo(a[1]) * bf16w_lo(b[1]);
    acc = acc + bf16w_hi(a[1]) * bf16w_hi(b[1]);
    acc = acc + bf16w_lo(a[2]) * bf16w_lo(b[2]);
    acc = acc + bf16w_hi(a[2]) * bf16w_hi(b[2]);
    acc = acc + bf16w_lo(a[3]) * bf16w_lo(b[3]);
    acc = acc + bf16w_hi(a[3]) * bf16w_hi(b[3]);
    return acc;
}

/* Steps whose loads are issued before any of them is consumed. Both streams here run a serial
 * chain in k, because libref's does, so the only parallelism their loops have is between the loads:
 * at one 16-byte load a step, a loop that waits for each step before issuing the next costs latency
 * times K/8 rather than the bytes. Four steps is what a lane holds beside its accumulators, and it
 * is most of the win -- the chain is unchanged, only the loads moved earlier. */
constexpr int kPrefetch = 4;

/* The router's product has two arms, split at the height a decode step has and a verify step
 * doubles: at eight rows or fewer a lane takes one weight row and the row's tokens live in its
 * registers; above it, r2d_tile64.h's 64 x 64 tile.
 *
 * Both are libref's bits, which is the constraint that shapes them: each output is one lane's
 * serial chain over ascending k from 0.f -- libref's quant_dot for an unscaled bf16 pair, one
 * rounding an add, -ffp-contract=off so the compiler cannot fold a multiply-add -- and no lane
 * hands a partial to another. That is why neither is r2d_gemm_bf16's decode arm, which splits K
 * over eight lanes and sums the partials in a tree: four decimal places of the same number, and a
 * different bf16 logit whenever a value sits near a rounding boundary. Here that difference would
 * be a different expert.
 *
 * Which arm is why. A tile is 64 rows wide, so at one token it computes 64 rows' products and is
 * bound by them; the streaming arm's lane has one chain and nothing to hide its loads behind, which
 * costs it the memory latency and then stops scaling with the rows. Measured on the 6700 XT with
 * this op's whole launch sequence (best of four, the card is shared), at the OCR container's shape
 * of K 1280 and 64 experts: tile 103 us at M = 1 against the stream's 30, crossing over at eight
 * rows (91 against 103), where the tile then pulls away (123 against 278 at M = 64). So the decode
 * band streams and the rest tiles. */

/* The streaming arm: one lane one weight row, MT activation rows in its registers. b's row is
 * walked once, in 16-byte steps, and each of its dwords serves all MT rows, so the weight is read
 * exactly once however many tokens the step carries; a's rows are the same address for all 32
 * lanes, which is one broadcast load a step each and lives in L1. A block is one wave, because a
 * weight read by a handful of accumulators per lane wants the CUs, not the block's waves.
 *
 * MT is M rounded up (1, 2, 4, 8): the chain per lane is MT * K. The rows of the group that M does
 * not fill read the group's last row and are simply not stored, which keeps every step uniform. */
template <int MT, bool ALIGNED16>
__global__ __launch_bounds__(kWave) void router_stream_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, uint16_t* __restrict__ Y,
    int M, int N, int K, int a_ld, int b_ld, int y_ld) {
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int n = (int)blockIdx.x * kWave + lane;
    if (n >= N) return;

    const uint16_t* __restrict__ brow = B + (size_t)n * b_ld;
    const int live = M < MT ? M : MT;                /* the group is rows [0, MT) of `a` */

    float acc[MT];
#pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] = 0.0f;

    int k = 0;
    for (; k + 8 * kPrefetch <= K; k += 8 * kPrefetch) {
        uint32_t bw[kPrefetch][4];
#pragma unroll
        for (int s = 0; s < kPrefetch; ++s) ld16f<ALIGNED16>(brow + k + 8 * s, bw[s]);
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const uint16_t* __restrict__ ar = A + (size_t)(i < live ? i : live - 1) * a_ld;
            uint32_t aw[kPrefetch][4];
#pragma unroll
            for (int s = 0; s < kPrefetch; ++s) ld16f<ALIGNED16>(ar + k + 8 * s, aw[s]);
#pragma unroll
            for (int s = 0; s < kPrefetch; ++s) acc[i] = mac8(acc[i], aw[s], bw[s]);
        }
    }
    for (; k < K; k += 8) {
        uint32_t bw[4];
        ld16<ALIGNED16>(brow, k, K, bw);
#pragma unroll
        for (int i = 0; i < MT; ++i) {
            const uint16_t* __restrict__ ar = A + (size_t)(i < live ? i : live - 1) * a_ld;
            uint32_t aw[4];
            ld16<ALIGNED16>(ar, k, K, aw);
            acc[i] = mac8(acc[i], aw, bw);
        }
    }

#pragma unroll
    for (int i = 0; i < MT; ++i)
        if (i < live) Y[(size_t)i * y_ld + n] = f32_to_bf16(acc[i]);
}

/* The shared expert's gate is the one product the tile is wrong for: N = 1 leaves 63 of a tile's 64
 * columns idle. One lane one activation row instead, with the gate's single weight row read by all
 * of them, so the weight is one coalesced load a step and `a` is one stream a lane. */

/* The gate, one lane a row. */
template <bool ALIGNED16>
__global__ __launch_bounds__(kWave) void gate_gemm_kernel(
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ Wb, uint16_t* __restrict__ G,
    int M, int K, int a_ld, int g_ld) {
    const int lane = (int)threadIdx.x & (kWave - 1);
    const int m = (int)blockIdx.x * kWave + lane;
    if (m >= M) return;

    const uint16_t* __restrict__ arow = A + (size_t)m * a_ld;
    float acc = 0.0f;
    int k = 0;
    for (; k + 8 * kPrefetch <= K; k += 8 * kPrefetch) {
        uint32_t aw[kPrefetch][4], bw[kPrefetch][4];
#pragma unroll
        for (int s = 0; s < kPrefetch; ++s) ld16f<ALIGNED16>(arow + k + 8 * s, aw[s]);
#pragma unroll
        for (int s = 0; s < kPrefetch; ++s) ld16f<ALIGNED16>(Wb + k + 8 * s, bw[s]);
#pragma unroll
        for (int s = 0; s < kPrefetch; ++s) acc = mac8(acc, aw[s], bw[s]);
    }
    for (; k < K; k += 8) {
        uint32_t aw[4], bw[4];
        ld16<ALIGNED16>(arow, k, K, aw);
        ld16<ALIGNED16>(Wb, k, K, bw);
        acc = mac8(acc, aw, bw);
    }
    G[(size_t)m * g_ld] = f32_to_bf16(acc);
}

/* ================================================================== the selection */

/* One sortable u32 for (logit, expert id), so a round of the selection is an unsigned minimum with
 * no branch per candidate: the order-preserving map of the bf16 (flip the sign bit when positive,
 * invert everything when negative; monotone, -inf included) in the top half, and `~id` in the low
 * half so a lower id wins a tie. That is libref's rule exactly -- largest remaining value, ties to
 * the lower id, a value repeated at two ids taken in ascending id order -- with two cases pinned
 * down: -0.0 compares equal to +0.0 and has a different pattern, so it folds to +0.0; and a NaN,
 * which never wins a float comparison, gets key 0 so it is never selected.
 *
 * Inverting the map returns the original bf16, so the softmax input is the stored logit. */
__device__ __forceinline__ uint32_t topk_key(uint16_t raw, uint32_t e) {
    const bool nan = ((raw & 0x7F80u) == 0x7F80u) && (raw & 0x007Fu) != 0u;
    const uint16_t u = (raw == 0x8000u) ? (uint16_t)0u : raw;
    const uint16_t k = (u & 0x8000u) ? (uint16_t)~u : (uint16_t)(u | 0x8000u);
    return nan ? 0u : (((uint32_t)k << 16) | (~e & 0xFFFFu));
}
__device__ __forceinline__ uint16_t topk_key_raw(uint32_t key) {
    const uint16_t k = (uint16_t)(key >> 16);
    return (k & 0x8000u) ? (uint16_t)(k & 0x7FFFu) : (uint16_t)~k;
}

/* The wave minimum of an unsigned word, on r2d_common.h's DPP/swizzle exchanges: a minimum is
 * order-independent, so the five steps may go in any direction and the answer is the same one a
 * comparison tree gives. */
__device__ __forceinline__ uint32_t wave_min_u32(uint32_t v) {
    uint32_t o = r2d_xor_lane_u32<16>(v); v = v < o ? v : o;
    o = r2d_xor_lane_u32<8>(v);  v = v < o ? v : o;
    o = r2d_xor_lane_u32<4>(v);  v = v < o ? v : o;
    o = r2d_xor_lane_u32<2>(v);  v = v < o ? v : o;
    o = r2d_xor_lane_u32<1>(v);  v = v < o ? v : o;
    return v;
}

/* One row's selection on one wave, exactly libref's: the max over the row's logits, the softmax's
 * sum, then top_k rounds of "largest key not taken yet", then the weights. MAXOWN is how many of a
 * row's logits one lane holds (n_expert <= MAXOWN * kWave), a template parameter because they live
 * in registers.
 *
 * The trip count is MAXOWN and not a lane-derived count: a lane-derived one makes every later
 * `v[i]` a divergent register index, which gfx10 lowers to a waterfall loop, for a router that
 * ranks 512 numbers. Unrolled to the constant bound the array stays in registers; a slot past
 * n_expert holds -INFINITY and key 0, which is exact rather than approximate (fmaxf ignores -inf,
 * expf(-inf - mx) is zero, and key 0 is never chosen while a real candidate remains). Every load
 * issues before any is waited on for the same reason: a guarded load puts its round trip in an
 * exec-masked branch.
 *
 * The round is `P - key`, P the last winner minus one: for a key at or below P the difference is at
 * most P, and for a taken key it wraps past P, so the smallest difference names the largest key
 * still available. Round r parks its winner on lane r (top_k <= kWave, refused above), which is
 * where the probabilities are computed -- after the loop, from the one expression, so the bytes are
 * the same as if each had been evaluated in its round -- and `wsum` adds them in round order, as
 * libref's does. */
template <int MAXOWN>
__device__ __forceinline__ void router_row(const uint16_t* __restrict__ lg, int32_t* __restrict__ ids,
                                           uint16_t* __restrict__ w, uint32_t m, uint32_t n_expert,
                                           uint32_t top_k, uint32_t lg_ld, uint32_t id_ld,
                                           uint32_t w_ld, int norm, uint32_t lane,
                                           int32_t* __restrict__ place, uint32_t n_local,
                                           int32_t base, const Protect& prot) {
    const uint16_t* row = lg + (size_t)m * lg_ld;
    uint16_t raw[MAXOWN];
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) {
        const uint32_t e = lane + i * kWave;
        raw[i] = row[e < n_expert ? e : 0u];
    }

    float v[MAXOWN];
    uint32_t key[MAXOWN];
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) {
        const uint32_t e = lane + i * kWave;
        const bool ok = e < n_expert;
        v[i]   = ok ? bf16_to_f32(raw[i]) : -INFINITY;
        key[i] = topk_key(raw[i], e) & (0u - (uint32_t)ok);
    }

    float mx = -INFINITY;
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) mx = fmaxf(mx, v[i]);
    mx = r2d_wave_max(mx);

    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < MAXOWN; ++i) sum += expf(v[i] - mx);
    sum = r2d_wave_sum(sum);
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;

    uint32_t P = 0xFFFFFFFFu, mykey = 0u, nsel = 0;
    for (uint32_t r = 0; r < top_k; ++r) {
        uint32_t d = 0xFFFFFFFFu;
#pragma unroll
        for (uint32_t i = 0; i < MAXOWN; ++i) {
            const uint32_t t = P - key[i];
            d = d < t ? d : t;
        }
        const uint32_t best = P - wave_min_u32(d);
        if ((best & 0xFFFFu) == 0u) break;      /* fewer live candidates than top_k: nothing left */
        if (lane == r) mykey = best;
        P = best - 1u;
        ++nsel;
    }

    const float    p  = expf(bf16_to_f32(topk_key_raw(mykey)) - mx) * inv;
    const uint16_t pb = f32_to_bf16(p);
    float wsum = 0.0f;
    for (uint32_t r = 0; r < nsel; ++r) wsum += __shfl(p, (int)r, kWave);
    if (lane < nsel) {
        ids[(size_t)m * id_ld + lane] = (int32_t)(~mykey & 0xFFFFu);
        w[(size_t)m * w_ld + lane] =
            (norm && wsum > 0.0f) ? f32_to_bf16(bf16_to_f32(pb) * (1.0f / wsum)) : pb;
    }
    /* The slot the sort takes: an id outside this rank's slice is dropped (-1), and so is a slot
     * the row could not fill. */
    if (lane < top_k) {
        const int32_t e  = (int32_t)(~mykey & 0xFFFFu) - base;
        const bool    ok = lane < nsel && e >= 0 && e < (int32_t)n_local;
        place[(size_t)m * top_k + lane] = ok ? place_of(e, (int32_t)n_local, prot) : -1;
    }
}

/* The selection's LDS: its slot list -- the places, which is what the sort reads -- and the sort's
 * own tables. The rows write their slots before the sort's first barrier, so nothing but LDS is
 * ordered here and no launch is needed between the two halves of the op. */
struct RouterLds {
    int32_t place[kSmallSlots];
    SortTables<kSmallSlots> t;
};

/* A row a wave, in turn, then the shared sort over what the rows left. */
template <int MAXOWN>
__global__ __launch_bounds__(kSelectThreads) void router_select_sort_kernel(
    const uint16_t* __restrict__ lg, int32_t* __restrict__ ids, uint16_t* __restrict__ w,
    int32_t* __restrict__ sorted, int32_t* __restrict__ off, int32_t* __restrict__ cnt,
    uint32_t M, uint32_t n_expert, uint32_t n_local, uint32_t top_k, uint32_t lg_ld, uint32_t id_ld,
    uint32_t w_ld, int norm, int32_t base, Protect prot) {
    __shared__ RouterLds sl;
    const uint32_t wave = threadIdx.x / kWave, lane = threadIdx.x % kWave;
    for (uint32_t m = wave; m < M; m += kSelectWaves)
        router_row<MAXOWN>(lg, ids, w, m, n_expert, top_k, lg_ld, id_ld, w_ld, norm, lane,
                           sl.place, n_local, base, prot);

    auto slot = [&](int32_t i) -> int32_t { return sl.place[i]; };
    scatter_small_sort<kSmallSlots, kSelectThreads>(sorted, off, cnt, (int32_t)(M * top_k),
                                                    (int32_t)n_local, sl.t, slot);
}

}  /* namespace */

/* Operands: a, b, gate_b? -> logits, expert_ids, expert_w, sorted_tok, expert_offset, expert_count,
 * gate?. `gate_b` and `gate` come together or not at all, as in libref: neither the shared arm's
 * weight without its output nor the reverse is a launch. */
extern "C" int r2d_rad_router_gemm_topk_scatter(const RadArgs* a, RadStream stream) {
    if (!a) return R2D_NO(RAD_E_INVAL);
    const char* dt = r2d_gets(a, "dtype");
    if (dt && std::strcmp(dt, "bf16") != 0) return R2D_NO(RAD_E_DTYPE);

    const RadTensor* A    = r2d_opt(a, 0);
    const RadTensor* B    = r2d_opt(a, 1);
    const RadTensor* Bg   = r2d_opt(a, 2);
    const RadTensor* LG   = r2d_opt(a, 3);
    const RadTensor* ids  = r2d_opt(a, 4);
    const RadTensor* W    = r2d_opt(a, 5);
    const RadTensor* srt  = r2d_opt(a, 6);
    const RadTensor* off  = r2d_opt(a, 7);
    const RadTensor* cnt  = r2d_opt(a, 8);
    const RadTensor* gate = r2d_opt(a, 9);
    /* Not a prefix: `gate_b` sits between the router's weight and the outputs, and it and `gate`
     * are null slots in the gate-absent form. */
    if (!A || !B || !LG || !ids || !W || !srt || !off || !cnt) return R2D_NO(RAD_E_INVAL);
    if ((Bg != nullptr) != (gate != nullptr)) return R2D_NO(RAD_E_INVAL);
    if (!r2d_is_bf16(A) || !r2d_is_bf16(B) || !r2d_is_bf16(LG) || !r2d_is_bf16(W))
        return R2D_NO(RAD_E_DTYPE);
    if (Bg && (!r2d_is_bf16(Bg) || !r2d_is_bf16(gate))) return R2D_NO(RAD_E_DTYPE);
    if (ids->dtype != RAD_I32 || srt->dtype != RAD_I32 || off->dtype != RAD_I32 ||
        cnt->dtype != RAD_I32) return R2D_NO(RAD_E_DTYPE);

    const long long ne   = r2d_geti_or(a, "n_expert", 0);
    const long long nl   = r2d_geti_or(a, "n_local", ne);
    const long long topk = r2d_geti_or(a, "top_k", 0);
    const long long K    = r2d_geti_or(a, "K", 0);
    const long long norm = r2d_geti_or(a, "norm", 0);
    /* n_expert is bounded by the sort's LDS tables, top_k by the wave a row's winners park on. */
    if (ne <= 0 || ne > kMaxExpert) return R2D_NO(RAD_E_SHAPE);
    if (topk <= 0 || topk > ne || topk > kWave) return R2D_NO(RAD_E_SHAPE);
    if (nl <= 0 || nl > ne) return R2D_NO(RAD_E_SHAPE);
    if (K <= 0 || K > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);

    /* The products' operands. A row pitch, not contiguity, because a slice of a fused projection is
     * the same bytes at a wider step. */
    long long arows = 0, brows = 0, lgrows = 0;
    const long long a_ld  = r2d_rows_pitch(A, K, &arows);
    const long long b_ld  = r2d_rows_pitch(B, K, &brows);
    const long long lg_ld = r2d_rows_pitch(LG, ne, &lgrows);
    if (a_ld < K || b_ld < K || lg_ld < ne) return R2D_NO(RAD_E_STRIDE);
    if (brows < ne) return R2D_NO(RAD_E_SHAPE);
    /* The logits are the op's own output and the one the reference reads a token a row: one row a
     * token and no padding. */
    const long long M = lgrows;
    if (M <= 0 || M > kRouterRows || arows < M) return R2D_NO(RAD_E_SHAPE);
    if (Bg && r2d_numel(Bg) < K) return R2D_NO(RAD_E_SHAPE);

    long long irows = 0, wrows = 0;
    const long long id_ld = r2d_rows_pitch(ids, topk, &irows);
    const long long w_ld  = r2d_rows_pitch(W, topk, &wrows);
    if (id_ld < topk || w_ld < topk) return R2D_NO(RAD_E_STRIDE);
    if (irows < M || wrows < M) return R2D_NO(RAD_E_SHAPE);

    const long long T = M * topk;
    if (T > kSmallSlots) return R2D_NO(RAD_E_SHAPE);
    if (!rad_tensor_is_contiguous(srt) || !rad_tensor_is_contiguous(off) ||
        !rad_tensor_is_contiguous(cnt)) return R2D_NO(RAD_E_STRIDE);
    if (r2d_numel(srt) < T) return R2D_NO(RAD_E_SHAPE);
    if (r2d_numel(off) < nl + 1 || r2d_numel(cnt) < nl) return R2D_NO(RAD_E_SHAPE);

    long long grows = 0;
    const long long g_ld = gate ? r2d_rows_pitch(gate, 1, &grows) : 1;
    if (gate && (g_ld < 1 || grows < M)) return R2D_NO(RAD_E_SHAPE);

    /* This rank's first expert, subtracted from every routed id so the sort runs over local
     * indices, and the protected experts that sort last. 0 and none without expert parallelism. */
    const long long base = r2d_geti_or(a, "expert_base", 0);
    if (base < 0 || base > 0x7fffffffLL) return R2D_NO(RAD_E_SHAPE);
    Protect prot{};
    const int prc = protect_of(a, nl, &prot);
    if (prc != RAD_OK) return prc;

    const bool a_al  = r2d_aligned(r2d_p(A), 16) && (a_ld % 8) == 0;
    const bool b_al  = a_al && r2d_aligned(r2d_p(B), 16) && (b_ld % 8) == 0;
    const bool bg_al = a_al && Bg && r2d_aligned(r2d_p(Bg), 16);

    const hipStream_t st = (hipStream_t)stream;
    const uint16_t* Ap  = (const uint16_t*)r2d_p(A);
    const uint16_t* Bp  = (const uint16_t*)r2d_p(B);
    uint16_t*       LGp = (uint16_t*)r2d_wp(LG);

    /* ---- the router's product: the streaming arm for a decode step's height, the tile above. */
#define R2D_RG(MTV)                                                                              \
    do {                                                                                         \
        const dim3 grid((unsigned)((ne + kWave - 1) / kWave));                                    \
        if (b_al) {                                                                              \
            router_stream_kernel<MTV, true><<<grid, dim3(kWave), 0, st>>>(                        \
                Ap, Bp, LGp, (int)M, (int)ne, (int)K, (int)a_ld, (int)b_ld, (int)lg_ld);          \
        } else {                                                                                 \
            router_stream_kernel<MTV, false><<<grid, dim3(kWave), 0, st>>>(                       \
                Ap, Bp, LGp, (int)M, (int)ne, (int)K, (int)a_ld, (int)b_ld, (int)lg_ld);          \
        }                                                                                        \
    } while (0)
    if (M <= 8) {
        if (M <= 1)      R2D_RG(1);
        else if (M <= 2) R2D_RG(2);
        else if (M <= 4) R2D_RG(4);
        else             R2D_RG(8);
    } else {
        const dim3 grid((unsigned)((ne + r2d::kTileTN - 1) / r2d::kTileTN),
                        (unsigned)((M + r2d::kTileTM - 1) / r2d::kTileTM));
        const dim3 block((unsigned)r2d::kTileThreads);
        if (b_al) {
            r2d::tile64_kernel<true, r2d::StorePlain><<<grid, block, 0, st>>>(
                Ap, Bp, LGp, (int)M, (int)ne, (int)K, (int)a_ld, (int)b_ld, (int)lg_ld,
                r2d::StorePlain{});
        } else {
            r2d::tile64_kernel<false, r2d::StorePlain><<<grid, block, 0, st>>>(
                Ap, Bp, LGp, (int)M, (int)ne, (int)K, (int)a_ld, (int)b_ld, (int)lg_ld,
                r2d::StorePlain{});
        }
    }
#undef R2D_RG

    /* ---- the shared expert's gate, beside it and over the same `a`. */
    if (gate) {
        const dim3 grid((unsigned)((M + kWave - 1) / kWave));
        const uint16_t* Bgp = (const uint16_t*)r2d_p(Bg);
        uint16_t*       Gp  = (uint16_t*)r2d_wp(gate);
        if (bg_al) {
            gate_gemm_kernel<true><<<grid, dim3(kWave), 0, st>>>(Ap, Bgp, Gp, (int)M, (int)K,
                                                                 (int)a_ld, (int)g_ld);
        } else {
            gate_gemm_kernel<false><<<grid, dim3(kWave), 0, st>>>(Ap, Bgp, Gp, (int)M, (int)K,
                                                                  (int)a_ld, (int)g_ld);
        }
    }

    /* ---- the selection and the sort, one workgroup over the logits the first launch wrote. */
    int32_t*  idp = (int32_t*)r2d_wp(ids);
    uint16_t* wp  = (uint16_t*)r2d_wp(W);
    int32_t*  sp  = (int32_t*)r2d_wp(srt);
    int32_t*  op  = (int32_t*)r2d_wp(off);
    int32_t*  cp  = (int32_t*)r2d_wp(cnt);

#define R2D_RS(OWN)                                                                              \
    router_select_sort_kernel<OWN><<<1, kSelectThreads, 0, st>>>(                                 \
        LGp, idp, wp, sp, op, cp, (uint32_t)M, (uint32_t)ne, (uint32_t)nl, (uint32_t)topk,         \
        (uint32_t)lg_ld, (uint32_t)id_ld, (uint32_t)w_ld, (int)norm, (int32_t)base, prot)
    if (ne <= kWave * 2)      R2D_RS(2);
    else if (ne <= kWave * 4) R2D_RS(4);
    else if (ne <= kWave * 8) R2D_RS(8);
    else                      R2D_RS(16);
#undef R2D_RS

    return hipGetLastError() == hipSuccess ? RAD_OK : R2D_NO(RAD_E_DEVICE);
}
