/* Drives windowed attn_paged entry points (r4d_attn_paged_window.hip or
 * halo_attn_paged_window.hip) through the SIMT emulator and checks every output element against a
 * port of libref's ref_attn_paged (same mask predicates, f64 accumulation). On libr4d, the
 * attn_paged_sink and attn_paged_ahead entries too. */
#include "emu_backend.h"
#include "attn_test_harness.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using attn_test::Case;
using attn_test::Fn;
using attn_test::KvFmt;

static std::mt19937 rng(1234);

#if defined(RAD_EMU_BACKEND_HALO)
static constexpr KvFmt kQuantFmt = KvFmt::FP8;
#  define QTAG "fp8"
static Fn pick(int hd, int gqa, KvFmt kv, bool /*ahead*/) {
    const bool fp8 = kv == KvFmt::FP8;
#define P(H, G) if (hd == H && gqa == G) return fp8 ? halo_rad_attn_window_h##H##_gqa##G##_fp8 : halo_rad_attn_window_h##H##_gqa##G##_bf16;
    P(128, 1) P(128, 4) P(256, 1) P(256, 2) P(256, 4) P(256, 8) P(512, 1) P(512, 2) P(512, 4) P(512, 8)
#undef P
    return nullptr;
}
static Fn pick_sink(int, int, KvFmt) { return nullptr; }
#else
static constexpr KvFmt kQuantFmt = KvFmt::I8;
#  define QTAG "i8"
static Fn pick(int hd, int gqa, KvFmt kv, bool ahead) {
    const bool i8 = kv == KvFmt::I8;
    if (ahead) {
#define A(G) if (hd == 256 && gqa == G) return i8 ? r4d_rad_attn_window_ahead_h256_gqa##G##_i8 : r4d_rad_attn_window_ahead_h256_gqa##G##_bf16;
        A(1) A(2) A(4) A(8)
#undef A
        return nullptr;
    }
#define P(H, G) if (hd == H && gqa == G) return i8 ? r4d_rad_attn_window_h##H##_gqa##G##_i8 : r4d_rad_attn_window_h##H##_gqa##G##_bf16;
    P(128, 1) P(128, 4) P(256, 1) P(256, 2) P(256, 4) P(256, 8) P(512, 1) P(512, 2) P(512, 4) P(512, 8)
    P(512, 16)
#undef P
    return nullptr;
}
static Fn pick_sink(int hd, int gqa, KvFmt kv) {
    const bool i8 = kv == KvFmt::I8;
    if (hd == 64 && gqa == 8)
        return i8 ? r4d_rad_attn_window_sink_h64_gqa8_i8 : r4d_rad_attn_window_sink_h64_gqa8_bf16;
    if (hd == 128 && gqa == 8)
        return i8 ? r4d_rad_attn_window_sink_h128_gqa8_i8 : r4d_rad_attn_window_sink_h128_gqa8_bf16;
    if (hd == 128 && gqa == 16)
        return i8 ? r4d_rad_attn_window_sink_h128_gqa16_i8 : r4d_rad_attn_window_sink_h128_gqa16_bf16;
    return nullptr;
}
#endif

static int run_case(const Case& c) {
#if !defined(RAD_EMU_BACKEND_HALO)
    if (c.entry == 1) return attn_test::run(c, r4d_rad_attn_prefill_h256_gqa1_bf16, rng);
#endif
    Fn fn = c.sink ? pick_sink(c.hd, c.gqa, c.kv_fmt) : pick(c.hd, c.gqa, c.kv_fmt, c.ahead);
    return attn_test::run(c, fn, rng);
}

#if !defined(RAD_EMU_BACKEND_HALO)
#include "r4d.h"
static float nrm() {
    static std::normal_distribution<float> d(0.f, 1.f);
    return d(rng);
}
using emu_test::tens;
extern "C" int r4d_attn_prefill_h256_gqa1_partial(const R4DArgs* a, hipStream_t s);
extern "C" int r4d_attn_prefill_h256_gqa1_partial_merge(const R4DArgs* a, const float* block,
                                                       hipStream_t s);
extern "C" int r4d_attn_prefill_h256_gqa1_combine(const R4DArgs* a, hipStream_t s);

/* The two-partial merge (r4d_prefill_partial_merge): the running state plus one block partial.
 * Both tables are seeded with known values - row 0 the ordinary case, row 1 an empty running
 * state (the zero weight cut), row 2 an empty block (the same cut), row 3 both empty - and the
 * merged O/m/l is checked against an f64 (O, m, l) combine. The O/m/l partial is the unnormalised
 * form the O_PSPLIT store writes, so the merge leaves it a partial: the final combine applies the
 * bf16 normalise, not this kernel. */
static int run_merge_case() {
    constexpr int HD = 256, ROWS = 4;
    const size_t m_off = (size_t)ROWS * HD, l_off = m_off + ROWS;
    const size_t nbytes = (size_t)ROWS * (HD + 2) * 4;
    std::vector<char> run(nbytes, 0), blk(nbytes, 0);
    float* o_run = (float*)run.data();
    float* m_run = (float*)run.data() + m_off;
    float* l_run = (float*)run.data() + l_off;
    float* o_blk = (float*)blk.data();
    float* m_blk = (float*)blk.data() + m_off;
    float* l_blk = (float*)blk.data() + l_off;
    float m0[ROWS], m1[ROWS], l0[ROWS], l1[ROWS];
    for (int r = 0; r < ROWS; ++r) {
        for (int d = 0; d < HD; ++d) {
            o_run[(size_t)r * HD + d] = 0.02f * (float)((d * 3 + r) % 11) - 0.05f;
            o_blk[(size_t)r * HD + d] = 0.03f * (float)((d * 5 + r) % 7) - 0.06f;
        }
        m0[r] = 1.5f + 0.25f * r;
        m1[r] = 2.0f + 0.25f * r;
        l0[r] = 2.5f + 0.5f * r;
        l1[r] = 1.25f + 0.5f * r;
    }
    m0[1] = -3.0e38f; l0[1] = 0.0f;      /* the empty running state */
    m1[2] = -3.0e38f; l1[2] = 0.0f;      /* the empty block */
    m0[3] = -3.0e38f; m1[3] = -3.0e38f;  /* both empty */
    l0[3] = 0.0f; l1[3] = 0.0f;
    std::vector<float> o_run_seed(ROWS * HD), o_blk_seed(ROWS * HD);
    for (int i = 0; i < ROWS * HD; ++i) { o_run_seed[i] = o_run[i]; o_blk_seed[i] = o_blk[i]; }
    for (int r = 0; r < ROWS; ++r) { m_run[r] = m0[r]; m_blk[r] = m1[r]; l_run[r] = l0[r]; l_blk[r] = l1[r]; }
    R4DArgs a{};
    a.head_dim = HD; a.block_size = 16; a.q_heads = 1; a.kv_heads = 1;
    a.num_seqs = 1; a.q_len = ROWS; a.total_q = ROWS; a.causal = 0;
    a.splits = 1; a.scratch = run.data();
    const int rc = r4d_attn_prefill_h256_gqa1_partial_merge(&a, (const float*)blk.data(), nullptr);
    if (rc != 0) { std::printf("two-partial merge: launch returned %d\n", rc); return 1; }
    int bad = 0;
    for (int r = 0; r < ROWS; ++r) {
        const double mg = std::max((double)m0[r], (double)m1[r]);
        const double w0 = m0[r] <= -3.0e38f ? 0.0 : std::exp2(m0[r] - mg);
        const double w1 = m1[r] <= -3.0e38f ? 0.0 : std::exp2(m1[r] - mg);
        const double ref_l = w0 * l0[r] + w1 * l1[r];
        auto tol = [](double ref) { return 0.002 + 0.008 * std::fabs(ref); };
        for (int d = 0; d < HD; ++d) {
            const double ref = w0 * o_run_seed[(size_t)r * HD + d] + w1 * o_blk_seed[(size_t)r * HD + d];
            if (std::fabs((double)o_run[(size_t)r * HD + d] - ref) > tol(ref)) ++bad;
        }
        if (std::fabs((double)((const float*)run.data() + m_off)[r] - mg) > 0.001) ++bad;
        if (std::fabs((double)((const float*)run.data() + l_off)[r] - ref_l) > tol(ref_l)) ++bad;
    }
    std::printf("%-44s two-partial merge %s\n", "two-partial merge (f64 combine)",
                bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}

/* One history segment of the decompressed chain: its keys as a paged cache, identity table. */
struct ChainSeg {
    int ctx, nblk;
    std::vector<uint16_t> kv;
    std::vector<float> kvf;
    std::vector<int> bt, su;
};
static ChainSeg make_seg(int ctx, int qh) {
    constexpr int HD = 256, BS = 16;
    const size_t slot = 2 * HD;
    ChainSeg s{};
    s.ctx = ctx;
    s.nblk = (ctx + BS - 1) / BS;
    s.kv.resize((size_t)s.nblk * (size_t)qh * BS * slot);
    s.kvf.resize(s.kv.size());
    for (size_t i = 0; i < s.kv.size(); ++i) {
        s.kv[i] = rad_f32_to_bf16(nrm());
        s.kvf[i] = rad_bf16_to_f32(s.kv[i]);
    }
    s.bt.resize(s.nblk);
    for (int b = 0; b < s.nblk; ++b) s.bt[b] = b;
    s.su = {ctx};
    return s;
}

/* The decompressed chain end to end (the note's 1.5): the causal chunk launch seeds the running
 * state, two non-causal history-block launches merge into it one at a time, and the final
 * combine normalises to bf16. Checked against one f64 softmax over all three segments: each row
 * sees its own chunk keys causally and every history key. At one head the cache is a flat
 * [blk][token] row; at four heads it is [blk][head], the selftest check's layout. */
static int run_chain_case(int qh) {
    constexpr int HD = 256, ROWS = 256;
    constexpr int CTX_A = ROWS;    /* the chunk: one key a row, the causal form */
    constexpr int CTX_B = 256;     /* history block 1, non-causal */
    constexpr int CTX_C = 128;     /* history block 2, non-causal */
    const size_t slot = 2 * HD;
    const double scale = 1.0 / std::sqrt((double)HD) * 1.3;
    ChainSeg A = make_seg(CTX_A, qh), B = make_seg(CTX_B, qh), C = make_seg(CTX_C, qh);
    std::vector<uint16_t> qb((size_t)ROWS * qh * HD);
    std::vector<float> qf(qb.size());
    for (size_t i = 0; i < qb.size(); ++i) {
        qb[i] = rad_f32_to_bf16(nrm());
        qf[i] = rad_bf16_to_f32(qb[i]);
    }
    auto args_for = [&](const ChainSeg& s, void* scratch, void* out, int causal) {
        R4DArgs a{};
        a.q = qb.data();
        a.kv = s.kv.data();
        a.block_table = s.bt.data();
        a.seqused_k = s.su.data();
        a.out = out;
        a.scratch = scratch;
        a.num_seqs = 1;
        a.q_len = ROWS;
        a.total_q = ROWS;
        a.q_heads = qh;
        a.kv_heads = qh;
        a.head_dim = HD;
        a.block_size = 16;
        a.max_blocks = s.nblk;
        a.kv_block_stride = (long)qh * 16 * slot; /* the cache is [blk][head] */
        a.kv_head_stride = 16 * slot;
        a.scale = (float)scale;
        a.splits = 1;
        a.max_ctx = s.ctx;
        a.causal = causal;
        return a;
    };
    const size_t tbl = (size_t)ROWS * qh * (HD + 2);
    std::vector<float> run(tbl), blk(tbl), dummy(tbl);
    std::fill(run.begin(), run.end(), 0.0f);
    std::vector<uint16_t> out((size_t)ROWS * qh * HD, 0xffff);
    R4DArgs a_run = args_for(A, run.data(), dummy.data(), 1);
    R4DArgs a_blk_b = args_for(B, blk.data(), dummy.data(), 0);
    R4DArgs a_blk_c = args_for(C, blk.data(), dummy.data(), 0);
    R4DArgs a_out = args_for(A, run.data(), out.data(), 1);
    const int rc1 = r4d_attn_prefill_h256_gqa1_partial(&a_run, nullptr);
    const int rc2 = r4d_attn_prefill_h256_gqa1_partial(&a_blk_b, nullptr);
    const int rc3 = r4d_attn_prefill_h256_gqa1_partial_merge(&a_run, blk.data(), nullptr);
    const int rc4 = r4d_attn_prefill_h256_gqa1_partial(&a_blk_c, nullptr);
    const int rc5 = r4d_attn_prefill_h256_gqa1_partial_merge(&a_run, blk.data(), nullptr);
    const int rc6 = r4d_attn_prefill_h256_gqa1_combine(&a_out, nullptr);
    if (rc1 || rc2 || rc3 || rc4 || rc5 || rc6) {
        std::printf("three-segment chain qh%d: launch returned %d %d %d %d %d %d\n", qh,
                    rc1, rc2, rc3, rc4, rc5, rc6);
        return 1;
    }
    double max_err = 0, max_ref = 0, se = 0, sr = 0;
    long bad = 0, nan_out = 0;
    for (int i = 0; i < ROWS; ++i)
        for (int h = 0; h < qh; ++h) {
            struct Item { double s; const float* v; };
            std::vector<Item> items;
            double mx = -INFINITY;
            auto add = [&](const ChainSeg& s, int j) {
                const size_t kb = (((size_t)(j / 16) * qh + (size_t)h) * 16 + (size_t)(j % 16)) * slot;
                double dot = 0;
                for (int d = 0; d < HD; ++d)
                    dot += (double)qf[((size_t)i * qh + (size_t)h) * HD + d] * s.kvf[kb + d];
                items.push_back({dot * scale, s.kvf.data() + kb + HD});
                mx = std::max(mx, dot * scale);
            };
            for (int j = 0; j <= i; ++j) add(A, j);          /* the chunk, causal */
            for (int j = 0; j < CTX_B; ++j) add(B, j);       /* history block 1, all of it */
            for (int j = 0; j < CTX_C; ++j) add(C, j);       /* history block 2, all of it */
            double sum = 0;
            std::vector<double> acc(HD, 0.0);
            for (const Item& it : items) {
                const double w = std::exp(it.s - mx);
                sum += w;
                for (int d = 0; d < HD; ++d) acc[d] += w * it.v[d];
            }
            for (int d = 0; d < HD; ++d) {
                const double ref = sum > 0 ? acc[d] / sum : 0.0;
                const float got = rad_bf16_to_f32(out[((size_t)i * qh + (size_t)h) * HD + d]);
                if (std::isnan(got)) { ++nan_out; continue; }
                const double e = std::fabs(got - ref);
                max_err = std::max(max_err, e);
                max_ref = std::max(max_ref, std::fabs(ref));
                se += e * e;
                sr += ref * ref;
                if (e > 1e-2 * std::max(1.0, std::fabs(ref)) + 4e-3 * std::fabs(ref)) ++bad;
            }
        }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    const bool ok = bad == 0 && nan_out == 0 && rel < 5e-3;
    std::printf("%-44s rows %4d x qh%2d rel_l2 %.2e  max_abs %.2e  bad %ld  nan %ld  %s\n",
                "three-segment chain (f64 softmax)", ROWS, qh, rel, max_err, bad, nan_out,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/* The decompressed chain with two sequences of different lengths (the multi-sequence path):
 * each sequence's rows (cu_seqlens) sit in its own block-table row and its own key region, the
 * chunk launch is causal within a sequence, the two history launches non-causal per sequence,
 * and the combine reads every row. Sequence 0 ends before the last block: its extent there is 0,
 * the launch stores the empty partial (O = 0, m = -3e38, l = 0), and the merge keeps its
 * running state. Checked against one f64 softmax per row over its own sequence's segments.
 * Each launch takes its own table (key position to its segment's blocks). */
static int run_chain_ragged(int qh) {
    constexpr int HD = 256, BS = 16;
    constexpr int R0 = 128, R1 = 160;  /* the two chunks */
    constexpr int CB0 = 256, CB1 = 192;  /* history block 1, per sequence */
    constexpr int CC0 = 0, CC1 = 64;     /* history block 2: sequence 0 ends before it */
    constexpr int RQ = R0 + R1;
    const size_t slot = 2 * HD;
    const double scale = 1.0 / std::sqrt((double)HD) * 1.3;
    const int cu[3] = {0, R0, RQ};
    const int ctx[2][3] = {{R0, CB0, CC0}, {R1, CB1, CC1}};
    const int nblk[2][3] = {{R0 / BS, CB0 / BS, CC0 / BS}, {R1 / BS, CB1 / BS, CC1 / BS}};
    const int tot0 = nblk[0][0] + nblk[0][1] + nblk[0][2];
    /* The segments' keys, sequence first, each sequence's own block region. */
    const int base[2][3] = {{0, nblk[0][0], nblk[0][0] + nblk[0][1]},
                            {tot0, tot0 + nblk[1][0], tot0 + nblk[1][0] + nblk[1][1]}};
    const int total_blk = tot0 + nblk[1][0] + nblk[1][1] + nblk[1][2];
    const int nblk_max = total_blk;
    std::vector<uint16_t> kv((size_t)total_blk * qh * BS * slot);
    std::vector<float> kvf(kv.size());
    for (size_t i = 0; i < kv.size(); ++i) {
        kv[i] = rad_f32_to_bf16(nrm());
        kvf[i] = rad_bf16_to_f32(kv[i]);
    }
    /* Each launch takes its own table, as the chain's scratch does: the table maps the key's
     * position to the launch's own segment's blocks, the rows pitch by the total block count,
     * as the scratch's identity table does. */
    std::vector<int> bt[3];
    for (int seg = 0; seg < 3; ++seg) {
        bt[seg].assign((size_t)2 * nblk_max, -1);
        for (int s = 0; s < 2; ++s)
            for (int b = 0; b < nblk[s][seg]; ++b) bt[seg][(size_t)s * nblk_max + b] = base[s][seg] + b;
    }
    std::vector<uint16_t> qb((size_t)RQ * qh * HD);
    std::vector<float> qf(qb.size());
    for (size_t i = 0; i < qb.size(); ++i) {
        qb[i] = rad_f32_to_bf16(nrm());
        qf[i] = rad_bf16_to_f32(qb[i]);
    }
    auto args_for = [&](const int* seg_bt, const int* seg_su, void* scratch, void* out,
                        int causal, int ctx_sel) {
        R4DArgs a{};
        a.q = qb.data();
        a.kv = kv.data();
        a.block_table = seg_bt;
        a.seqused_k = seg_su;
        a.cu_q = cu;
        a.out = out;
        a.scratch = scratch;
        a.num_seqs = 2;
        a.q_len = R1;  /* the batch maximum: grid.x, a shorter sequence exits inside */
        a.total_q = RQ;
        a.q_heads = qh;
        a.kv_heads = qh;
        a.head_dim = HD;
        a.block_size = BS;
        a.max_blocks = nblk_max;
        a.kv_block_stride = (long)qh * BS * slot; /* the cache is [blk][head] */
        a.kv_head_stride = BS * slot;
        a.scale = (float)scale;
        a.splits = 1;
        a.max_ctx = std::max(ctx[0][ctx_sel], ctx[1][ctx_sel]);
        a.causal = causal;
        return a;
    };
    const size_t tbl = (size_t)RQ * qh * (HD + 2);
    std::vector<float> run(tbl), blk(tbl), dummy(tbl);
    std::fill(run.begin(), run.end(), 0.0f);
    std::vector<uint16_t> out((size_t)RQ * qh * HD, 0xffff);
    const int su_chunk[2] = {R0, R1};
    const int su_b[2] = {CB0, CB1};
    const int su_c[2] = {CC0, CC1};
    R4DArgs a_run  = args_for(bt[0].data(), su_chunk, run.data(), dummy.data(), 1, 0);
    R4DArgs a_blk_b = args_for(bt[1].data(), su_b, blk.data(), dummy.data(), 0, 1);
    R4DArgs a_blk_c = args_for(bt[2].data(), su_c, blk.data(), dummy.data(), 0, 2);
    R4DArgs a_out  = args_for(bt[0].data(), su_chunk, run.data(), out.data(), 1, 0);
    const int rc1 = r4d_attn_prefill_h256_gqa1_partial(&a_run, nullptr);
    const int rc2 = r4d_attn_prefill_h256_gqa1_partial(&a_blk_b, nullptr);
    const int rc3 = r4d_attn_prefill_h256_gqa1_partial_merge(&a_run, blk.data(), nullptr);
    const int rc4 = r4d_attn_prefill_h256_gqa1_partial(&a_blk_c, nullptr);
    const int rc5 = r4d_attn_prefill_h256_gqa1_partial_merge(&a_run, blk.data(), nullptr);
    const int rc6 = r4d_attn_prefill_h256_gqa1_combine(&a_out, nullptr);
    if (rc1 || rc2 || rc3 || rc4 || rc5 || rc6) {
        std::printf("ragged two-sequence chain qh%d: launch returned %d %d %d %d %d %d\n", qh,
                    rc1, rc2, rc3, rc4, rc5, rc6);
        return 1;
    }
    double max_err = 0, max_ref = 0, se = 0, sr = 0;
    long bad = 0, nan_out = 0;
    for (int g = 0; g < RQ; ++g)
        for (int h = 0; h < qh; ++h) {
            const int s = g < R0 ? 0 : 1, i = g - cu[s];
            struct Item { double s; const float* v; };
            std::vector<Item> items;
            double mx = -INFINITY;
            auto add = [&](int seg, int j) {
                const int k = base[s][seg] * qh * BS * slot + (j / BS) * qh * BS * slot + h * BS * slot
                              + (j % BS) * slot;
                double dot = 0;
                for (int d = 0; d < HD; ++d)
                    dot += (double)qf[((size_t)g * qh + (size_t)h) * HD + d] * kvf[k + d];
                items.push_back({dot * scale, kvf.data() + k + HD});
                mx = std::max(mx, dot * scale);
            };
            for (int j = 0; j <= i; ++j) add(0, j);          /* the chunk, causal, own sequence */
            for (int j = 0; j < ctx[s][1]; ++j) add(1, j);    /* history block 1 */
            for (int j = 0; j < ctx[s][2]; ++j) add(2, j);    /* history block 2 */
            double sum = 0;
            std::vector<double> acc(HD, 0.0);
            for (const Item& it : items) {
                const double w = std::exp(it.s - mx);
                sum += w;
                for (int d = 0; d < HD; ++d) acc[d] += w * it.v[d];
            }
            for (int d = 0; d < HD; ++d) {
                const double ref = sum > 0 ? acc[d] / sum : 0.0;
                const float got = rad_bf16_to_f32(out[((size_t)g * qh + (size_t)h) * HD + d]);
                if (std::isnan(got)) { ++nan_out; continue; }
                const double e = std::fabs(got - ref);
                max_err = std::max(max_err, e);
                max_ref = std::max(max_ref, std::fabs(ref));
                se += e * e;
                sr += ref * ref;
                if (e > 1e-2 * std::max(1.0, std::fabs(ref)) + 4e-3 * std::fabs(ref)) ++bad;
            }
        }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    const bool ok = bad == 0 && nan_out == 0 && rel < 5e-3;
    std::printf("%-44s rows %4d x qh%2d rel_l2 %.2e  max_abs %.2e  bad %ld  nan %ld  %s\n",
                "ragged two-sequence chain (f64 softmax)", RQ, qh, rel, max_err, bad, nan_out,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/* Exercises the RadArgs entry points (r4d_rad_attn_partial, r4d_rad_attn_partial_merge,
 * r4d_rad_attn_combine) with Ling's 1/sqrt(192) scale over 256-padded queries and a two-sequence
 * ragged batch, checking against an f64 softmax reference. */
static int run_rad_chain_case(int qh) {
    constexpr int HD = 256, BS = 16, slot = 2 * HD;
    constexpr int R0 = 32, R1 = 48, RQ = R0 + R1;
    constexpr int H0 = 32, H1 = 64;
    const int nblk_slot = 4;
    const int total_blks = 2 * nblk_slot;
    const double scale = 1.0 / std::sqrt(192.0);
    std::mt19937 rng(0x52414443u + (unsigned)qh);
    auto nrm = [&] { return std::normal_distribution<float>(0.0f, 0.3f)(rng); };

    std::vector<uint16_t> qb((size_t)RQ * qh * HD, 0);
    std::vector<float> qf(qb.size(), 0.0f);
    for (int r = 0; r < RQ; ++r)
        for (int h = 0; h < qh; ++h)
            for (int d = 0; d < 192; ++d) {
                const size_t idx = ((size_t)r * qh + (size_t)h) * HD + d;
                qb[idx] = rad_f32_to_bf16(nrm());
                qf[idx] = rad_bf16_to_f32(qb[idx]);
            }

    auto fill_kv = [&](std::vector<uint16_t>& kv, std::vector<float>& kvf) {
        kv.assign((size_t)total_blks * qh * BS * slot, 0);
        kvf.assign(kv.size(), 0.0f);
        for (int p = 0; p < total_blks; ++p)
            for (int h = 0; h < qh; ++h)
                for (int t = 0; t < BS; ++t) {
                    const size_t base = (((size_t)p * qh + (size_t)h) * BS + t) * slot;
                    for (int d = 0; d < 192; ++d) {
                        kv[base + d] = rad_f32_to_bf16(nrm());
                        kvf[base + d] = rad_bf16_to_f32(kv[base + d]);
                    }
                    for (int d = 0; d < 128; ++d) {
                        kv[base + HD + d] = rad_f32_to_bf16(nrm());
                        kvf[base + HD + d] = rad_bf16_to_f32(kv[base + HD + d]);
                    }
                }
    };
    std::vector<uint16_t> kv_c, kv_h;
    std::vector<float> kvf_c, kvf_h;
    fill_kv(kv_c, kvf_c);
    fill_kv(kv_h, kvf_h);

    /* Identity page table with -1 past each slot's pages (matching pages_fill). */
    std::vector<int> pages((size_t)2 * total_blks, -1);
    for (int s = 0; s < 2; ++s)
        for (int p = 0; p < nblk_slot; ++p) pages[(size_t)s * total_blks + p] = s * nblk_slot + p;
    const int cu[3] = {0, R0, RQ};
    const int su_c[2] = {R0, R1};
    const int su_h[2] = {H0, H1};
    const size_t tbl = (size_t)RQ * qh * (HD + 2);
    std::vector<float> run(tbl, 0.0f), blk(tbl, 0.0f);
    std::vector<uint16_t> out((size_t)RQ * qh * HD, 0xffff);

    auto mk = [](void* ptr, uint32_t dt, std::initializer_list<int64_t> sh) {
        RadTensor t{};
        t.data = ptr;
        t.dtype = dt;
        t.rank = (int)sh.size();
        int i = 0;
        for (int64_t v : sh) t.shape[i++] = v;
        int64_t st = 1;
        for (int k = t.rank - 1; k >= 0; --k) { t.stride[k] = st; st *= t.shape[k]; }
        return t;
    };
    auto pi = [](const char* k, int64_t v) { RadParam p{}; p.key = k; p.kind = RAD_P_INT; p.ival = v; return p; };
    auto pf = [](const char* k, double v)  { RadParam p{}; p.key = k; p.kind = RAD_P_F64; p.dval = v; return p; };
    auto ps = [](const char* k, const char* v) { RadParam p{}; p.key = k; p.kind = RAD_P_STR; p.sval = v; return p; };

    RadTensor t_q = mk(qb.data(), RAD_BF16, {RQ, qh, HD});
    RadTensor t_bt = mk(pages.data(), RAD_I32, {2, total_blks});
    RadTensor t_cu = mk((void*)cu, RAD_I32, {3});
    RadTensor t_run = mk(run.data(), RAD_F32, {RQ, qh, HD + 2});
    RadTensor t_blk = mk(blk.data(), RAD_F32, {RQ, qh, HD + 2});
    RadTensor t_out = mk(out.data(), RAD_BF16, {RQ, qh, HD});

    auto call_partial = [&](std::vector<uint16_t>& kv, const int* su, RadTensor dst, int causal) {
        RadTensor ts[6] = {t_q, mk(kv.data(), RAD_BF16, {total_blks, qh, BS, slot}),
                           t_bt, mk((void*)su, RAD_I32, {2}), t_cu, dst};
        RadParam ps_[8] = {pi("M", RQ), pi("heads", qh), pi("head_dim", HD),
                           pi("block_size", BS), pi("n_seq", 2), pi("causal", causal),
                           pf("scale", scale), ps("dtype", "bf16")};
        RadArgs a{}; a.t = ts; a.n_t = 6; a.p = ps_; a.n_p = 8;
        return r4d_rad_attn_partial(&a, nullptr);
    };
    const int rc1 = call_partial(kv_c, su_c, t_run, 1);
    const int rc2 = call_partial(kv_h, su_h, t_blk, 0);
    /* The engine's issue passes the M band's high in the param, not the row count (rad_abi.h:
     * the ranges collapsed); the launch takes the row count from the tensor. */
    RadTensor tm[2] = {t_run, t_blk};
    RadParam pm[4] = {pi("M", 8192), pi("heads", qh), pi("head_dim", HD), ps("dtype", "f32")};
    RadArgs am{}; am.t = tm; am.n_t = 2; am.p = pm; am.n_p = 4;
    const int rc3 = r4d_rad_attn_partial_merge(&am, nullptr);
    /* 1-D partial buffers [M * h * (d + 2)] (matching r4d_shape_attn_partial_merge) must agree
     * bit-for-bit with the 3-D merge above. */
    std::vector<float> run1d(tbl, 0.0f);
    {
        RadTensor t_run1d = mk(run1d.data(), RAD_F32, {(int64_t)tbl});
        RadTensor t_blk1d = mk(blk.data(), RAD_F32, {(int64_t)tbl});
        const int rc1_1d = call_partial(kv_c, su_c, t_run1d, 1);
        RadTensor tm1d[2] = {t_run1d, t_blk1d};
        RadArgs am1d{}; am1d.t = tm1d; am1d.n_t = 2; am1d.p = pm; am1d.n_p = 4;
        const int rc3_1d = r4d_rad_attn_partial_merge(&am1d, nullptr);
        if (rc1_1d || rc3_1d || run1d != run) {
            std::printf("rad chain qh%d: 1D merge mismatch rc=(%d,%d)  FAIL\n", qh, rc1_1d, rc3_1d);
            return 1;
        }
        /* Reject indivisible 1-D length and rank-0 tensors. */
        RadTensor t_bad = mk(run1d.data(), RAD_F32, {(int64_t)(tbl - 1)});
        RadTensor tm_bad[2] = {t_bad, t_blk1d};
        RadArgs am_bad{}; am_bad.t = tm_bad; am_bad.n_t = 2; am_bad.p = pm; am_bad.n_p = 4;
        if (r4d_rad_attn_partial_merge(&am_bad, nullptr) != RAD_E_SHAPE) {
            std::printf("rad chain qh%d: expected RAD_E_SHAPE for indivisible 1D  FAIL\n", qh);
            return 1;
        }
        RadTensor t_r0 = t_run1d;
        t_r0.rank = 0;
        RadTensor tm_r0[2] = {t_r0, t_blk1d};
        am_bad.t = tm_r0;
        if (r4d_rad_attn_partial_merge(&am_bad, nullptr) != RAD_E_SHAPE) {
            std::printf("rad chain qh%d: expected RAD_E_SHAPE for rank-0 merge  FAIL\n", qh);
            return 1;
        }
        /* Reject combine with num_seqs != 1 and null seqused_k (avoids OOB read on 1-int buffer). */
        R4DArgs bad_c{};
        bad_c.head_dim = HD; bad_c.block_size = BS; bad_c.q_heads = qh; bad_c.kv_heads = qh;
        bad_c.scratch = run.data(); bad_c.out = out.data(); bad_c.q_len = RQ; bad_c.total_q = RQ;
        bad_c.num_seqs = 2; bad_c.seqused_k = nullptr;
        if (r4d_attn_prefill_h256_gqa1_combine(&bad_c, nullptr) != -2) {
            std::printf("rad chain qh%d: expected -2 for num_seqs=2 null seqused_k  FAIL\n", qh);
            return 1;
        }
        bad_c.num_seqs = 0;
        if (r4d_attn_prefill_h256_gqa1_combine(&bad_c, nullptr) != -2) {
            std::printf("rad chain qh%d: expected -2 for num_seqs=0  FAIL\n", qh);
            return 1;
        }
    }
    RadTensor tc[2] = {t_run, t_out};
    RadParam pc[4] = {pi("M", 8192), pi("heads", qh), pi("head_dim", HD), ps("dtype", "bf16")};
    RadArgs ac{}; ac.t = tc; ac.n_t = 2; ac.p = pc; ac.n_p = 4;
    const int rc4 = r4d_rad_attn_combine(&ac, nullptr);
    if (rc1 || rc2 || rc3 || rc4) {
        std::printf("rad chain qh%d: launch returned %d %d %d %d  FAIL\n", qh, rc1, rc2, rc3, rc4);
        return 1;
    }

    double max_err = 0, se = 0, sr = 0;
    long bad = 0, nan_out = 0;
    for (int g = 0; g < RQ; ++g)
        for (int h = 0; h < qh; ++h) {
            const int s = g < R0 ? 0 : 1, i = g - cu[s];
            const int hist = s == 0 ? H0 : H1;
            struct Item { double sc; const float* v; };
            std::vector<Item> items;
            double mx = -INFINITY;
            auto add = [&](const std::vector<float>& kf, int j) {
                const int pg = s * nblk_slot + j / BS;
                const size_t k = ((((size_t)pg * qh + (size_t)h) * BS + (j % BS)) * slot);
                double dot = 0;
                for (int d = 0; d < HD; ++d)
                    dot += (double)qf[((size_t)g * qh + (size_t)h) * HD + d] * kf[k + d];
                items.push_back({dot * scale, kf.data() + k + HD});
                mx = std::max(mx, dot * scale);
            };
            for (int j = 0; j <= i; ++j) add(kvf_c, j);
            for (int j = 0; j < hist; ++j) add(kvf_h, j);
            double sum = 0;
            std::vector<double> acc(HD, 0.0);
            for (const Item& it : items) {
                const double w = std::exp(it.sc - mx);
                sum += w;
                for (int d = 0; d < HD; ++d) acc[d] += w * it.v[d];
            }
            for (int d = 0; d < HD; ++d) {
                const double ref = sum > 0 ? acc[d] / sum : 0.0;
                const float got = rad_bf16_to_f32(out[((size_t)g * qh + (size_t)h) * HD + d]);
                if (std::isnan(got)) { ++nan_out; continue; }
                const double e = std::fabs(got - ref);
                max_err = std::max(max_err, e);
                se += e * e;
                sr += ref * ref;
                if (e > 1e-2 * std::max(1.0, std::fabs(ref)) + 4e-3 * std::fabs(ref)) ++bad;
            }
        }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    const bool ok = bad == 0 && nan_out == 0 && rel < 5e-3;
    std::printf("%-44s rows %4d x qh%2d rel_l2 %.2e  max_abs %.2e  bad %ld  nan %ld  %s\n",
                "rad_args two-seq chain (scale 1/sqrt(192))", RQ, qh, rel, max_err, bad, nan_out,
                ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
#endif


int main(int argc, char** argv) {
#if !defined(RAD_EMU_BACKEND_HALO)
    const int64_t s64  = EMU_RAD(attn_window_h64_scratch)(nullptr);
#endif
    const int64_t s128 = EMU_RAD(attn_window_h128_scratch)(nullptr);
    const int64_t s256 = EMU_RAD(attn_window_h256_scratch)(nullptr);
    const int64_t s512 = EMU_RAD(attn_window_h512_scratch)(nullptr);
    constexpr KvFmt B = KvFmt::BF16, Q = kQuantFmt;
    std::vector<Case> cases = {
        /* Unlimited-OCR's decoder: h128 MHA, the fused q|k|v plane read at its pitch */
        {"h128 gqa1 decode split", 128, 1, 1, B, true, false, false, 0, {1}, {700}, -1, 0, s128},
        {"h128 gqa1 swa w64 verify16", 128, 1, 1, B, true, false, false, 64, {16}, {1100}},
        {"h128 gqa1 noncausal full", 128, 1, 1, B, false, false, false, 0, {3}, {77}},
        {"wmma h128 gqa1 prefill 200 of 900", 128, 1, 1, B, true, false, false, 0, {200}, {900},
         -1, 0, 0, 0, 1},
        {"wmma h128 gqa1 q-pitch slice", 128, 1, 1, B, true, false, false, 0, {96}, {150}, -1,
         0, 0, 512, 1},
        {"wmma h128 gqa1 swa w1024 ragged", 128, 1, 1, B, true, true, false, 1024, {150, 70},
         {300, 70}, -1, 0, 0, 0, 1},
        /* LFM3: h128, 16 query heads over 4 KV heads; full layers and a 256-token sliding window.
         * Prefill and chunked prefill past the decode leg's band, ragged steps with decode rows, a
         * query whose window starts inside the context, quantized cache */
        {"h128 gqa4 kvh4 full verify17 split", 128, 4, 4, B, true, false, false, 0, {17}, {300}, -1, 262144, s128},
        {"h128 gqa4 kvh4 swa w256 ragged", 128, 4, 4, B, true, true, false, 256, {1, 5, 40}, {600, 77, 300}},
        {"h128 gqa4 kvh2 swa w256 " QTAG "+descale split", 128, 4, 2, Q, true, false, true, 256, {20}, {700}, -1, 4096, s128},
        {"h128 gqa4 kvh4 noncausal missing-block", 128, 4, 4, B, false, true, false, 0, {4, 2}, {37, 20}, 1},
        {"wmma h128 gqa4 kvh4 full prefill 200 of 900", 128, 4, 4, B, true, false, false, 0, {200}, {900},
         -1, 0, 0, 0, 1},
        {"wmma h128 gqa4 kvh4 swa w256 prefill 300 of 900", 128, 4, 4, B, true, false, false, 256, {300},
         {900}, -1, 0, 0, 0, 1},
        {"wmma h128 gqa4 kvh4 swa w256 ragged + decode rows", 128, 4, 4, B, true, true, false, 256,
         {150, 1, 70}, {500, 50, 70}, -1, 0, 0, 0, 1},
        {"wmma h128 gqa4 kvh2 swa w256 " QTAG "+descale", 128, 4, 2, Q, true, true, true, 256, {100, 90},
         {400, 90}, -1, 0, 0, 0, 1},
        /* Gemma 4 sliding: h256 gqa2, causal, windowed; a ragged mixed step */
        {"h256 gqa2 swa w64 ragged bf16", 256, 2, 2, B, true, true, false, 64, {1, 5, 40}, {200, 77, 140}},
        {"h256 gqa2 swa w64 ragged " QTAG "+descale", 256, 2, 2, Q, true, true, true, 64, {1, 5, 40}, {200, 77, 140}},
        /* the real window, a context past it, a verify-sized query */
        {"h256 gqa2 swa w1024 verify16", 256, 2, 1, B, true, false, false, 1024, {16}, {1100}},
        /* split-KV decode: one row a sequence, long context, scratch present */
        {"h256 gqa2 swa w1024 decode split", 256, 2, 2, B, true, true, false, 1024, {1, 1}, {1300, 40}, -1, 0, s256},
        /* Gemma 4 full: h512, causal, no window, at the three TP ratios */
        {"h512 gqa8 full ragged bf16", 512, 8, 1, B, true, true, false, 0, {2, 7}, {90, 33}},
        {"h512 gqa8 full decode split " QTAG, 512, 8, 1, Q, true, false, true, 0, {1}, {700}, -1, 4096, s512},
        {"h512 gqa4 full verify16 split", 512, 4, 1, B, true, false, false, 0, {16}, {300}, -1, 1024, s512},
        /* the serving case: max_ctx 262144 gives a decode step 64 splits, most of them empty */
        {"h512 gqa4 full decode, 64 splits, short ctx", 512, 4, 1, B, true, false, false, 0, {4}, {37}, -1, 262144, s512},
        {"h256 gqa2 swa w1024 verify, ragged, splits", 256, 2, 2, Q, true, true, true, 1024, {3, 5}, {20, 900}, -1, 262144, s256},
        {"h512 gqa2 full ragged", 512, 2, 2, B, true, true, false, 0, {3, 1, 9}, {50, 64, 9}},
#if !defined(RAD_EMU_BACKEND_HALO)
        /* Gemma 4 12B full at TP1: 16 q heads over its one kv head, one position a tile; the
         * assistant's full layer is the same geometry at one row a sequence */
        {"h512 gqa16 full ragged bf16", 512, 16, 1, B, true, true, false, 0, {3, 1, 9}, {50, 64, 9}},
        {"h512 gqa16 full decode split i8", 512, 16, 1, Q, true, false, true, 0, {1}, {700}, -1, 4096, s512},
        {"h512 gqa16 full verify16 split", 512, 16, 1, B, true, false, false, 0, {16}, {300}, -1, 1024, s512},
        {"h512 gqa16 full decode, 3 seqs, 64 splits", 512, 16, 1, B, true, true, false, 0, {1, 1, 1}, {40, 90, 300}, -1, 262144, s512},
        {"h512 gqa16 kvh2 noncausal missing-block", 512, 16, 2, B, false, true, false, 0, {4, 2}, {37, 20}, 1},
#endif
        /* the coverage the rows claim beyond Gemma: non-causal, two-sided window, a missing block */
        {"h256 gqa4 noncausal w20 missing-block", 256, 4, 1, B, false, true, false, 20, {6, 2}, {70, 30}, 2},
        {"h512 gqa1 noncausal full", 512, 1, 1, B, false, false, false, 0, {4}, {37}},
        {"h256 gqa8 causal q-pitch slice", 256, 8, 1, B, true, false, false, 0, {5}, {21}, -1, 0, 0, 512},
        /* no scratch where a split was wanted: falls back to the unsplit kernel */
        {"h256 gqa2 decode, split wanted, no scratch", 256, 2, 1, B, true, false, false, 0, {1}, {500}},
        /* Prefill-shaped: the WMMA kernel (a 64-row query, or longer) */
        {"wmma h512 gqa4 prefill 200 of 900", 512, 4, 1, B, true, false, false, 0, {200}, {900}, -1, 262144, s512, 0, 1},
        {"wmma h512 gqa8 prefill " QTAG "+descale", 512, 8, 1, Q, true, false, true, 0, {130}, {130}, -1, 0, 0, 0, 1},
        {"wmma h512 gqa2 kvh2 ragged + decode rows", 512, 2, 2, B, true, true, false, 0, {150, 1, 70}, {300, 50, 70}, -1, 0, 0, 0, 1},
        {"wmma h512 gqa1 noncausal", 512, 1, 1, B, false, false, false, 0, {64}, {100}, -1, 0, 0, 0, 1},
#if !defined(RAD_EMU_BACKEND_HALO)
        {"wmma h512 gqa16 prefill 200 of 900", 512, 16, 1, B, true, false, false, 0, {200}, {900}, -1, 262144, s512, 0, 1},
        {"wmma h512 gqa16 ragged + decode rows i8+descale", 512, 16, 1, Q, true, true, true, 0, {150, 1, 70}, {300, 50, 70}, -1, 0, 0, 0, 1},
#endif
        {"wmma h256 gqa2 swa w1024 prefill 300 of 1500", 256, 2, 2, B, true, false, false, 1024, {300}, {1500}, -1, 0, 0, 0, 1},
        {"wmma h256 gqa2 swa w64 ragged " QTAG "+descale", 256, 2, 2, Q, true, true, true, 64, {100, 90}, {250, 90}, -1, 0, 0, 0, 1},
        {"wmma h256 gqa4 noncausal w20 missing-block", 256, 4, 1, B, false, true, false, 20, {80, 70}, {200, 70}, 3, 0, 0, 0, 1},
        {"wmma h256 gqa8 causal q-pitch slice", 256, 8, 1, B, true, false, false, 0, {64}, {64}, -1, 0, 0, 512, 1},
        {"wmma h256 gqa1 causal w5 " QTAG, 256, 1, 1, Q, true, false, false, 5, {96}, {150}, -1, 0, 0, 0, 1},
#if !defined(RAD_EMU_BACKEND_HALO)
        /* Gemma 4's picture runs, read again non-causally up to the run's end: 280 rows after a short
         * prefix, after one the window cuts, q at the fused plane's pitch, a run's tail after a prefix hit */
        {"wmma h256 gqa2 picture 280 of 300", 256, 2, 2, B, false, false, false, 1024, {280}, {300}, -1, 0, 0, 0, 1},
        {"wmma h256 gqa2 picture 280 of 1500 i8", 256, 2, 2, Q, false, false, true, 1024, {280}, {1500}, -1, 0, 0, 0, 1},
        {"wmma h256 gqa2 picture q-pitch slice", 256, 2, 2, B, false, false, false, 1024, {96}, {120}, -1, 0, 0, 512, 1},
        {"h256 gqa2 picture tail split", 256, 2, 2, B, false, false, false, 1024, {10}, {1300}, -1, 0, s256, 0, 0},
        /* a picture longer than the window, whose rows read every later key (attn_paged_ahead): the
         * window is 20 here, the rows 70 to 100, and the scalar, split and WMMA kernels all take it */
        {"h256 gqa2 ahead w20 verify-like", 256, 2, 2, B, false, false, false, 20, {6}, {70}, -1, 0, 0, 0, 0, true},
        {"h256 gqa2 ahead w20 ragged i8", 256, 2, 2, Q, false, true, true, 20, {3, 1, 9}, {50, 64, 40}, -1, 0, 0, 0, 0, true},
        {"h256 gqa1 ahead w5 missing-block", 256, 1, 1, B, false, true, false, 5, {4, 2}, {37, 20}, 1, 0, 0, 0, 0, true},
        {"h256 gqa4 ahead w20 split", 256, 4, 1, B, false, false, false, 20, {5}, {300}, -1, 4096, s256, 0, 0, true},
        {"wmma h256 gqa2 ahead w20 picture 100 of 100", 256, 2, 2, B, false, false, false, 20, {100}, {100}, -1, 0, 0, 0, 1, true},
        {"wmma h256 gqa2 ahead w20 picture 90 of 300 i8", 256, 2, 2, Q, false, false, true, 20, {90}, {300}, -1, 0, 0, 0, 1, true},
        /* the int8 cache (kv_store_i8's slots) at Gemma 4 26B-A4B's two geometries: decode with the
         * split, a ragged verify, prefill on the WMMA kernel with a missing block, the sliding
         * window, a picture's non-causal rows and the open-ended window */
        {"h512 gqa8 i8 decode split", 512, 8, 1, Q, true, false, false, 0, {1}, {700}, -1, 4096, s512, 0, -1, false},
        {"h512 gqa8 i8 verify ragged", 512, 8, 1, Q, true, true, false, 0, {16, 3}, {300, 70}, -1, 0, 0, 0, 0, false},
        {"wmma h512 gqa8 i8 prefill 130", 512, 8, 1, Q, true, false, false, 0, {130}, {130}, -1, 0, 0, 0, 1, false},
        {"wmma h512 gqa8 i8 ragged missing-block", 512, 8, 1, Q, true, true, false, 0, {200, 70}, {900, 70}, 3, 0, 0, 0, 1, false},
        {"h256 gqa2 i8 swa w64 ragged", 256, 2, 2, Q, true, true, false, 64, {1, 5, 40}, {200, 77, 140}, -1, 0, 0, 0, -1, false},
        {"h256 gqa2 i8 decode split", 256, 2, 2, Q, true, false, false, 1024, {1}, {1300}, -1, 4096, s256, 0, -1, false},
        {"wmma h256 gqa2 i8 swa w1024 prefill 300 of 1500", 256, 2, 2, Q, true, false, false, 1024, {300}, {1500}, -1, 0, 0, 0, 1, false},
        {"wmma h256 gqa2 i8 picture 280 of 1500", 256, 2, 2, Q, false, false, false, 1024, {280}, {1500}, -1, 0, 0, 0, 1, false},
        {"h256 gqa2 i8 ahead w20 ragged", 256, 2, 2, Q, false, true, false, 20, {3, 1, 9}, {50, 64, 40}, -1, 0, 0, 0, 0, true},
        {"wmma h256 gqa2 i8 ahead w20 picture 90 of 300", 256, 2, 2, Q, false, false, false, 20, {90}, {300}, -1, 0, 0, 0, 1, true},
        /* LiLiCorr's drafter (attn_paged_sink): 32 query heads over 2 KV heads at h128 (16 over 1 at
         * TP 2), a block of 8 non-causal rows past the context, a 1024-token window; one sequence
         * and a batch, unsplit and split, a bf16 and an int8 cache, and a prefill-shaped launch
         * that takes the WMMA kernel (with and without int8 descales) */
        {"sink h128 gqa16 kvh2 block8 w1024", 128, 16, 2, B, false, false, false, 1024, {8}, {1500},
         -1, 0, 0, 0, -1, false, true},
        {"sink h128 gqa16 kvh1 block8 x3 split", 128, 16, 1, B, false, true, false, 1024, {8, 8, 8},
         {900, 40, 2100}, -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa16 kvh2 i8+descale split", 128, 16, 2, Q, false, false, true, 1024, {8}, {1300},
         -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa16 prefill-shaped takes WMMA", 128, 16, 1, B, false, false, false, 1024, {96},
         {400}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa16 missing-block", 128, 16, 1, B, false, false, false, 1024, {8}, {70}, 1,
         0, 0, 0, -1, false, true},
        /* and at TP 4, 8 query heads over the rank's replicated KV head */
        {"sink h128 gqa8 kvh1 block8 w1024", 128, 8, 1, B, false, false, false, 1024, {8}, {1500},
         -1, 0, 0, 0, -1, false, true},
        {"sink h128 gqa8 kvh1 block8 x3 split", 128, 8, 1, B, false, true, false, 1024, {8, 8, 8},
         {900, 40, 2100}, -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa8 kvh1 i8+descale split", 128, 8, 1, Q, false, false, true, 1024, {8}, {1300},
         -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa8 prefill-shaped takes WMMA", 128, 8, 1, B, false, false, false, 1024, {96},
         {400}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 prefill-shaped WMMA i8+descale", 128, 8, 1, Q, false, false, true, 1024,
         {96}, {400}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa16 prefill-shaped WMMA i8+descale", 128, 16, 1, Q, false, false, true, 1024,
         {96}, {400}, -1, 0, 0, 0, 1, false, true},
        /* Recursive Flint (arch/flint): 32 query heads over 4 KV heads at h128 (gqa 8 at TP 1 and
         * 2), causal, a sink on every layer; the sliding layers' 513-token window and the full
         * layers' none. Prefill on the WMMA kernel, ragged with decode rows beside it and with a
         * missing block, and decode on the scalar kernel's split, at both caches. */
        {"sink h128 gqa8 kvh4 causal w513 prefill 300 of 1200", 128, 8, 4, B, true, false, false,
         513, {300}, {1200}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh4 causal w513 prefill 300 of 1200 i8", 128, 8, 4, Q, true, false, false,
         513, {300}, {1200}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh2 causal full prefill 200 of 900 i8", 128, 8, 2, Q, true, false, false,
         0, {200}, {900}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh2 causal full ragged + decode rows", 128, 8, 2, B, true, true, false,
         0, {150, 1, 70}, {300, 50, 70}, -1, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh2 causal w513 ragged missing-block i8", 128, 8, 2, Q, true, true, false,
         513, {130, 70}, {700, 70}, 3, 0, 0, 0, 1, false, true},
        {"sink h128 gqa8 kvh4 causal w513 decode split i8", 128, 8, 4, Q, true, true, false, 513,
         {1, 1}, {1300, 40}, -1, 262144, s128, 0, -1, false, true},
        {"sink h128 gqa8 kvh4 causal full decode split", 128, 8, 4, B, true, true, false, 0,
         {1, 1}, {1300, 40}, -1, 262144, s128, 0, -1, false, true},
        /* OpenAI GPT-OSS (arch/gptoss): 64 query heads over 8 KV heads at h64 (gqa 8), causal,
         * learned sink on every layer, alternating 128-token sliding window and full attention. */
        {"sink h64 gqa8 kvh2 causal w128 decode split", 64, 8, 2, B, true, true, false, 128,
         {1, 1}, {600, 40}, -1, 131072, s64, 0, 0, false, true},
        {"sink h64 gqa8 kvh2 causal w128 decode split i8", 64, 8, 2, Q, true, true, false, 128,
         {1, 1}, {600, 40}, -1, 131072, s64, 0, 0, false, true},
        {"sink h64 gqa8 kvh2 causal full decode split", 64, 8, 2, B, true, true, false, 0,
         {1, 1}, {600, 40}, -1, 131072, s64, 0, 0, false, true},
        {"sink h64 gqa8 kvh2 causal w128 prefill 200 of 600", 64, 8, 2, B, true, false, false,
         128, {200}, {600}, -1, 0, 0, 0, 1, false, true},
        {"sink h64 gqa8 kvh2 causal w128 prefill 200 of 600 i8", 64, 8, 2, Q, true, false, false,
         128, {200}, {600}, -1, 0, 0, 0, 1, false, true},
        {"sink h64 gqa8 kvh2 causal full prefill 200 of 600", 64, 8, 2, B, true, false, false,
         0, {200}, {600}, -1, 0, 0, 0, 1, false, true},
        {"sink h64 gqa8 kvh2 causal full ragged + decode", 64, 8, 2, B, true, true, false,
         0, {150, 1, 70}, {300, 50, 70}, -1, 0, 0, 0, 1, false, true},
        {"sink h64 gqa8 kvh2 causal w128 missing-block i8", 64, 8, 2, Q, true, true, false,
         128, {130, 70}, {400, 70}, 3, 0, 0, 0, 1, false, true},
#endif
        /* and what must stay scalar: a verify batch, many sequences, a few rows each */
        {"scalar: 8 x verify16, ragged", 512, 4, 1, B, true, true, false, 0, {16, 16, 16, 16, 16, 16, 16, 16},
         {40, 50, 60, 70, 80, 90, 100, 110}, -1, 262144, s512, 0, 0},
#if !defined(RAD_EMU_BACKEND_HALO)
        /* The decompressed prefill row (attn_prefill_h256_gqa1_bf16kv): causal at depth, the
         * split-KV merge, ragged, a missing page, and the non-causal segment. */
        {"prefill h256 gqa1 96 of 4096", 256, 1, 1, B, true, false, false, 0, {96}, {4096},
         -1, 0, 0, 0, -1, false, false, 0, false, 1.0, 1},
        {"prefill h256 gqa1 split 96 of 4096", 256, 1, 1, B, true, false, false, 0, {96}, {4096},
         -1, 0, 8388608, 0, -1, false, false, 0, false, 1.0, 1},
        {"prefill h256 gqa1 ragged 64+40 of 1500/40", 256, 1, 1, B, true, true, false, 0,
         {64, 40}, {1500, 40}, -1, 0, 0, 0, -1, false, false, 0, false, 1.0, 1},
        {"prefill h256 gqa1 missing page", 256, 1, 1, B, true, false, false, 0, {64}, {400},
         2, 0, 0, 0, -1, false, false, 0, false, 1.0, 1},
        {"prefill h256 gqa1 non-causal 96 of 900", 256, 1, 1, B, false, false, false, 0,
         {96}, {900}, -1, 0, 0, 0, -1, false, false, 0, false, 1.0, 1},
        {"prefill h256 gqa1 non-causal missing page", 256, 1, 1, B, false, false, false, 0,
         {96}, {900}, 5, 0, 0, 0, -1, false, false, 0, false, 1.0, 1},
        {"prefill h256 gqa1 split ragged 104 of 1500/40", 256, 1, 1, B, true, true, false, 0,
         {64, 40}, {1500, 40}, -1, 0, 8388608, 0, -1, false, false, 0, false, 1.0, 1},
        {"prefill h256 gqa1 kvh4 causal 128+128 of 8192/4096 missing", 256, 1, 4, B, true, false,
         false, 0, {128, 128}, {8192, 4096}, 200, 0, 0, 0, -1, false, false, 0, false, 1.0, 1, 1},
        {"prefill h256 gqa1 kvh4 non-causal 64 of 2048 missing", 256, 1, 4, B, false, false, false,
         0, {64}, {2048}, 126, 0, 0, 0, -1, false, false, 0, false, 1.0, 1, 1},
        {"prefill h256 gqa1 kvh4 causal 7 of 249", 256, 1, 4, B, true, false, false,
         0, {7}, {249}, -1, 0, 0, 0, -1, false, false, 0, false, 1.0, 1, 1},
#endif
    };
    if (argc > 1 && std::string(argv[1]) == "sweep") {
        const int n = argc > 2 ? std::atoi(argv[2]) : 200;
        int fails = 0, splits = 0, wmmas = 0;
        const int hds[2] = {256, 512}, gqas[4] = {1, 2, 4, 8};
        for (int it = 0; it < n; ++it) {
            Case c;
            c.hd = hds[rng() % 2]; c.gqa = gqas[rng() % 4]; c.kvh = 1 + rng() % 3;
            c.kv_fmt = (rng() % 2) ? Q : B;
            c.causal = rng() % 4 != 0; c.ragged = rng() % 2; c.descale = rng() % 2;
            c.window = rng() % 3 == 0 ? 0 : 1 + rng() % 200;
            const int ns = 1 + rng() % 4;
            const bool pre = rng() % 3 == 0;         /* prefill-shaped: the WMMA kernel */
            const int qspan = pre ? 160 : 40, qmin = pre ? 64 : 1;
            const int ql = qmin + rng() % qspan;
            for (int s = 0; s < ns; ++s) {
                int q = c.ragged ? (int)(rng() % 3 == 0 ? 0 : qmin + rng() % qspan) : ql;
                if (c.ragged && s == 0 && q == 0) q = 1;
                c.qlen.push_back(q);
                c.ctx.push_back(q + (int)(rng() % 400));
            }
            if (rng() % 2) c.scratch = c.hd == 256 ? s256 : s512;
            if (rng() % 2) c.max_ctx = 512;
            if (rng() % 5 == 0) c.missing_block = (int)(rng() % ((c.ctx[0] + 15) / 16));
            c.name = "sweep " + std::to_string(it) + " h" + std::to_string(c.hd) + " g" + std::to_string(c.gqa) +
                     " kvh" + std::to_string(c.kvh) + (c.kv_fmt == Q ? " " QTAG : " bf16") + (c.causal ? " c" : " nc") +
                     " w" + std::to_string(c.window) + (c.ragged ? " rag" : "");
            const int g0 = emu_grids;
            fails += run_case(c);
            splits += emu_grids - g0 > 1;
            wmmas += emu_last_block == 512;
        }
        std::printf("sweep: %d cases, %d took the split path, %d the WMMA kernel, %d failure(s)\n", n, splits,
                    wmmas, fails);
        return fails ? 1 : 0;
    }
    /* [--shard k/n] [name filter]: --shard runs every n-th case from the k-th, so ctest can split
     * the run into parallel entries. */
    int shard = 0, shards = 1;
    const char* filter = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--shard" && i + 1 < argc) {
            if (std::sscanf(argv[++i], "%d/%d", &shard, &shards) != 2 || shards < 1 || shard < 0 ||
                shard >= shards) {
                std::fprintf(stderr, "--shard takes k/n with 0 <= k < n\n");
                return 2;
            }
        } else {
            filter = argv[i];
        }
    }
    int fails = 0;
#if !defined(RAD_EMU_BACKEND_HALO)
    /* The two-partial merge and the three-segment chain run once, outside the shard loop: direct
     * checks of the entry points, not row-table cases. */
    fails += run_merge_case() + run_chain_case(1) + run_chain_case(4)
             + run_chain_ragged(1) + run_chain_ragged(4)
             + run_rad_chain_case(2) + run_rad_chain_case(4);
#endif
    for (size_t i = 0; i < cases.size(); ++i) {
        const Case& c = cases[i];
        if ((int)(i % (size_t)shards) != shard) continue;
        if (filter && c.name.find(filter) == std::string::npos) continue;
        fails += run_case(c);
    }
    std::printf("%d failure(s)\n", fails);
    return fails ? 1 : 0;
}
