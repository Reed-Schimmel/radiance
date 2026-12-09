/* kernel_contract_test.cpp -- Cross-backend kernel contract sweep targeting historical bug classes:
 *   1. Mixed-step cu_seqlens[0] > 0 AND cu_seqlens[n_seq] < total_q canary preservation + exact
 *      numerical agreement with packed cu_seqlens={0,...} (attn_paged across libref & libavx).
 *   2. Split-MoE off[0] > 0 canary preservation & trailing dropped-row zeroing (moe_gemm).
 *   3. Declared M_ceiling > runtime tensor rows overrun guard (router_topk, moe_scatter,
 *      scale_rows, sample_topk).
 *   4. Poison-float (NaN incl. idx 0, +Inf, -Inf, subnormal, FLT_MAX, ties) safety & libref vs
 *      libavx parity across the FULL sampler pipeline (sample_temp, sample_topk, sample_argmax,
 *      sample_minp, sample_topp, sample_typical, sample_xtc, sample_pick, host_argmax,
 *      host_softmax, host_pick, Sampler::check_request tiny-temp / non-finite refusal).
 *   5. Non-finite/zero-scale/subnormal edge cases in rotated KV codec (rad_kvr_put/get).
 */
#include "rad_test.h"
#include "build/rad_build.h"
#include "plugin/registry.h"
#include "sample/host_ref.h"
#include "sample/sampler.h"
#include "rad_kv_i4r.h"
#include "rad_sample.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

using namespace rad;

namespace {

constexpr uint8_t kCanary = 0xA5u;

struct Buf {
    std::vector<uint8_t> bytes;
    RadTensor t{};

    Buf(uint32_t dt, std::initializer_list<int64_t> dims, size_t extra_tail_bytes = 0) {
        t.dtype = dt;
        t.rank = (uint32_t)dims.size();
        int64_t n = 1;
        size_t i = 0;
        for (int64_t d : dims) { t.shape[i++] = d; n *= d; }
        int64_t st = 1;
        for (int k = (int)t.rank - 1; k >= 0; --k) { t.stride[k] = st; st *= t.shape[k]; }
        const size_t main_bytes = (size_t)rad_dtype_bytes(dt, n);
        bytes.assign(main_bytes + extra_tail_bytes, kCanary);
        t.data = bytes.data();
    }

    float* f32() { return reinterpret_cast<float*>(bytes.data()); }
    uint16_t* bf16() { return reinterpret_cast<uint16_t*>(bytes.data()); }
    int32_t* i32() { return reinterpret_cast<int32_t*>(bytes.data()); }

    bool range_is_canary(size_t off, size_t len) const {
        for (size_t i = 0; i < len; ++i)
            if (bytes[off + i] != kCanary) return false;
        return true;
    }
};

struct Call {
    std::vector<RadTensor> ts;
    std::vector<RadParam> ps;
    Geometry pm;

    Call& t(const RadTensor& x) { ts.push_back(x); return *this; }
    Call& tnull() { RadTensor z{}; ts.push_back(z); return *this; }
    Call& i(const char* k, int64_t v) {
        ps.push_back(RAD_INT(k, v));
        pm.set_i(k, v);
        return *this;
    }
    Call& s(const char* k, const char* v) {
        ps.push_back(RAD_STR(k, v));
        pm.set_s(k, v);
        return *this;
    }
    int run(Registry& reg, const char* op) const {
        const auto sel = reg.resolve(op, pm, RAD_DOMAIN_HOST);
        if (!sel.row || !sel.row->info || !sel.row->info->launch) return RAD_E_UNSUPPORTED;
        RadArgs a{};
        a.t = ts.data();
        a.n_t = (int)ts.size();
        a.p = ps.data();
        a.n_p = (int)ps.size();
        return sel.row->info->launch(&a, nullptr);
    }
};

bool load_backend(Registry& reg, const char* lib) {
    const std::string kdir = home() + "/kernels";
    if (reg.load_dir(kdir, { lib }) != RAD_OK) return false;
    return reg.plugin(lib) != nullptr;
}

std::vector<std::pair<std::string, std::unique_ptr<Registry>>> host_backends() {
    std::vector<std::pair<std::string, std::unique_ptr<Registry>>> out;
    for (const char* name : { "libref", "libavx" }) {
        auto r = std::make_unique<Registry>();
        if (load_backend(*r, name)) out.emplace_back(name, std::move(r));
    }
    return out;
}

Buf make_sample_params(int64_t M, int32_t top_k) {
    Buf sp(RAD_U32, { M, (int64_t)(sizeof(RadSampleParams) / 4) });
    std::memset(sp.bytes.data(), 0, sp.bytes.size());
    auto* p = reinterpret_cast<RadSampleParams*>(sp.bytes.data());
    for (int64_t r = 0; r < M; ++r) {
        p[r].temp = 1.0f;
        p[r].top_p = 1.0f;
        p[r].min_p = 0.0f;
        p[r].typical_p = 1.0f;
        p[r].rep_penalty = 1.0f;
        p[r].top_k = top_k;
        p[r].seed = 12345u + (uint64_t)r;
        p[r].pos = (uint64_t)r;
    }
    return sp;
}

}  // namespace

/* Contract 1: Mixed-step attn_paged with cu_seqlens[0] > 0 AND cu_seqlens[n_seq] < total_q
 * MUST preserve both prefix [0, cu[0]) and trailing [cu[n_seq], total_q) canaries AND match
 * the exact packed cu_seqlens={0, 2, 3} output numerically. */
TEST(attn_paged_mixed_step_cu0_nonzero_preserves_prefix_and_tail_and_matches_packed) {
    auto backends = host_backends();
    if (backends.empty()) ARTIFACT_MISSING("libref/libavx under " + home() + "/kernels");

    constexpr int64_t total_q = 6, active_q = 3, n_head = 2, hd = 4, kv_heads = 1, bs = 4;
    Buf q_full(RAD_F32, { total_q, n_head, hd });
    for (int i = 0; i < total_q * n_head * hd; ++i)
        q_full.f32()[i] = 0.25f * (float)((i % 7) - 3);
    /* Packed copy of active rows [2, 5) so we can verify numerical agreement, not just isfinite. */
    Buf q_pack(RAD_F32, { active_q, n_head, hd });
    std::memcpy(q_pack.f32(), q_full.f32() + 2 * n_head * hd,
                (size_t)(active_q * n_head * hd) * sizeof(float));

    Buf kv(RAD_F32, { 2, kv_heads, bs, 2 * hd });
    for (int i = 0; i < 2 * kv_heads * bs * 2 * hd; ++i)
        kv.f32()[i] = 0.2f * (float)((i % 5) - 2);
    Buf bt(RAD_I32, { 2, 1 }); bt.i32()[0] = 0; bt.i32()[1] = 1;
    Buf su(RAD_I32, { 2 });    su.i32()[0] = 3; su.i32()[1] = 2;
    Buf cu_off(RAD_I32, { 3 }); cu_off.i32()[0] = 2; cu_off.i32()[1] = 4; cu_off.i32()[2] = 5;
    Buf cu_pak(RAD_I32, { 3 }); cu_pak.i32()[0] = 0; cu_pak.i32()[1] = 2; cu_pak.i32()[2] = 3;

    /* Compute packed reference from libref. */
    Buf ref_out(RAD_F32, { active_q, n_head, hd });
    {
        Call cr;
        cr.t(q_pack.t).t(kv.t).t(bt.t).t(su.t).tnull().tnull().t(cu_pak.t).t(ref_out.t)
          .i("q_len", 2).i("head_dim", hd).i("gqa", n_head / kv_heads).i("block_size", bs)
          .i("causal", 1).i("window", 0).s("q_dtype", "f32").s("kv_dtype", "f32");
        REQUIRE_OK(cr.run(*backends[0].second, "attn_paged"));
    }

    int ran_count = 0;
    const size_t row_bytes = (size_t)(n_head * hd) * sizeof(float);
    for (const auto& [bname, reg] : backends) {
        Buf out(RAD_F32, { total_q, n_head, hd }, 256);
        Call c;
        c.t(q_full.t).t(kv.t).t(bt.t).t(su.t).tnull().tnull().t(cu_off.t).t(out.t)
         .i("q_len", 2).i("head_dim", hd).i("gqa", n_head / kv_heads).i("block_size", bs)
         .i("causal", 1).i("window", 0).s("q_dtype", "f32").s("kv_dtype", "f32");
        const int rc = c.run(*reg, "attn_paged");
        if (rc == RAD_E_UNSUPPORTED && bname != "libref") continue;
        REQUIRE_OK(rc);
        ++ran_count;

        /* Prefix [0, 2), trailing unused row [5, 6), and 256-byte tail guard MUST stay canary. */
        CHECK(out.range_is_canary(0, 2 * row_bytes));
        CHECK(out.range_is_canary(5 * row_bytes, row_bytes + 256));
        /* Active rows [2, 5) MUST numerically match packed cu={0,2,3} output. */
        for (int64_t r = 0; r < active_q; ++r) {
            for (int64_t k = 0; k < n_head * hd; ++k) {
                const float got = out.f32()[(r + 2) * n_head * hd + k];
                const float want = ref_out.f32()[r * n_head * hd + k];
                CHECK(std::isfinite(got));
                CHECK_NEAR(got, want, 1e-5);
            }
        }
    }
    CHECK(ran_count >= 1);
}

/* Contract 2: Split-MoE moe_gemm with off[0] > 0 MUST preserve rows < off[0], and a first
 * pass with off[n_expert] < T MUST zero trailing dropped rows [off[n_expert], T). */
TEST(moe_gemm_split_offset_preserves_prefix_and_zeroes_dropped_tail) {
    auto backends = host_backends();
    if (backends.empty()) ARTIFACT_MISSING("libref/libavx under " + home() + "/kernels");

    for (const auto& [bname, reg] : backends) {
        constexpr int64_t M = 3, K = 4, N = 2, E = 2, TK = 2;
        constexpr int64_t T = M * TK;  /* 6 */
        Buf act(RAD_F32, { M, K });
        for (int i = 0; i < M * K; ++i) act.f32()[i] = (float)(i + 1);
        Buf sorted(RAD_I32, { T });
        for (int i = 0; i < T; ++i) sorted.i32()[i] = i;
        Buf w1(RAD_F32, { E, N, K });
        for (int i = 0; i < E * N * K; ++i) w1.f32()[i] = 1.0f;

        /* Pass 1: off = [0, 2, 4] -> rows [4, 6) are trailing dropped rows and must be zeroed. */
        Buf off1(RAD_I32, { E + 1 });
        off1.i32()[0] = 0; off1.i32()[1] = 2; off1.i32()[2] = 4;
        Buf ye(RAD_F32, { T, N }, 128);
        Call c1;
        c1.t(act.t).t(w1.t).t(sorted.t).t(off1.t).t(ye.t)
          .i("M", M).i("N", N).i("K", K).i("n_expert", E).i("top_k", TK).s("dtype", "f32");
        const int rc1 = c1.run(*reg, "moe_gemm");
        if (rc1 == RAD_E_UNSUPPORTED && bname != "libref") continue;
        REQUIRE_OK(rc1);
        CHECK(ye.range_is_canary((size_t)(T * N) * sizeof(float), 128));
        for (int64_t r = 4; r < T; ++r)
            for (int64_t col = 0; col < N; ++col)
                CHECK_EQ(ye.f32()[r * N + col], 0.0f);

        /* Snapshot rows [0, 4), then run Pass 2 owning [4, 6) via off = [4, 5, 6]. */
        std::vector<uint8_t> prefix_snap(ye.bytes.begin(), ye.bytes.begin() + 4 * N * sizeof(float));
        Buf off2(RAD_I32, { E + 1 });
        off2.i32()[0] = 4; off2.i32()[1] = 5; off2.i32()[2] = 6;
        Call c2;
        c2.t(act.t).t(w1.t).t(sorted.t).t(off2.t).t(ye.t)
          .i("M", M).i("N", N).i("K", K).i("n_expert", E).i("top_k", TK).s("dtype", "f32");
        REQUIRE_OK(c2.run(*reg, "moe_gemm"));
        CHECK(std::memcmp(prefix_snap.data(), ye.bytes.data(), prefix_snap.size()) == 0);
        CHECK(ye.range_is_canary((size_t)(T * N) * sizeof(float), 128));
        CHECK(ye.f32()[4 * N] != 0.0f);

        /* Pass 3: empty split [6, 6, 6] must leave every row byte-for-byte untouched. */
        std::vector<uint8_t> full_snap = ye.bytes;
        Buf off3(RAD_I32, { E + 1 });
        off3.i32()[0] = 6; off3.i32()[1] = 6; off3.i32()[2] = 6;
        Call c3;
        c3.t(act.t).t(w1.t).t(sorted.t).t(off3.t).t(ye.t)
          .i("M", M).i("N", N).i("K", K).i("n_expert", E).i("top_k", TK).s("dtype", "f32");
        REQUIRE_OK(c3.run(*reg, "moe_gemm"));
        CHECK(full_snap == ye.bytes);
    }
}

/* Contract 3: Declared RAD_RANGE ceiling M >> runtime tensor.shape[0] MUST NEVER write past
 * tensor.shape[0] across router_topk, moe_scatter, scale_rows, and sample_topk (#905). */
TEST(declared_m_ceiling_above_tensor_rows_never_overruns_arena_canary) {
    auto backends = host_backends();
    if (backends.empty()) ARTIFACT_MISSING("libref/libavx under " + home() + "/kernels");

    constexpr int64_t live_m = 3, ceiling_m = 512, ne = 8, tk = 2, width = 16, V = 32, K = 4;
    constexpr size_t tail_guard = 4096;

    for (const auto& [bname, reg] : backends) {
        /* 3a. router_topk */
        {
            Buf lg(RAD_F32, { live_m, ne });
            for (int i = 0; i < live_m * ne; ++i) lg.f32()[i] = 0.1f * (float)(i % 11);
            Buf ids(RAD_I32, { live_m, tk }, tail_guard);
            Buf w(RAD_F32, { live_m, tk }, tail_guard);
            Call c;
            c.t(lg.t).t(ids.t).t(w.t)
             .i("M", ceiling_m).i("n_expert", ne).i("top_k", tk).i("norm", 1).s("dtype", "f32");
            const int rc = c.run(*reg, "router_topk");
            if (!(rc == RAD_E_UNSUPPORTED && bname != "libref")) {
                REQUIRE_OK(rc);
                CHECK(ids.range_is_canary((size_t)(live_m * tk) * sizeof(int32_t), tail_guard));
                CHECK(w.range_is_canary((size_t)(live_m * tk) * sizeof(float), tail_guard));
            }
        }
        /* 3b. moe_scatter */
        {
            Buf ids(RAD_I32, { live_m, tk });
            for (int i = 0; i < live_m * tk; ++i) ids.i32()[i] = i % ne;
            Buf sorted(RAD_I32, { live_m * tk }, tail_guard);
            Buf off(RAD_I32, { ne + 1 }, tail_guard);
            Buf cnt(RAD_I32, { ne }, tail_guard);
            Call c;
            c.t(ids.t).t(sorted.t).t(off.t).t(cnt.t)
             .i("M", ceiling_m).i("n_expert", ne).i("top_k", tk);
            const int rc = c.run(*reg, "moe_scatter");
            if (!(rc == RAD_E_UNSUPPORTED && bname != "libref")) {
                REQUIRE_OK(rc);
                CHECK(sorted.range_is_canary((size_t)(live_m * tk) * sizeof(int32_t), tail_guard));
                CHECK(off.range_is_canary((size_t)(ne + 1) * sizeof(int32_t), tail_guard));
                CHECK(cnt.range_is_canary((size_t)ne * sizeof(int32_t), tail_guard));
                CHECK_EQ(off.i32()[ne], (int32_t)(live_m * tk));
            }
        }
        /* 3c. scale_rows */
        {
            Buf x(RAD_F32, { live_m, width });
            Buf sc(RAD_F32, { live_m });
            for (int i = 0; i < live_m * width; ++i) x.f32()[i] = 1.0f + (float)i;
            for (int i = 0; i < live_m; ++i) sc.f32()[i] = 2.0f;
            Buf out(RAD_F32, { live_m, width }, tail_guard);
            Call c;
            c.t(x.t).t(sc.t).tnull().t(out.t)
             .i("M", ceiling_m).i("n", width).s("dtype", "f32");
            const int rc = c.run(*reg, "scale_rows");
            if (!(rc == RAD_E_UNSUPPORTED && bname != "libref")) {
                REQUIRE_OK(rc);
                CHECK(out.range_is_canary((size_t)(live_m * width) * sizeof(float), tail_guard));
                CHECK_NEAR(out.f32()[0], 2.0f, 1e-6);
            }
        }
        /* 3d. sample_topk */
        {
            Buf lg(RAD_F32, { live_m, V });
            for (int i = 0; i < live_m * V; ++i) lg.f32()[i] = 0.05f * (float)i;
            Buf sp = make_sample_params(live_m, (int32_t)K);
            Buf ci(RAD_I32, { live_m, K }, tail_guard);
            Buf cv(RAD_F32, { live_m, K }, tail_guard);
            Call c;
            c.t(lg.t).t(sp.t).t(ci.t).t(cv.t).i("M", ceiling_m).i("n_vocab", V);
            const int rc = c.run(*reg, "sample_topk");
            if (!(rc == RAD_E_UNSUPPORTED && bname != "libref")) {
                REQUIRE_OK(rc);
                CHECK(ci.range_is_canary((size_t)(live_m * K) * sizeof(int32_t), tail_guard));
                CHECK(cv.range_is_canary((size_t)(live_m * K) * sizeof(float), tail_guard));
            }
        }
    }
}

/* Contract 4: Poison floats (NaN incl. idx 0, +Inf, -Inf, subnormals, FLT_MAX, ties) must never
 * cause UB, NaN poisoning, OOB ids, or libref vs libavx divergence across the ENTIRE sampler chain
 * (temp -> topk -> topp/minp/typical/xtc -> pick, argmax, host_ref, and Sampler::check_request). */
TEST(sampler_poison_floats_are_safe_across_full_pipeline_and_match_libref_libavx) {
    Registry r_ref, r_avx;
    if (!load_backend(r_ref, "libref")) ARTIFACT_MISSING("libref under " + home() + "/kernels");
    const bool have_avx = load_backend(r_avx, "libavx");

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -pinf;
    const float fmax = std::numeric_limits<float>::max();
    const float subn = std::numeric_limits<float>::denorm_min();

    constexpr int64_t M = 5, V = 64, K = 8;
    Buf lg(RAD_F32, { M, V });
    for (int64_t r = 0; r < M; ++r)
        for (int64_t c = 0; c < V; ++c)
            lg.f32()[r * V + c] = -10.0f + 0.05f * (float)c;

    /* Row 0: NaNs scattered including element 0; unique peak at 19. */
    lg.f32()[0 * V + 0] = qnan;
    lg.f32()[0 * V + 7] = qnan;
    lg.f32()[0 * V + 19] = 4.5f;
    /* Row 1: +Inf and -Inf mixed with huge finite FLT_MAX*0.5 (stays finite under temp=0.8 so
     * +Inf at 29 remains uniquely maximal without producing (+Inf)-(+Inf) NaN). */
    lg.f32()[1 * V + 3] = ninf;
    lg.f32()[1 * V + 11] = fmax * 0.5f;
    lg.f32()[1 * V + 29] = pinf;
    /* Row 2: exact ties across K boundary (tie-break must prefer lower token ID). */
    for (int64_t c = 0; c < V; ++c) lg.f32()[2 * V + c] = (c % 2 == 0) ? 2.0f : 1.0f;
    /* Row 3: all subnormals and -0.0f. */
    for (int64_t c = 0; c < V; ++c) lg.f32()[3 * V + c] = (c % 2 == 0) ? -0.0f : subn;
    /* Row 4: all NaN (degenerate worst case: must not crash or write OOB ids). */
    for (int64_t c = 0; c < V; ++c) lg.f32()[4 * V + c] = qnan;

    /* 4a. Host reference: host_argmax, CandidateSet::sort_desc, host_softmax, host_pick. */
    CHECK_EQ(host_argmax(lg.f32() + 0 * V, V), 19);
    CHECK_EQ(host_argmax(lg.f32() + 1 * V, V), 29);
    CHECK_EQ(host_argmax(lg.f32() + 2 * V, V), 0);
    for (int64_t r = 0; r < M; ++r) {
        CandidateSet cs;
        cs.from_logits(lg.f32() + r * V, V);
        cs.sort_desc();
        REQUIRE_EQ(cs.size(), (size_t)V);
        if (r == 0) CHECK_EQ(cs.c[0].id, 19);
        if (r == 1) CHECK_EQ(cs.c[0].id, 29);
        if (r == 2) {
            for (int k = 0; k < K; ++k) CHECK_EQ(cs.c[(size_t)k].id, k * 2);
        }
        host_softmax(cs, false);
        for (const Candidate& cand : cs.c) CHECK(!std::isnan(cand.p));
        const int32_t picked = host_pick(cs, 42u, (uint64_t)r);
        if (r == 1) CHECK_EQ(picked, 29);
        if (r < 4) CHECK(picked >= 0 && picked < V);
        else       CHECK(picked >= -1 && picked < V);
    }

    /* 4b. Sampler::check_request must refuse tiny positive temp (< 1e-6) and all non-finites. */
    {
        RadModelMeta meta{};
        RadBuildCtx ctx{};
        ctx.max_tok = 64;
        ctx.max_seqs = 4;
        ctx.max_ctx = 256;
        ctx.world_size = 1;
        Builder b(r_ref, meta, ctx);
        b.set_instances(false);
        SamplerConfig sc;
        sc.n_vocab = sc.n_vocab_local = V;
        sc.max_seqs = 4;
        sc.max_candidates = K;
        Sampler sampler;
        REQUIRE_OK(sampler.declare(&b, sc));
        std::string why;
        for (float bad_t : { -1.0f, 1e-40f, 1e-7f, qnan, pinf, ninf }) {
            SamplingParams sp;
            sp.temp = bad_t;
            CHECK(sampler.check_request(sp, &why) != RAD_OK);
        }
        SamplingParams ok_sp;
        ok_sp.temp = 0.0f;
        CHECK_OK(sampler.check_request(ok_sp, &why));
        ok_sp.temp = 1e-6f;
        CHECK_OK(sampler.check_request(ok_sp, &why));
    }

    /* 4c. Full kernel sampler chain on libref and libavx:
     *     sample_temp -> sample_topk -> sample_minp -> sample_topp -> sample_typical ->
     *     sample_xtc -> sample_pick, plus sample_argmax. */
    struct PipelineOut {
        std::vector<int32_t> topk_ids;
        std::vector<int32_t> argmax_ids;
        std::vector<int32_t> picked_ids;
    };
    auto run_pipeline = [&](Registry& reg, bool require_all, PipelineOut& out) {
        Buf lg_work(RAD_F32, { M, V });
        std::memcpy(lg_work.bytes.data(), lg.bytes.data(), lg.bytes.size());

        Buf sp = make_sample_params(M, (int32_t)K);
        auto* p = reinterpret_cast<RadSampleParams*>(sp.bytes.data());
        for (int64_t r = 0; r < M; ++r) {
            p[r].temp = 0.8f;
            p[r].min_p = 0.05f;
            p[r].top_p = 0.9f;
            p[r].typical_p = 0.95f;
            p[r].xtc_probability = 1.0f;
            p[r].xtc_threshold = 0.1f;
        }

        /* sample_temp (in-place on logits) */
        {
            Call c;
            c.t(lg_work.t).t(sp.t).i("M", M).i("n_vocab", V);
            const int rc = c.run(reg, "sample_temp");
            if (require_all || rc != RAD_E_UNSUPPORTED) REQUIRE_OK(rc);
        }

        /* sample_topk */
        Buf ci(RAD_I32, { M, K }, 128), cv(RAD_F32, { M, K }, 128), tk(RAD_I32, { M }, 128);
        {
            Call ct;
            ct.t(lg_work.t).t(sp.t).t(ci.t).t(cv.t).i("M", M).i("n_vocab", V);
            REQUIRE_OK(ct.run(reg, "sample_topk"));
            CHECK(ci.range_is_canary((size_t)(M * K) * sizeof(int32_t), 128));
            CHECK(cv.range_is_canary((size_t)(M * K) * sizeof(float), 128));
            out.topk_ids.assign(ci.i32(), ci.i32() + M * K);
        }

        /* sample_argmax (on raw logits) */
        {
            Call ca;
            ca.t(lg.t).t(sp.t).t(tk.t).i("M", M).i("n_vocab", V);
            REQUIRE_OK(ca.run(reg, "sample_argmax"));
            CHECK(tk.range_is_canary((size_t)M * sizeof(int32_t), 128));
            out.argmax_ids.assign(tk.i32(), tk.i32() + M);
        }

        /* Downstream narrowing stages (min_p, top_p, typical, xtc) + pick. */
        for (const char* stage : { "sample_minp", "sample_topp", "sample_typical", "sample_xtc" }) {
            Call cs;
            cs.t(ci.t).t(cv.t).t(sp.t).i("M", M).i("n_cand", K);
            const int rc = cs.run(reg, stage);
            if (require_all || rc != RAD_E_UNSUPPORTED) REQUIRE_OK(rc);
            /* Must preserve tail canaries and never corrupt Row 1's +Inf survivor (id 29). */
            CHECK(ci.range_is_canary((size_t)(M * K) * sizeof(int32_t), 128));
            CHECK(cv.range_is_canary((size_t)(M * K) * sizeof(float), 128));
        }

        Buf picked(RAD_I32, { M }, 128);
        {
            Call cp;
            cp.t(ci.t).t(cv.t).t(sp.t).t(picked.t).i("M", M).i("n_cand", K);
            const int rc = cp.run(reg, "sample_pick");
            if (require_all || rc != RAD_E_UNSUPPORTED) {
                REQUIRE_OK(rc);
                CHECK(picked.range_is_canary((size_t)M * sizeof(int32_t), 128));
                out.picked_ids.assign(picked.i32(), picked.i32() + M);
            }
        }
    };

    PipelineOut ref_out;
    run_pipeline(r_ref, /*require_all=*/true, ref_out);
    REQUIRE_EQ(ref_out.topk_ids.size(), (size_t)(M * K));
    REQUIRE_EQ(ref_out.argmax_ids.size(), (size_t)M);
    REQUIRE_EQ(ref_out.picked_ids.size(), (size_t)M);

    /* Row 0: peak 19 MUST win top-1 and argmax, and NaN indices 0 and 7 MUST be excluded. */
    CHECK_EQ(ref_out.topk_ids[0 * K + 0], 19);
    CHECK_EQ(ref_out.argmax_ids[0], 19);
    for (int k = 0; k < K; ++k) {
        CHECK(ref_out.topk_ids[0 * K + k] != 0);
        CHECK(ref_out.topk_ids[0 * K + k] != 7);
    }
    /* Row 1: +Inf at 29 MUST win top-1, argmax, AND survive all narrowing stages into pick! */
    CHECK_EQ(ref_out.topk_ids[1 * K + 0], 29);
    CHECK_EQ(ref_out.argmax_ids[1], 29);
    CHECK_EQ(ref_out.picked_ids[1], 29);
    /* Row 2: even-id ties must break to lowest token IDs. */
    for (int k = 0; k < K; ++k) CHECK_EQ(ref_out.topk_ids[2 * K + k], k * 2);
    CHECK_EQ(ref_out.argmax_ids[2], 0);
    /* Bounds on all emitted IDs across all 5 rows. */
    for (int32_t id : ref_out.topk_ids) CHECK(id >= -1 && id < V);
    for (int64_t r = 0; r < 4; ++r) {
        CHECK(ref_out.argmax_ids[(size_t)r] >= 0 && ref_out.argmax_ids[(size_t)r] < V);
        CHECK(ref_out.picked_ids[(size_t)r] >= 0 && ref_out.picked_ids[(size_t)r] < V);
    }
    CHECK(ref_out.argmax_ids[4] >= -1 && ref_out.argmax_ids[4] < V);
    CHECK(ref_out.picked_ids[4] >= -1 && ref_out.picked_ids[4] < V);

    if (have_avx) {
        PipelineOut avx_out;
        run_pipeline(r_avx, /*require_all=*/false, avx_out);
        REQUIRE_EQ(avx_out.topk_ids.size(), (size_t)(M * K));
        REQUIRE_EQ(avx_out.argmax_ids.size(), (size_t)M);
        for (int64_t r = 0; r < 4; ++r) {
            CHECK_EQ(avx_out.argmax_ids[(size_t)r], ref_out.argmax_ids[(size_t)r]);
            for (int64_t k = 0; k < K; ++k)
                CHECK_EQ(avx_out.topk_ids[(size_t)(r * K + k)], ref_out.topk_ids[(size_t)(r * K + k)]);
            if (!avx_out.picked_ids.empty())
                CHECK_EQ(avx_out.picked_ids[(size_t)r], ref_out.picked_ids[(size_t)r]);
        }
    }
}

/* Contract 5: Zero-vector, subnormal, FLT_MAX, and non-finite (NaN/±Inf) heads in rotated KV
 * codec must never write past row bounds or crash, and finite inputs must roundtrip finite. */
TEST(rotated_kv_codec_handles_zero_subnormal_and_nonfinite_heads_safely) {
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float fmax = std::numeric_limits<float>::max();

    for (int n : { 32, 64, 128, 256 }) {
        for (int bits : { 4, 6 }) {
            const size_t rb = (size_t)rad_kvr_row_bytes(n, bits);
            auto check_row = [&](const std::vector<float>& in, bool require_finite, bool require_zero) {
                std::vector<uint8_t> row(rb + 64, kCanary);
                rad_kvr_put(row.data(), n, bits, 0, in.data());
                for (size_t i = 0; i < 64; ++i) CHECK_EQ(row[rb + i], kCanary);
                std::vector<float> out((size_t)n, 1.0f);
                rad_kvr_get(row.data(), n, bits, 0, out.data());
                if (require_finite) {
                    for (float v : out) {
                        CHECK(std::isfinite(v));
                        if (require_zero) CHECK_EQ(v, 0.0f);
                    }
                }
            };

            check_row(std::vector<float>((size_t)n, 0.0f), true, true);
            check_row(std::vector<float>((size_t)n, std::numeric_limits<float>::denorm_min()), true, false);
            check_row(std::vector<float>((size_t)n, fmax * 0.25f), true, false);
            {
                std::vector<float> nf((size_t)n, 0.5f);
                nf[0] = qnan; nf[1] = pinf; nf[2] = -pinf;
                check_row(nf, false, false);
            }
        }
    }
}

RAD_TEST_MAIN()
