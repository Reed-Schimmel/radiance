/* ernie55_dspark_test.cpp -- static declare/step/schema tests for ERNIE-5.5-Flash's bundled DSpark
 * drafter (rad_block_ernie_dspark.h): the trunk's taps, the context pass, the query pass, the
 * Markov walk with multimax before every argmax, the vocab-sharded argmax under TP, and the
 * refusals. */
#define RAD_ARCH_NO_EXPORTS 1

#include "arch_fakes.h"
#include "plugin_loader.h"

#include "../arch/ernie55/ernie55.cpp"

#include <cmath>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace {

constexpr int64_t kVocab = 201216;

MetaKV dspark_meta() {
    RadModelMeta m{};
    m.n_embd = 4096;
    m.n_layers = 43;
    m.n_vocab = kVocab;
    m.rms_eps = 1e-6f;
    MetaKV kv(m);
    kv.set("hc_mult", "4");
    kv.set("n_routed_experts", "512");
    kv.set("num_experts_per_tok", "10");
    kv.set("moe_latent_size", "2048");
    kv.set("first_k_dense_replace", "1");
    kv.set("index_topk", "2048");
    kv.set("sliding_window", "128");
    kv.set("dspark_block_size", "7");
    kv.set("dspark_markov_rank", "256");
    kv.set("dspark_noise_token_id", "1024");
    kv.set("dspark_target_layer_ids", "[40, 41, 42]");
    return kv;
}

RadBuildCtx dspark_ctx(int rank = 0, int world = 1, int max_spec = 7, int64_t max_tok = 256) {
    RadBuildCtx c{};
    c.rank = rank;
    c.world_size = world;
    c.max_tok = max_tok;
    c.max_seqs = 8;
    c.max_ctx = 4096;
    c.max_spec = max_spec;
    c.kv_dtype = RAD_BF16;
    return c;
}

RadEncoding rad_enc_iqr() {
    RadEncoding e{};
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_add_plane(&e, "codes", RAD_U3, 1, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    const int t = rad_enc_add_table(&e, "trellis", RAD_I8, 1 << 16, 1);
    e.plane[t].block[0] = 128;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    rad_enc_copy_str(e.transform, "fwht128");
    return e;
}

void dspark_encs(RadBuilder& b, bool iqr = false) {
    const auto iq8r = rad_enc_iq8r();
    const auto mx = iqr ? rad_enc_iqr() : rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
    const auto bf16 = rad_enc_plain(RAD_BF16);
    b.encs = {
        { "ffn_gate_up_exps", mx },
        { "ffn_down_exps", mx },
        { "attn_kv_a_rope", bf16 },
        { "attn_comp_proj", bf16 },
        { "attn_idx_wk", bf16 },
        { "ffn_", iq8r },
        { "attn_q_a", iq8r },
        { "attn_q_up", iq8r },
        { "attn_q_b", iq8r },
        { "attn_kv", iq8r },
        { "attn_wo_a", iq8r },
        { "attn_gate", iq8r },
        { "attn_output", iq8r },
        { "attn_idx_wq_b", iq8r },
        { "dspark.feature_proj", iq8r },
    };
}

void check_schemas(const RadBuilder& b, const std::vector<std::unique_ptr<RadCtx>>& ctxs) {
    const LoadedSchemas& lib = loaded_schemas();
    if (lib.ops.empty()) return;
    for (const RecOp& r : b.ops) {
        auto it = lib.ops.find(r.op);
        if (lib.r4d) REQUIRE(it != lib.ops.end());
        if (it == lib.ops.end()) continue;
        const int nw = (int)r.w.size();
        if (it->second.n_tab > 0) CHECK(nw - it->second.w_max >= it->second.n_tab);
        else { CHECK(nw >= it->second.w_req); CHECK(nw <= it->second.w_max); }
    }
    for (const auto& c : ctxs)
        for (const RecIssue& is : c->issues) {
            const RecOp* op = b.op_of(is.op);
            REQUIRE(op);
            auto it = lib.ops.find(op->op);
            if (it == lib.ops.end()) continue;
            if ((int)is.opd.size() < it->second.n_req_operands ||
                (int)is.opd.size() > it->second.n_operands)
                fprintf(stderr, "    %s: %zu operands, schema %d..%d\n", op->op.c_str(),
                        is.opd.size(), it->second.n_req_operands, it->second.n_operands);
            CHECK((int)is.opd.size() >= it->second.n_req_operands);
            CHECK((int)is.opd.size() <= it->second.n_operands);
        }
}

/* The ops a pass issued, by name, from issue `from` on. */
std::vector<std::string> names_from(const RadBuilder& b, const RadCtx& c, size_t from = 0) {
    std::vector<std::string> v;
    for (size_t i = from; i < c.issues.size(); ++i) v.push_back(b.op_of(c.issues[i].op)->op);
    return v;
}

/* The index of the first issue of `name` at or after `from`, or -1. */
long find_issue(const RadBuilder& b, const RadCtx& c, const std::string& name, size_t from = 0) {
    for (size_t i = from; i < c.issues.size(); ++i)
        if (b.op_of(c.issues[i].op)->op == name) return (long)i;
    return -1;
}

const RecKV* find_kv(const RadBuilder& b, const std::string& name, rad_kvgroup* h = nullptr) {
    for (size_t i = 0; i < b.kv_groups.size(); ++i)
        if (b.kv_groups[i].name == name) {
            if (h) *h = (rad_kvgroup)(i + 1);
            return &b.kv_groups[i];
        }
    return nullptr;
}

}  // namespace

TEST(ernie55_dspark_declares_the_block_drafter_its_taps_and_window_group) {
    MetaKV mk = dspark_meta();
    for (int world : { 1, 2, 3, 4, 8 }) {
        const int rank = world > 1 ? 1 : 0;
        RadBuilder b;
        dspark_encs(b);
        RadBuildCtx ctx = dspark_ctx(rank, world);
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

        /* The drafter: a block of 7 rows, each predicting (block = depth), the noise id after
         * the anchor, its 128-key window, its proposal one row a sequence. */
        CHECK_EQ(b.drafter.kind, (int)RAD_DRAFT_BLOCK);
        CHECK_EQ(b.drafter.depth, 7);
        CHECK_EQ(b.drafter.block, (int64_t)7);
        CHECK_EQ(b.drafter.window, (int64_t)128);
        CHECK_EQ(b.drafter.mask_token, 1024);
        CHECK_EQ(b.drafter.proposal_pitch, (int64_t)7);
        const RecBuf* tok = find_b(b, "dspark.tokens");
        REQUIRE(tok);
        CHECK_EQ(b.drafter.proposal, (rad_buf)(tok - b.bufs.data() + 1));
        CHECK_EQ(tok->d.shape[1], 7);

        /* The taps: PERSIST [T, 3 * 4096], one mhc_contract a tapped layer. */
        const RecBuf* taps = find_b(b, "draft_taps");
        REQUIRE(taps);
        CHECK_EQ(taps->d.kind, (int)RAD_BUF_PERSIST);
        CHECK_EQ(taps->d.shape[0], 256);
        CHECK_EQ(taps->d.shape[1], 3 * 4096);
        CHECK_EQ(count_op(b, "mhc_contract"), 3);

        /* Three more H+MoE layers: 40 hca_attn (37 trunk + 3 stages, plus 37 M==1 trunk aliases at
         * TP3), the stages' at ratio 0 in the anchor form, no compressor; 45 latent MoE routers. */
        CHECK_EQ(count_op(b, "hca_attn"), world == 3 ? 77 : 40);
        CHECK_EQ(count_op(b, "hca_compress"), 37);
        CHECK_EQ(count_op(b, "router_ernie_topk"), 45);
        CHECK_EQ(count_op(b, "mhc_head"), 2);
        int anchored = 0;
        for (const RecOp& o : b.ops)
            if (o.op == "hca_attn" && param(&o, "anchor")) {
                ++anchored;
                CHECK_EQ(pint(&o, "anchor"), 1);
                CHECK_EQ(pint(&o, "ratio"), 0);
                CHECK_EQ(pint(&o, "window"), 128);
                CHECK_EQ(pint(&o, "heads"), 64);
            }
        CHECK_EQ(anchored, 3);

        /* The drafter's window group: K | V halves of the 512 latent, window 128, replicated,
         * bound to layers 43, 44, 45. */
        rad_kvgroup kvh = 0;
        const RecKV* kv = find_kv(b, "kv_dspark", &kvh);
        REQUIRE(kv);
        CHECK_EQ(kv->d.kind, (int)RAD_KV_WINDOW);
        CHECK_EQ(kv->d.window, (int64_t)128);
        CHECK_EQ(kv->d.head_dim, (int64_t)256);
        CHECK_EQ(kv->replicated, world != 3); /* TP3: attention-zero rank 2 holds a zero group */
        std::vector<int> bound;
        for (const auto& bd : b.binds)
            if (bd.second == kvh) bound.push_back(bd.first);
        CHECK_EQ(bound.size(), (size_t)3);
        for (int l : { 43, 44, 45 }) CHECK(std::count(bound.begin(), bound.end(), l) == 1);

        /* Collectives: the trunk's 43 (plus 43 M==1 head-alias part_ar at TP3), the query
         * embedding's and the stages' three latent all-reduces; the walk's one gather. At TP3 the
         * trunk's and the stages' attention outputs add one shared all-reduce each. */
        CHECK_EQ(count_op(b, "all_reduce"), world == 3 ? 92 : world > 1 ? 47 : 0);
        CHECK_EQ(count_op(b, "all_gather"), world > 1 ? 1 : 0);

        /* The stages' experts are this rank's expert-parallel window. */
        int64_t eb = 0, ne = 0;
        REQUIRE_EQ(ernie55::ep_split(rank, world, nullptr, &eb, &ne), RAD_OK);
        const std::string ex = "blk.43.ffn_gate_up_exps." + std::to_string(eb) +
                               ".weight";
        CHECK(find_w(b, ex) != nullptr);
        /* markov_w1 replicated whole, markov_w2 row-sharded with the vocabulary. */
        const RecWeight* w1 = find_w(b, "dspark.markov_w1");
        const RecWeight* w2 = find_w(b, "dspark.markov_w2");
        REQUIRE(w1);
        REQUIRE(w2);
        CHECK_EQ(w1->d.shape[0], kVocab);
        CHECK_EQ(w1->d.shape[1], 256);
        CHECK_EQ(w1->d.shard, (int)RAD_SHARD_NONE);
        CHECK_EQ(w2->d.shape[0], kVocab / world);
        CHECK_EQ(w2->d.shard, (int)RAD_SHARD_ROW);
        const RecMap* m1 = find_map(b, "dspark.markov_w1");
        REQUIRE(m1);
        CHECK_EQ(m1->mode, RAD_MAP_TRANSPOSE);
    }
}

TEST(ernie55_dspark_trunk_writes_the_taps_after_layers_40_41_42) {
    MetaKV mk = dspark_meta();
    RadBuilder b;
    dspark_encs(b);
    RadBuildCtx ctx = dspark_ctx();
    REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
    const auto& m = *ernie55::models[0];
    auto trunk = kit(b, { 8, 8 }, {});
    auto ctxs = run_passes(b, ernie55::step, { trunk.get() });
    const RadCtx& c = *ctxs[0];
    const rad_buf taps = m.taps;
    int seen = 0;
    for (size_t i = 0; i < c.issues.size(); ++i) {
        const RecIssue& is = c.issues[i];
        if (b.op_of(is.op)->op != "mhc_contract") continue;
        REQUIRE(seen < 3);
        const int layer = 40 + seen;
        /* Right after the layer's ffn write (its mhc_post into the stream row h0), reading h0. */
        REQUIRE(i > 0);
        CHECK_EQ(c.issues[i - 1].op, m.layers[(size_t)layer].ffn_hc.op_post);
        CHECK_EQ(is.op, m.op_tap[seen]);
        CHECK_EQ(is.opd[0].handle, m.h0);
        CHECK_EQ(is.opd[0].rows, (int64_t)16);
        /* Into its 4096-wide column slice of the taps, tap order 40, 41, 42. */
        CHECK_EQ(is.opd[1].handle, taps);
        CHECK_EQ(is.opd[1].offset, (int64_t)seen * 4096);
        CHECK_EQ(is.opd[1].cols, (int64_t)4096);
        ++seen;
    }
    CHECK_EQ(seen, 3);
    CHECK_PASSES(b, ctxs);

    /* Without speculation there is no drafter and no tap. */
    RadBuilder b0;
    dspark_encs(b0);
    RadBuildCtx c0 = dspark_ctx(0, 1, 0);
    REQUIRE_EQ(ernie55::declare(&b0, mk.meta(), &c0), RAD_OK);
    CHECK_EQ(count_op(b0, "mhc_contract"), 0);
    CHECK(find_b(b0, "draft_taps") == nullptr);
    CHECK_EQ(b0.drafter.kind, 0);
    CHECK(find_kv(b0, "kv_dspark") == nullptr);
}

TEST(ernie55_dspark_context_pass_projects_the_taps_into_every_stage_window) {
    MetaKV mk = dspark_meta();
    RadBuilder b;
    dspark_encs(b);
    RadBuildCtx ctx = dspark_ctx();
    REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
    const auto& m = *ernie55::models[0];
    rad_kvgroup kvh = 0;
    REQUIRE(find_kv(b, "kv_dspark", &kvh));
    auto trunk = kit(b, { 8, 8 }, {});
    auto cp = context_pass(b, *trunk);
    auto ctxs = run_passes(b, ernie55::step, { trunk.get(), cp.get() });
    const RadCtx& c = *ctxs[1];
    const std::vector<std::string> want = {
        "had_quant_act_i8g", "gemm_nt_q", "rmsnorm", "had_quant_act_i8g",
        "gemm_nt_q", "rmsnorm", "rope", "kv_store",
        "gemm_nt_q", "rmsnorm", "rope", "kv_store",
        "gemm_nt_q", "rmsnorm", "rope", "kv_store",
    };
    CHECK_EQ(join(names_from(b, c)), join(want));
    /* The taps' codes: the whole [T, 12288] row at rotated int8 group 256. */
    const RecOp* fq = b.op_of(c.issues[0].op);
    CHECK_EQ(pint(fq, "n"), 3 * 4096);
    CHECK_EQ(pint(fq, "group"), rad::arch::RAD_I8_GROUP_WIDE);
    CHECK_EQ(c.issues[0].opd[0].handle, m.taps);
    CHECK_EQ(c.issues[0].opd[0].rows, (int64_t)16);
    /* feature_projection [4096, 12288] IQ8R, then feature_norm into the layer input. */
    const RecOp* fp = b.op_of(c.issues[1].op);
    CHECK_EQ(pint(fp, "N"), 4096);
    CHECK_EQ(pint(fp, "K"), 3 * 4096);
    CHECK_EQ(c.issues[2].opd[1].handle, m.ds.w_fnorm);
    CHECK_EQ(c.issues[2].opd[2].handle, m.act.x);
    for (int s = 0; s < 3; ++s) {
        const size_t at = 4 + (size_t)s * 4;
        /* Each stage's own linear_kv_proj and kv_layernorm, the stage rope at the context rows'
         * positions, the store through the drafter group's slot mapping into layer 43 + s. */
        CHECK_EQ(c.issues[at].op, m.ds.st[s].hca.kv_proj.op);
        CHECK_EQ(c.issues[at + 1].opd[1].handle, m.ds.st[s].hca.w_kv_norm);
        const RecOp* rp = b.op_of(c.issues[at + 2].op);
        CHECK(std::fabs(pflt(rp, "theta") - 8000000.0) < 1e-3);
        CHECK(param(rp, "yarn_factor") == nullptr);
        CHECK_EQ(pint(rp, "rotary_offset"), 448);
        CHECK_EQ(pint(rp, "rotary_dim"), 64);
        CHECK_EQ(pstr(rp, "mode"), std::string("gptj"));
        CHECK_EQ(c.issues[at + 2].opd[1].raw, (void*)cp->b.positions);
        const RecIssue& st = c.issues[at + 3];
        CHECK_EQ(st.opd[2].raw, (void*)cp->b.kv[kvh - 1].slot_mapping);
        CHECK_EQ(st.opd[3].kind, (uint8_t)RAD_OPK_KV);
        CHECK_EQ(st.opd[3].handle, kvh);
        CHECK_EQ(st.opd[3].offset, (int64_t)(43 + s));
    }
    CHECK_PASSES(b, ctxs);
}

/* The query pass: the target's embedding as four streams, three stages in the trunk layer's
 * order, the drafter's contraction and norm, the target's head over every row, then the walk. */
TEST(ernie55_dspark_query_pass_runs_three_stages_and_the_walk_in_order) {
    MetaKV mk = dspark_meta();
    for (int world : { 1, 2, 3, 4 }) {
        const int rank = world > 1 ? 1 : 0;
        RadBuilder b;
        dspark_encs(b);
        RadBuildCtx ctx = dspark_ctx(rank, world);
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& m = *ernie55::models[rank];
        const int64_t Vs = kVocab / world;
        auto trunk = kit(b, { 8, 8 }, {});
        auto cp = context_pass(b, *trunk);
        auto qp = query_pass(b, 2, 7, 7);
        auto ctxs = run_passes(b, ernie55::step, { trunk.get(), cp.get(), qp.get() }, rank, world);
        const RadCtx& c = *ctxs[2];
        const std::vector<std::string> v = names_from(b, c);

        /* Embedding (+ its exact all-reduce), broadcast into the four streams via hc_enter. */
        size_t p = 0;
        CHECK_EQ(v[p++], std::string("embed_lookup"));
        if (world > 1) CHECK_EQ(v[p++], std::string("all_reduce"));
        CHECK_EQ(v[p++], std::string("hc_enter"));
        /* Each stage: mhc_pre_rmsnorm_had_quant_i8g, ..., the anchor-form hca_attn, ...,
         * mhc_post, mhc_pre_rmsnorm_had_quant_i8g, the latent MoE, mhc_post. */
        for (int s = 0; s < 3; ++s) {
            const auto& st = m.ds.st[s];
            const long pre = find_issue(b, c, "mhc_pre_rmsnorm_had_quant_i8g", p);
            REQUIRE(pre >= 0);
            CHECK_EQ(c.issues[(size_t)pre].op, st.attn_hc.op_pre_nq);
            const long at = find_issue(b, c, "hca_attn", (size_t)pre);
            REQUIRE(at >= 0);
            const RecIssue& ai = c.issues[(size_t)at];
            CHECK_EQ(ai.op, st.hca.op_attn);
            CHECK_EQ(ai.opd.size(), (size_t)10);
            CHECK_EQ(ai.opd[1].kind, (uint8_t)RAD_OPK_NONE);   /* no compressed entries */
            CHECK_EQ(ai.opd[2].kind, (uint8_t)RAD_OPK_NONE);
            CHECK_EQ(ai.opd[3].offset, (int64_t)(43 + s));     /* the drafter window's layer */
            CHECK(ai.opd[5].raw != nullptr);                     /* its seqused (raw_used) */
            /* The block's K is stored before the attention reads it. */
            const long store = find_issue(b, c, "kv_store", (size_t)pre);
            CHECK(store >= 0 && store < at);
            const long post = find_issue(b, c, world == 3 ? "ar_mhc_post" : "mhc_post", (size_t)at);
            REQUIRE(post >= 0);
            CHECK_EQ(c.issues[(size_t)post].op, world == 3 ? m.ds.op_attn_ar_post : st.attn_hc.op_post);
            const long topk = find_issue(b, c, "router_ernie_topk", (size_t)post);
            REQUIRE(topk >= 0);
            CHECK_EQ(c.issues[(size_t)topk].op, st.moe.op_topk);
            const long fpost = find_issue(b, c, "mhc_post", (size_t)topk);
            REQUIRE(fpost >= 0);
            CHECK_EQ(c.issues[(size_t)fpost].op, st.ffn_hc.op_post);
            int64_t want_eb = 0, want_ne = 0;
            REQUIRE_EQ(ernie55::ep_split(rank, world, nullptr, &want_eb, &want_ne), RAD_OK);
            CHECK_EQ(st.moe.cfg.expert_base, want_eb);
            CHECK_EQ(st.moe.cfg.n_expert, want_ne);
            p = (size_t)fpost + 1;
        }
        CHECK_EQ(v[p++], std::string("mhc_head"));
        CHECK_EQ(c.issues[p - 1].op, m.ds.op_contract);
        CHECK_EQ(v[p++], std::string("rmsnorm"));
        CHECK_EQ(c.issues[p - 1].opd[1].handle, m.ds.w_norm);
        CHECK_EQ(v[p++], std::string("gather_rows"));
        CHECK_EQ(v[p++], std::string("logits_gemm"));
        const RecIssue& head = c.issues[p - 1];
        CHECK_EQ(head.opd[1].handle, m.head);            /* the target's lm_head */
        CHECK_EQ(head.opd[0].rows, (int64_t)14);         /* every row of both blocks */
        CHECK_EQ(head.opd[2].handle, m.ds.dlog);
        CHECK_EQ(head.opd[2].rows, (int64_t)14);
        CHECK_EQ(b.bufs[(size_t)m.ds.dlog - 1].d.shape[1], Vs);

        /* Fused Markov walk: key buffer fill, 7 dspark_walk_step calls (with all_gather between
         * steps under TP) carrying multimax + sharded markov_w2, plus the final step-7 merge. */
        CHECK_EQ(v[p++], std::string("fill"));
        for (int64_t i = 0; i < 7; ++i) {
            CHECK_EQ(v[p++], std::string("dspark_walk_step"));
            const RecIssue& ws = c.issues[p - 1];
            CHECK_EQ(ws.op, m.ds.op_wstep[i]);
            const RecOp* wo = b.op_of(ws.op);
            CHECK_EQ(pint(wo, "step"), i);
            CHECK_EQ(pint(wo, "rank"), 256);
            CHECK_EQ(pint(wo, "succ_sharded"), 1);
            CHECK_EQ(ws.opd[0].handle, m.ds.dlog);
            CHECK_EQ(ws.opd[3].handle, m.ds.w_mk1);
            CHECK_EQ(ws.opd[4].handle, m.ds.w_mk2);
            CHECK_EQ(ws.opd[6].handle, m.ds.tokens);
            CHECK_EQ(ws.opd[7].handle, m.mm_r);
            CHECK_EQ(ws.opd[8].handle, m.mm_t);
            if (world > 1) {
                CHECK_EQ(v[p++], std::string("all_gather"));
                CHECK_EQ(pint(b.op_of(c.issues[p - 1].op), "row"), 4);
            }
        }
        CHECK_EQ(v[p++], std::string("dspark_walk_step"));
        CHECK_EQ(c.issues[p - 1].op, m.ds.op_wstep[7]);
        CHECK_EQ(p, v.size());
        CHECK_EQ(count_issued(v, "dspark_walk_step"), 8);
        CHECK_EQ(count_issued(v, "hc_enter"), 1);
        CHECK_EQ(count_issued(v, "mhc_pre_rmsnorm_had_quant_i8g"), 6);
        CHECK_EQ(count_issued(v, "rmsnorm_had_quant_i8g"), 6);
        CHECK_EQ(count_issued(v, "all_gather"), world > 1 ? 7 : 0);
        CHECK_EQ(count_issued(v, "ar_mhc_post"), world == 3 ? 3 : 0);
        /* At TP3 (T <= 32), the 3 stage attention all_reduces fuse into ar_mhc_post. */
        CHECK_EQ(count_issued(v, "all_reduce"), world > 1 ? 4 : 0);

        CHECK_PASSES(b, ctxs);
        check_schemas(b, ctxs);
    }

    /* Fallback path when dspark_walk_step is undeclared: preserves multimax before every argmax. */
    for (int world : { 1, 3 }) {
        const int rank = world > 1 ? 1 : 0;
        RadBuilder b;
        dspark_encs(b);
        b.undeclared.insert("dspark_walk_step");
        b.undeclared.insert("ar_mhc_post");
        b.undeclared.insert("hc_enter");
        b.undeclared.insert("mhc_pre_rmsnorm_had_quant_i8g");
        b.undeclared.insert("rmsnorm_had_quant_i8g");
        RadBuildCtx ctx = dspark_ctx(rank, world);
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
        const auto& m = *ernie55::models[rank];
        const int64_t Vs = kVocab / world;
        auto trunk = kit(b, { 8, 8 }, {});
        auto cp = context_pass(b, *trunk);
        auto qp = query_pass(b, 2, 7, 7);
        auto ctxs = run_passes(b, ernie55::step, { trunk.get(), cp.get(), qp.get() }, rank, world);
        const RadCtx& c = *ctxs[2];
        const std::vector<std::string> v = names_from(b, c);
        size_t p = (size_t)find_issue(b, c, "logits_gemm", 0) + 1;
        for (int64_t i = 0; i < 7; ++i) {
            if (i == 0) {
                CHECK_EQ(v[p++], std::string("embed_lookup"));
                CHECK_EQ(v[p++], std::string("gather_rows"));
            } else {
                CHECK_EQ(v[p++], std::string("embed_lookup"));
            }
            CHECK_EQ(v[p++], std::string("logits_gemm"));
            CHECK_EQ(v[p++], std::string("add"));
            CHECK_EQ(c.issues[p - 1].opd[0].offset, i * Vs);
            CHECK_EQ(v[p++], std::string("multimax"));
            CHECK_EQ(v[p++], std::string("cast"));
            CHECK_EQ(v[p++], std::string("row_topk"));
            if (world > 1) CHECK_EQ(v[p++], std::string("all_gather"));
            CHECK_EQ(v[p++], std::string("pair_argmax"));
            if (world > 1 && i + 1 < 7) CHECK_EQ(v[p++], std::string("pair_argmax"));
        }
        CHECK_EQ(p, v.size());
        CHECK_EQ(count_issued(v, "multimax"), 7);
        CHECK_EQ(count_issued(v, "all_reduce"), world == 3 ? 7 : 0);
        CHECK_EQ(m.ds.op_wstep[0], (rad_op)0);
        CHECK_PASSES(b, ctxs);
        check_schemas(b, ctxs);
    }
}

/* lint and schemas over a mixed trunk step (a prefill chunk beside verifies) and its passes, at
 * every world. */
TEST(ernie55_dspark_lint_is_clean_over_trunk_context_and_query_passes) {
    MetaKV mk = dspark_meta();
    for (int world : { 1, 2, 3, 4, 8 }) {
        const int rank = world > 1 ? world - 1 : 0;
        RadBuilder b;
        dspark_encs(b);
        RadBuildCtx ctx = dspark_ctx(rank, world);
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
        for (const auto& shape : { std::vector<int>{ 8 }, std::vector<int>{ 8, 8, 8 } }) {
            auto trunk = kit(b, shape, { 33 });
            auto cp = context_pass(b, *trunk);
            auto qp = query_pass(b, (int64_t)shape.size(), 7, 7);
            auto ctxs = run_passes(b, ernie55::step, { trunk.get(), cp.get(), qp.get() }, rank,
                                   world);
            CHECK_PASSES(b, ctxs);
            check_schemas(b, ctxs);
        }
    }
}

/* The stages rotate with plain RoPE at rope_theta 8e6 and no YaRN (rad_block_ernie_dspark.h,
 * THE DRAFT ROPE), the trunk's HCA layers with their YaRN rope at 160000. */
TEST(ernie55_dspark_stages_rotate_with_plain_rope_at_rope_theta) {
    MetaKV mk = dspark_meta();
    RadBuilder b;
    dspark_encs(b);
    RadBuildCtx ctx = dspark_ctx();
    REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
    const auto& m = *ernie55::models[0];
    for (int s = 0; s < 3; ++s)
        for (rad_op h : { m.ds.st[s].hca.op_q_rope, m.ds.st[s].hca.op_k_rope,
                          m.ds.st[s].hca.op_o_rope }) {
            const RecOp* o = b.op_of(h);
            CHECK(std::fabs(pflt(o, "theta") - 8000000.0) < 1e-3);
            CHECK(param(o, "yarn_factor") == nullptr || pflt(o, "yarn_factor") == 0.0);
        }
}

TEST(ernie55_dspark_refuses_other_depths_configs_and_a_short_step) {
    {
        MetaKV mk = dspark_meta();
        for (int depth : { 1, 3, 6, 8 }) {
            RadBuilder b;
            dspark_encs(b);
            RadBuildCtx ctx = dspark_ctx(0, 1, depth);
            CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, mk.meta(), &ctx); }),
                     RAD_E_UNSUPPORTED);
        }
    }
    const struct {
        const char* key;
        const char* val;
    } bad[] = { { "dspark_block_size", "8" }, { "dspark_markov_rank", "128" },
                { "dspark_noise_token_id", "5" }, { "dspark_target_layer_ids", "[39, 40, 41]" },
                { "dspark_target_layer_ids", "[40, 41]" } };
    for (const auto& k : bad) {
        MetaKV mk = dspark_meta();
        mk.set(k.key, k.val);
        RadBuilder b;
        dspark_encs(b);
        RadBuildCtx ctx = dspark_ctx();
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    {
        /* A checkpoint config with no bundled drafter. */
        MetaKV mk = dspark_meta();
        mk.drop("dspark_block_size");
        RadBuilder b;
        dspark_encs(b);
        RadBuildCtx ctx = dspark_ctx();
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
        RadArchProbe p{};
        CHECK_EQ(ernie55::probe(mk.meta(), &p), RAD_OK);
        CHECK_EQ(p.draft_depth, 0);
        CHECK_EQ(p.draft_depth_fixed, 0);
    }
    {
        /* A container holding the trunk and no model.mtp.* tensors. */
        MetaKV mk = dspark_meta();
        RadBuilder b;
        dspark_encs(b);
        b.encs.erase(b.encs.end() - 1);
        b.encs.push_back({ "token_embd", rad_enc_plain(RAD_BF16) });
        RadBuildCtx ctx = dspark_ctx();
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    {
        /* A step too short for one block. */
        MetaKV mk = dspark_meta();
        RadBuilder b;
        dspark_encs(b);
        RadBuildCtx ctx = dspark_ctx(0, 1, 7, 6);
        CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, mk.meta(), &ctx); }),
                 RAD_E_UNSUPPORTED);
    }
    {
        MetaKV mk = dspark_meta();
        RadArchProbe p{};
        CHECK_EQ(ernie55::probe(mk.meta(), &p), RAD_OK);
        CHECK_EQ(p.draft_depth, 7);
        CHECK_EQ(p.draft_depth_fixed, 1);
        CHECK_EQ(p.shape_probe_ok, 1);
    }
    {
        /* A query pass whose rows are not seven a sequence fails the step by name. */
        MetaKV mk = dspark_meta();
        RadBuilder b;
        dspark_encs(b);
        RadBuildCtx ctx = dspark_ctx();
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
        auto qp = query_pass(b, 2, 8, 8);
        auto ctxs = run_passes(b, ernie55::step, { qp.get() });
        CHECK(!ctxs[0]->step_fail.empty());
    }
}

TEST(ernie55_dspark_tp3_attn_zero_skips_rank2_context_and_reduces_stage_attn) {
    /* TP3 is always an attention world of 2: rank 2 is attention-zero. */
    MetaKV mk = dspark_meta();

    for (int rank = 0; rank < 3; ++rank) {
        RadBuilder b;
        dspark_encs(b);
        RadBuildCtx ctx = dspark_ctx(rank, 3);
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

        const RecKV* dk = find_kv(b, "kv_dspark");
        REQUIRE(dk);
        CHECK(!dk->replicated);
        CHECK_EQ(dk->zero, rank == 2);

        auto trunk = kit(b, { 8, 8 }, {});
        auto cp = context_pass(b, *trunk);
        auto qp = query_pass(b, 2, 7, 7);
        auto ctxs = run_passes(b, ernie55::step, { trunk.get(), cp.get(), qp.get() }, rank, 3);
        CHECK_PASSES(b, ctxs);
        check_schemas(b, ctxs);

        if (rank == 2) {
            CHECK_EQ(ctxs[1]->issues.size(), (size_t)0); /* context pass is a no-op on rank 2 */
            const std::vector<std::string> qv = names_from(b, *ctxs[2]);
            CHECK_EQ(count_issued(qv, "fill"), 4); /* 3 y-fills + 1 walk keys fill */
            CHECK_EQ(count_issued(qv, "ar_mhc_post"), 3);
            CHECK_EQ(count_issued(qv, "all_reduce"), 4); /* 1 embed + 3 stage moe */
        } else {
            CHECK(ctxs[1]->issues.size() > 0);
            const std::vector<std::string> qv = names_from(b, *ctxs[2]);
            CHECK_EQ(count_issued(qv, "fill"), 1); /* walk keys fill */
            CHECK_EQ(count_issued(qv, "ar_mhc_post"), 3);
            CHECK_EQ(count_issued(qv, "all_reduce"), 4);
        }

        /* Past T = 32 (S = 5 -> T = 35), ar_mhc_post falls back to separate all_reduce + mhc_post. */
        auto qp5 = query_pass(b, 5, 7, 7);
        auto ctxs5 = run_passes(b, ernie55::step, { qp5.get() }, rank, 3);
        CHECK_PASSES(b, ctxs5);
        check_schemas(b, ctxs5);
        const std::vector<std::string> qv5 = names_from(b, *ctxs5[0]);
        CHECK_EQ(count_issued(qv5, "ar_mhc_post"), 0);
        CHECK_EQ(count_issued(qv5, "all_reduce"), 7);
    }
}

TEST(ernie55_dspark_tp3_attn_shard_joins_rank2_part_collectives) {
    MetaKV mk = dspark_meta();
    for (int rank = 0; rank < 3; ++rank) {
        RadBuilder b;
        dspark_encs(b);
        RadBuildCtx ctx = dspark_ctx(rank, 3);
        ctx.attn_shard = 1;
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);

        auto trunk = kit(b, { 8, 8 }, {});
        auto cp = context_pass(b, *trunk);
        auto qp = query_pass(b, 2, 7, 7);
        auto ctxs = run_passes(b, ernie55::step, { trunk.get(), cp.get(), qp.get() }, rank, 3);
        CHECK_PASSES(b, ctxs);
        check_schemas(b, ctxs);

        const std::vector<std::string> qv = names_from(b, *ctxs[2]);
        /* 4 baseline + 3 stage part_ar on every rank (the 3 attn ar fused into ar_mhc_post). */
        CHECK_EQ(count_issued(qv, "ar_mhc_post"), 3);
        CHECK_EQ(count_issued(qv, "all_reduce"), 7);
        if (rank == 2) {
            CHECK_EQ(ctxs[1]->issues.size(), (size_t)0);
            CHECK_EQ(count_issued(qv, "fill"), 7); /* 3 y-fills + 3 part-fills + 1 walk keys fill */
        }
    }
}

TEST(ernie55_dspark_stages_take_the_int8_arm_with_iqr_experts) {
    MetaKV mk = dspark_meta();
    for (int world : { 1, 2 }) {
        const int rank = world - 1;
        RadBuilder b;
        dspark_encs(b, true);
        RadBuildCtx ctx = dspark_ctx(rank, world);
        REQUIRE_EQ(ernie55::declare(&b, mk.meta(), &ctx), RAD_OK);
        CHECK_EQ(count_op(b, "quant_act_fp8"), 0);
        int routed = 0;
        for (const RecOp& o : b.ops)
            if (o.op == "moe_gemm_q") {
                CHECK_EQ(pstr(&o, "dtype"), std::string("i8a8h"));
                ++routed;
            }
        CHECK_EQ(routed, 2 * (42 + 3));
        auto trunk = kit(b, { 8, 8 }, { 33 });
        auto cp = context_pass(b, *trunk);
        auto qp = query_pass(b, 2, 7, 7);
        auto ctxs = run_passes(b, ernie55::step, { trunk.get(), cp.get(), qp.get() }, rank, world);
        CHECK_PASSES(b, ctxs);
    }
    /* A drafter stage left MXFP4 under IQR trunk experts is refused. */
    RadBuilder b;
    dspark_encs(b, true);
    b.encs.insert(b.encs.begin(), { "blk.44.ffn_gate_up_exps", rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32) });
    RadBuildCtx ctx = dspark_ctx(0, 1);
    CHECK_EQ(stderr_of_rc([&] { return ernie55::declare(&b, mk.meta(), &ctx); }), RAD_E_DTYPE);
}

RAD_TEST_MAIN()
