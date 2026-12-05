/* raon1mini -- KRAFTON Raon-1-mini (`model_type: raon1_mini`, the GGUF's `general.architecture`
 * is `raon1`; a GGUF through rad-convert takes --arch raon1mini) from its MXFP8 release: four
 * Raon_mHC residual streams over 18 RDA (Raon Delta Attention) and 7 gated NoPE-MLA layers,
 * 128 experts at top-6 under sigmoid routing with a selection-only correction bias and one
 * gated shared expert, capped SiTU products in the experts and the lead layer's dense MLP,
 * every other weight served as the container stores it.
 *
 * The blocks live in arch/common (installed as <arch/...>), one a file:
 *
 *   rad_block_raon_rda.h    RaonRda/RdaState  the 18 RDA layers, the recurrence their core
 *   rad_block_raon_mla.h    RaonMlaBF16       the 7 gated MLA layers, no indexer and no RoPE
 *   rad_block_raon_mhc.h    RaonMhc           the four-stream residual read and write
 *   rad_block_mlp_q.h       MlpQ              the lead layer's dense SiTU MLP
 *   rad_block_moe_q.h       MoeQ              the 24 routed layers, sigmoid router, 1 shared
 *
 * This plugin serves the released checkpoint in four containers. As a plain bf16 container
 * (the release's own numbers, the baseline the quantised containers are measured against): the
 * bf16 recipe (data/recipes/raon-1-mini-bf16.recipe) casts the routed experts out of the
 * release's MXFP8 -- exact, an e4m3 code at an e8m0 power-of-two scale is a bf16 number -- and
 * every other tensor is already bf16; the linears read the bf16 planes (Geom::w_bf16). As the
 * rotated-int8 TRUNK container (raon-1-mini-trunk-iq8r.recipe): the RDA and MLA projections and
 * the dense and shared MLP linears read their trunk linears' encodings (LinearQ,
 * encoding-driven) and the shared activation planes carry the int8 pair only when the recipe
 * quantises the trunk; the routed experts stay bf16, and the capped SiTU is the bf16 plane only
 * (GateQuant has no quantised form), so the dense, the shared and the routed experts all keep
 * the caps, their down projections reading the plane. As the rotated-int8 EXPERTS container
 * (raon-1-mini-experts-iq8r.recipe) the checkpoint is first padded to 1152 (tools/pad_tp.py
 * --moe-ffn: zero rows of gate and up, zero columns of down -- exact, the padded components
 * compute 0 and down's zero columns read 0), the release width 1088 tiling no 128-column scale
 * group, and the experts' gate|up and down projections are stored rotated int8, served at
 * i8a8h: the block quantises the experts' input (had_quant_act_i8g, into the wire's `hr` pair)
 * and the gated product (gated_had_quant_i8g, into `eff`'s). The product must be plain SiLU
 * there -- GateQuant has no quantised SiTU form, the codes feed the down GEMM -- so the caps
 * (4.0 / 25.0) live where the product stays the bf16 plane: the lead layer's dense MLP and the
 * shared expert, which keep them in every container, their down projections reading the plane.
 * As the IQR-V4 EXPERTS container (raon-1-mini-experts-iqr-v4.recipe) the same 1152-padded
 * checkpoint stores the experts' gate|up and down projections as the computed trellis of the
 * same rotated-int8 grid -- a tail-biting 2^16-state trellis down each column, four bits a
 * weight under one f32 scale a row and one a 128-K block (the `trellis.mad` constants plane,
 * rad_block_moe_q.h's format 11) -- fitted by GPTQ against the calibration Hessians. The block
 * decodes the trellis where the grouped GEMM reads it (moe_gemm_q, libr4d's moe_gemm_iqr), at
 * i8a8h over the same rotated int8 activations as the IQ8_R container: the wire's `hr` and
 * `eff` int8 pairs serve both, and nothing in the step changes.
 *
 * This file declares the buffers the blocks share, places the blocks and issues the step's
 * order. Declaration order is liveness (the buffer plan takes lifetimes from it) and the issue
 * order is the recorded pass, so both are kept as they read here. This plugin uses only the
 * public ABI and the installed common headers. Single rank: the RDA block runs single rank
 * (rad_block_raon_rda.h), and tensor parallelism is a later pass.
 */
#include <arch/rad_block_raon_rda.h>
#include <arch/rad_block_raon_mla.h>
#include <arch/rad_block_raon_mhc.h>
#include <arch/rad_block_mlp_q.h>
#include <arch/rad_block_moe_q.h>
#include "dflash2.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace raon1mini {
using namespace rad::arch;

/* The released geometry (config.json): 25 layers, hidden 2560, 40 heads,
 * head dim 128, vocab 259840, the lead layer dense at 12032, MLA q_lora 576 / kv_lora 512 /
 * qk 128+64 / v 128, 128 experts at top-6 of 1088 with one shared, four mHC streams. The
 * 1-based layer mask is read from the checkpoint's rda_config (the load assert lives in
 * declare): MLA at {4,8,12,16,20,24,25}, RDA the complement. */
static const int64_t kLayers = 25, kEmb = 2560, kHeads = 40, kHead = 128, kWidth = 5120,
                    kRank = 128, kVocab = 259840, kDenseFF = 12032, kQLora = 576, kKV = 512,
                    kNNope = 128, kNPe = 64, kV = 128, kExperts = 128, kTopK = 6, kExpFF = 1088,
                    kStreams = 4, kManifold = kStreams * kEmb;

struct Layer {
    bool mla = false;
    RaonMhc attn_hc{}, ffn_hc{};
    NormQuant norm{};  /* RDA layers only; the MLA block carries its own fold */
    RaonRda rda{};     /* RDA layers only */
    RaonMlaBF16 mla_b{};
    MlpQ dense{};      /* layer 0 */
    MoeQ moe{};        /* layers 1..24 */
};
struct Model {
    Names nm{};
    Geom g{};
    RaonMlaBF16::Config mla_c{};
    RdaState::Config rda_c{};
    RaonMhc::Config mhc_c{};
    std::vector<bool> mla_mask{};
    /* The expert intermediate the container stores, probed from layer 1's down projections after
     * name mapping (rad_weight_encoding); the raw release stores 1088 and a bf16 container needs
     * no padding, so the stored width is the served width. */
    int64_t exp_ff = kExpFF, sh_ff = kExpFF;
    double situ_gate = 4.0, situ_up = 25.0;
    std::vector<MoeQ::Src> moe_src;
    std::vector<Layer> layers;
    rad_kvgroup kv_mla = 0, kv_state = 0, kv_conv = 0;
    /* The streams and the step's stream-wide buffers. */
    rad_buf h0 = 0, h1 = 0, x = 0, y = 0, hpre = 0, hpost = 0, hres = 0, final_hidden = 0,
            logit_input = 0, logits = 0;
    ActQ act{};
    /* The blocks' wires: one set of activations, shared by every layer of a kind. */
    RaonRda::Wire rw{};
    RaonMlaBF16::Wire aw{};
    MlpQ::Wire dw{};
    MoeQ::Wire mw{};
    rad_weight token = 0, head = 0, final_gain = 0;
    rad_op embed = 0, expand = 0, contract = 0, norm = 0, gather = 0, head_op = 0;
    /* ---- the DFlash2 drafter (arch/raon1mini/dflash2.h), declared only when the container
     * carries one (draft.architectures names it) and the deployment speculates: the four mHC
     * streams of each tapped layer, copied by the trunk into `taps.src`, read by the drafter's
     * context pass as the fc's twenty columns. */
    bool        have_df2 = false;
    Dflash2     df2{};
    Dflash2::Wire df2w{};
    RaonTaps    taps{};
    rad_kvgroup kv_draft = 0;
};
static std::unique_ptr<Model> models[MAX_SLOTS];
static thread_local std::unique_ptr<Model> probe_model;

static int64_t cfg(const RadModelMeta* m, const char* key, int64_t fallback) {
    const char* v = rad_meta_gets(m, key, nullptr);
    return v ? std::strtoll(v, nullptr, 10) : fallback;
}
static double cfg_f(const RadModelMeta* m, const char* key, double fallback) {
    const char* v = rad_meta_gets(m, key, nullptr);
    return v ? std::strtod(v, nullptr) : fallback;
}
static rad_op copy(RadBuilder* b, const Geom& g, rad_buf x, rad_buf y) {
    return cast_op(b, g.max_tok, kEmb, "bf16", "bf16", x, y);
}
static rad_op norm(RadBuilder* b, const Geom& g, rad_weight w, rad_buf x, rad_buf y) {
    return rw(b,
              RAD_OP(b, "rmsnorm",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmb),
                                RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                     RAD_WEIGHTS(w)),
              { x }, { y });
}

/* The 1-based layer mask from the checkpoint's rda_config (flatten_json spells an array
 * space-separated). The off-by-one loads clean and runs silently wrong, so the released
 * invariants are asserted at load -- the last MLA layer is the last layer, and the RDA
 * layers are exactly the complement. */
static int read_mask(const RadModelMeta* m, std::vector<bool>* mla, std::string* why) {
    const char* s = rad_meta_gets(m, "rda_config.mla_layers", nullptr);
    if (!s || !*s) {
        *why = "no rda_config.mla_layers in the config; the RDA/MLA schedule is read, not derived";
        return RAD_E_FORMAT;
    }
    std::vector<bool> rda(kLayers, false);
    std::istringstream in(s);
    int64_t idx;
    int n = 0;
    while (in >> idx) {
        if (idx < 1 || idx > kLayers || (*mla)[idx - 1]) {
            *why = "rda_config.mla_layers names layer " + std::to_string(idx) + " twice or out of "
                   "1.." + std::to_string(kLayers);
            return RAD_E_FORMAT;
        }
        (*mla)[idx - 1] = true;
        ++n;
    }
    if (n == 0) {
        *why = "rda_config.mla_layers is empty";
        return RAD_E_FORMAT;
    }
    if (!(*mla)[kLayers - 1]) {
        *why = "rda_config.mla_layers' highest layer is not the last layer; the released mask is "
               "1-based and its maximum is num_hidden_layers";
        return RAD_E_FORMAT;
    }
    s = rad_meta_gets(m, "rda_config.rda_layers", nullptr);
    if (!s || !*s) {
        *why = "no rda_config.rda_layers in the config; the RDA/MLA schedule is read, not derived";
        return RAD_E_FORMAT;
    }
    in.str(s);
    in.clear();
    n = 0;
    while (in >> idx) {
        if (idx < 1 || idx > kLayers || (*mla)[idx - 1] || rda[idx - 1]) {
            *why = "rda_config.rda_layers names layer " + std::to_string(idx) + ", which is not "
                   "complement of the MLA mask";
            return RAD_E_FORMAT;
        }
        rda[idx - 1] = true;
        ++n;
    }
    /* Each layer is exactly one kind: the two 1-based masks cover 1..25 with no overlap. */
    for (int64_t l = 0; l < kLayers; ++l)
        if ((*mla)[l] == rda[l]) {
            *why = "rda_config.rda_layers is not the exact 1-based complement of the MLA mask";
            return RAD_E_FORMAT;
        }
    return RAD_OK;
}

static int geometry(Geom& g, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    g.n_layer    = kLayers;
    g.n_embd     = kEmb;
    g.head_dim   = kHead;
    g.n_head_all = g.n_head_kv_all = kHeads;
    g.n_head     = g.n_head_kv = kHeads;
    g.n_ff_all   = g.n_ff = kDenseFF;
    g.n_vocab_all = g.n_vocab = kVocab;
    g.vocab_off  = 0;
    g.rank       = ctx->rank;
    g.world      = 1;
    g.max_tok    = ctx->max_tok;
    g.max_ctx    = ctx->max_ctx;
    g.max_seqs   = ctx->max_seqs;
    g.max_spec   = ctx->max_spec;
    /* Filled by hand, as glm5next fills it: without it kv_resolve would declare the whole context
     * as the ring. */
    g.kv_resident = ctx->kv_resident_blocks;
    g.max_logit_rows = std::min<int64_t>(g.max_tok, g.max_seqs * (g.max_spec + 1));
    if (ctx->max_out_rows > g.max_logit_rows) g.max_logit_rows = ctx->max_out_rows;
    g.eps = meta->rms_eps;
    /* --kv-cache-dtype names the MLA's paged cache only (kv_groups); the RDA state and conv
     * groups keep their own dtypes. */
    g.kv_dtype = rad_dtype_name(rad_kv_cache_dtype(ctx, RAD_BF16));
    g.wire_exact = !ctx->tp_wire_lossy;
    g.wire_min_bytes = ctx->tp_wire_min_bytes;
    return g.max_tok < 1 || g.max_ctx < 1 || g.max_seqs < 1 || g.eps <= 0 ? RAD_E_INVAL : RAD_OK;
}

/* ------------------------------------------------------------------ the shared activations */
static int buffers(RadBuilder* b, Model* m) {
    auto& g = m->g;
    auto& nm = m->nm;
    const int64_t T = g.max_tok;
    m->h0 = decl_b(b, nm.f("manifold"), RAD_BF16, { T, kManifold });
    m->h1 = decl_b(b, nm.f("manifold_mid"), RAD_BF16, { T, kManifold });
    m->x = decl_b(b, nm.f("collapsed"), RAD_BF16, { T, kEmb });
    m->y = decl_b(b, nm.f("attn_delta"), RAD_BF16, { T, kEmb });
    /* The mHC selector coefficients, shared by both sites of a layer: route writes, agg and mix
     * read. */
    m->hpre = decl_b(b, nm.f("hc_pre"), RAD_F32, { T, kStreams });
    m->hpost = decl_b(b, nm.f("hc_post"), RAD_F32, { T, kStreams });
    m->hres = decl_b(b, nm.f("hc_res"), RAD_F32, { T, kStreams, kStreams });
    m->final_hidden = decl_b(b, nm.f("final_hidden"), RAD_BF16, { T, kEmb }, RAD_BUF_PERSIST);
    m->logit_input = decl_b(b, nm.f("logit_input"), RAD_BF16, { g.max_logit_rows, kEmb });
    m->logits = decl_b(b, nm.f("logits"), RAD_F32, { g.max_logit_rows, g.n_vocab });
    RAD_ARCH_TRY(rad_declare_logits(b, m->logits));
    m->act.x = decl_b(b, nm.f("normalized"), RAD_BF16, { T, kEmb });
    /* The trunk's activation codes: rotated int8 (IQ8R, one scale per (row, 128)) when the recipe
     * quantises the trunk, nothing for a bf16 trunk (declare_qs honours g.w_bf16). */
    RAD_ARCH_TRY(m->act.declare_qs(b, nm, g, "normalized", kEmb, 0, true, false));
    /* The MLA's activations: `h` doubles as the branch output (the o output), so the layer's
     * mHC write reads it straight out of m->y. `h` and `value` are ActQ so the int8 latent / gate
     * / output projections self-quantise their bf16 planes. */
    auto& aw = m->aw;
    aw.x = m->x;
    aw.h.x = m->y;
    RAD_ARCH_TRY(aw.h.declare_qs(b, nm, g, "mla_norm", kEmb, 0, true, false));
    auto bf = [&](const char* n, int64_t width) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, { T, width });
    };
    auto bfr = [&](const char* n, int64_t rows, int64_t width) {
        return decl_b(b, nm.f("%s", n), RAD_BF16, { rows, width });
    };
    aw.qlat = bf("mla_q_latent", kQLora);                  /* [T, 576]  q_a out, normed in place */
    aw.kflat = bf("mla_kv_latent", kKV + kNPe);            /* [T, 576]  latent | shared pe, the row */
    aw.qn = bf("mla_q_nope", kHeads * kNNope);             /* [T, H*128] q_b's nope rows */
    aw.qpe = bf("mla_q_pe", kHeads * kNPe);                /* [T, H*64]  q_b's pe rows (unrotated) */
    aw.q_lat = bf("mla_q_absorbed", kHeads * kKV);         /* [T, H*512] the absorbed query */
    aw.attn = bf("mla_attn", kHeads * kKV);                /* [T, H*512] the latent attention ctx */
    aw.value.x = bf("mla_value", kHeads * kV);              /* [T, H*128] expanded values, then gate */
    RAD_ARCH_TRY(aw.value.declare_qs(b, nm, g, "mla_value", kHeads * kV, 0, true, false));
    aw.gate = bf("mla_gate", kHeads * kV);                 /* [T, H*128] g_proj out, sigmoid in place */
    /* The lead layer's dense MLP (SiTU). Its norm writes into, and its down projection overwrites
     * with the branch output, `h.x` -- so `h.x` is m->y, the layer's mHC branch slot. The norm's
     * pair and the product pair are the bf16 plane's (the caps live there, GateQuant has no
     * quantised form). */
    auto& dw = m->dw;
    dw.x = m->x;
    dw.h.x = m->y;
    dw.gate_up = bf("dense_gate_up", 2 * kDenseFF);
    dw.ffn.x = bf("dense_ffn", kDenseFF);
    RAD_ARCH_TRY(dw.h.declare_qs(b, nm, g, "dense_norm", kEmb, 0, true, false));
    RAD_ARCH_TRY(dw.ffn.declare_qs(b, nm, g, "dense_ffn", kDenseFF, 0, true, false));
    /* The routed layers: one wire, one set of planes, shared by every MoE layer. As the dense
     * one, the block's norm writes into -- and its delta overwrites -- `h.x` = m->y. */
    auto& mw = m->mw;
    mw.x = m->x;
    mw.h.x = m->y;
    RAD_ARCH_TRY(mw.h.declare_qs(b, nm, g, "moe_norm", kEmb, 0, true, false));
    mw.logits = decl_b(b, nm.f("router_logits"), RAD_F32, { T, kExperts });
    mw.ids = decl_b(b, nm.f("expert_ids"), RAD_I32, { T, kTopK });
    mw.ew = decl_b(b, nm.f("expert_weights"), RAD_F32, { T, kTopK });
    mw.eoff = decl_b(b, nm.f("expert_offsets"), RAD_I32, { kExperts + 1 });
    /* PERSIST, as glm5next declares it: the router writes the counts and no declared op reads
     * them (rad_route_report is a handoff). */
    mw.ecnt = decl_b(b, nm.f("expert_counts"), RAD_I32, { kExperts }, RAD_BUF_PERSIST);
    mw.sorted = decl_b(b, nm.f("expert_sorted"), RAD_I32, { T * kTopK });
    mw.inv = decl_b(b, nm.f("expert_inverse"), RAD_I32, { T * kTopK });
    mw.egu = bfr("expert_gate_up", T * kTopK, 2 * m->exp_ff);
    mw.eff.x = bfr("expert_ff", T * kTopK, m->exp_ff);
    /* The routed experts' product pair, the bf16 plane (the capped SiTU lives there); the down
     * projection reads it. One row per routed expert, T * top_k rows a step. */
    RAD_ARCH_TRY(mw.eff.declare_qs(b, nm, g, "expert_ff", m->exp_ff, T * kTopK));
    /* The IQR container's int8 pairs: declare_qs declares nothing under the bf16 trunk, so the
     * block's producers write into the planes this declares -- the gated quantiser the product
     * (gated_had_quant_i8g where a loaded library resolves it, the silu_mul + had_quant_act_i8g
     * chain otherwise), its own had_quant_act_i8g the experts' input, from the norm's bf16 row.
     * Both the IQ8_R grid and the IQR-V4 computed trellis serve i8a8h over the same rotated int8
     * activations, so the pairs are declared for either; the bf16 container's wire is the one it
     * always was. */
    if (m->moe_src[1].cfg.expert_i8 || m->moe_src[1].cfg.expert_iqr) {
        mw.eff.q8 = decl_b(b, nm.f("expert_ff.q8"), RAD_I8, { T * kTopK, m->exp_ff });
        mw.eff.s8 = decl_b(b, nm.f("expert_ff.s8"), RAD_F32, { T * kTopK, scale_groups(m->exp_ff) });
        mw.eff.q8_fed = mw.eff.q8_rot = true;
        mw.hr.q8 = decl_b(b, nm.f("moe_hr.q8"), RAD_I8, { T, kEmb });
        mw.hr.s8 = decl_b(b, nm.f("moe_hr.s8"), RAD_F32, { T, scale_groups(kEmb) });
        mw.hr.q8_fed = mw.hr.q8_rot = true;
    }
    mw.edn = bfr("expert_down", T * kTopK, kEmb);
    mw.sgu = bf("shared_gate_up", 2 * m->sh_ff);
    mw.sff.x = bf("shared_ff", m->sh_ff);
    /* The shared expert keeps the capped SiTU in every container (MoeQ's `shared_situ`): its
     * down is a plain linear that reads the bf16 plane. */
    RAD_ARCH_TRY(mw.sff.declare_qs(b, nm, g, "shared_ff", m->sh_ff, 0, true, false));
    mw.sout = bf("shared_out", kEmb);
    mw.sgate = bf("shared_one", 1);
    return RAD_OK;
}
static int kv_groups(RadBuilder* b, Model* m) {
    auto& g = m->g;
    auto& nm = m->nm;
    RadKVGroupDecl d{};
    d.kind = RAD_KV_FULL;
    /* bf16 (the only paged-MLA cache this card's kernels serve); the RDA groups keep their
     * own dtypes. */
    d.dtype = rad_dtype_parse(g.kv_dtype);
    d.n_head_kv = 1;
    /* The absorbed latent row: one kv head a token, the 576-wide row (latent | shared pe) the
     * block stores whole. kv_store and mla_attn_paged split it at cw/2 into two halves, so the
     * group's head_dim is half the row (bailing_hybrid's convention for a latent+rope row). */
    d.head_dim = (kKV + kNPe) / 2;
    m->kv_mla = rad_decl_kv_group(b, nm.f("kv_mla"), &d);
    d = {};
    d.kind = RAD_KV_LINEAR;
    d.dtype = RAD_F32;
    d.n_head_kv = kHeads;
    d.state_dim[0] = d.state_dim[1] = kHead;
    m->kv_state = rad_decl_kv_group(b, nm.f("kv_rda"), &d);
    d = {};
    d.kind = RAD_KV_CONV;
    d.dtype = RAD_BF16;
    d.n_head_kv = 1;
    d.head_dim = 3 * kWidth;
    d.conv_width = 4;
    m->kv_conv = rad_decl_kv_group(b, nm.f("kv_rda_conv"), &d);
    return m->kv_mla && m->kv_state && m->kv_conv ? RAD_OK : RAD_E_INVAL;
}
/* A routed layer's source, before its probe. The names are the released module paths so the
 * converter map stays greppable against the oracle. */
static MoeQ::Src moe_source(Names& nm, int l) {
    const char* pre = nm.ckpt("model.layers.%d", l);
    MoeQ::Src s;
    s.norm = nm.ckpt("%s.post_attention_layernorm.weight", pre);
    s.router = nm.ckpt("%s.moe.gate.weight", pre);
    s.router_bias = nm.ckpt("%s.moe.gate.e_score_correction_bias", pre);
    s.experts = nm.ckpt("%s.moe.experts", pre);
    s.expert_gate = "gate_proj";
    s.expert_up = "up_proj";
    s.expert_down = "down_proj";
    s.shared = nm.ckpt("%s.moe.shared_experts", pre);
    return s;
}

/* ------------------------------------------------------------------ one layer */
/* The streams, not the blocks, carry the residual: every block here runs unfolded and without
 * an output add, its branch out into m->y, and the layer's two mHC sites read and write the
 * stream row around it. */
static int layer(RadBuilder* b, Model* m, int l) {
    auto& g = m->g;
    auto& nm = m->nm;
    const int64_t T = g.max_tok;
    Layer& lay = m->layers[l];
    lay.mla = m->mla_mask[l];
    const char* pre = nm.ckpt("model.layers.%d", l);
    /* Every per-layer buffer name embeds the layer (nm.f's scope is the tower only): a name that
     * does not carry blk.%d is shared by all layers of a kind and the builder would refuse the
     * second. */
    auto bf = [&](const char* n, int64_t width) {
        char leaf[256];
        std::snprintf(leaf, sizeof leaf, "blk.%d.%s", l, n);
        return decl_b(b, nm.f("%s", leaf), RAD_BF16, { T, width });
    };
    RaonMhc::Wire hw{ m->h0, m->x, m->y, m->h1, m->hpre, m->hpost, m->hres };
    RaonMhc::Src hs{ .fn = nm.ckpt("blk.%d.hc_attn_fn.weight", l),
                     .scale = nm.ckpt("blk.%d.hc_attn_scale.weight", l),
                     .base = nm.ckpt("blk.%d.hc_attn_base.weight", l) };
    RAD_ARCH_TRY(lay.attn_hc.declare(b, nm, g, l, nm.f("blk.%d.hc_attn", l), m->mhc_c, hw, hs));
    if (lay.mla) {
        RaonMlaBF16::Src s{ .norm = nm.ckpt("%s.input_layernorm.weight", pre),
                            .q_a = nm.ckpt("%s.self_attn.q_a_proj.weight", pre),
                            .q_a_norm = nm.ckpt("%s.self_attn.q_a_layernorm.weight", pre),
                            .q_b = nm.ckpt("%s.self_attn.q_b_proj.weight", pre),
                            .kv_a = nm.ckpt("%s.self_attn.kv_a_proj_with_mqa.weight", pre),
                            .kv_a_norm = nm.ckpt("%s.self_attn.kv_a_layernorm.weight", pre),
                            .kv_b = nm.ckpt("%s.self_attn.kv_b_proj.weight", pre),
                            .gate = nm.ckpt("%s.self_attn.g_proj.weight", pre),
                            .o = nm.ckpt("%s.self_attn.o_proj.weight", pre) };
        RAD_ARCH_TRY(lay.mla_b.declare(b, nm, g, l, m->kv_mla, m->mla_c, m->aw, s, false, false));
    } else {
        const char* nn = nm.f("blk.%d.attn_norm.weight", l);
        RAD_ARCH_TRY(map_copy(b, nn, nm.ckpt("%s.input_layernorm.weight", pre)));
        rad_weight gain = decl_w(b, nn, RAD_F32, { g.n_embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                                 grp_layer(l));
        if (!gain) return RAD_E_INVAL;
        RAD_ARCH_TRY(lay.norm.declare(b, g, gain, m->x, m->act, g.n_embd, 0, 0, 0));
        RaonRda::Wire rw;
        /* The normed plane, as an ActQ: the int8 trunk projections self-quantise it (a bf16
         * trunk reads the x plane only, unchanged). */
        rw.input = m->act;
        /* f_a's output feeds f_b, whose weights are bf16: one bf16 rounding, exactly what the
         * reference's bf16 matmul produces. Declared bf16 so the skinny gemm rows write and read
         * it in their own dtype -- they used to reinterpret an f32 plane as bf16 pairs. */
        rw.decay_low = decl_b(b, nm.f("blk.%d.decay_low", l), RAD_BF16, { T, kRank });
        rw.out = m->y;
        rw.core.qkv = bf("qkv", 3 * kWidth);
        rw.core.conv = bf("convolved", 3 * kWidth);
        rw.core.vsc = bf("v_scale", kWidth);
        rw.core.a = bf("decay", kWidth);
        rw.core.beta = decl_b(b, nm.f("blk.%d.beta", l), RAD_F32, { T, kHeads });
        /* kda_update reads beta in the model dtype; rda_v_scale reads the f32 plane. */
        rw.core.beta_r = bf("beta_rounded", kHeads);
        rw.core.delta = decl_b(b, nm.f("blk.%d.rda_delta", l), RAD_F32, { T, kHeads });
        rw.core.gate = bf("gate", kWidth);
        /* The core's out plane, as an ActQ: the int8 output projection self-quantises it (a bf16
         * trunk reads the x plane only, unchanged). */
        rw.core.out.x = bf("rda_out", kWidth);
        RAD_ARCH_TRY(rw.core.out.declare_qs(b, nm, g, nm.f("blk.%d.rda_out", l), kWidth, 0, true,
                                            false));
        RdaState::Src s{ .q_conv = nm.ckpt("%s.self_attn.q_conv1d.weight", pre),
                         .k_conv = nm.ckpt("%s.self_attn.k_conv1d.weight", pre),
                         .v_conv = nm.ckpt("%s.self_attn.v_conv1d.weight", pre),
                         .alog = nm.ckpt("%s.self_attn.A_log", pre),
                         .bias = nm.ckpt("%s.self_attn.dt_bias", pre),
                         .norm = nm.ckpt("%s.self_attn.o_norm.weight", pre) };
        RAD_ARCH_TRY(lay.rda.declare(b, nm, g, l, rw, nm.ckpt("%s.self_attn", pre), m->rda_c, s,
                                     m->kv_state, m->kv_conv));
    }
    RaonMhc::Wire fw{ m->h1, m->x, m->y, m->h0, m->hpre, m->hpost, m->hres };
    RaonMhc::Src fs{ .fn = nm.ckpt("blk.%d.hc_ffn_fn.weight", l),
                     .scale = nm.ckpt("blk.%d.hc_ffn_scale.weight", l),
                     .base = nm.ckpt("blk.%d.hc_ffn_base.weight", l) };
    RAD_ARCH_TRY(lay.ffn_hc.declare(b, nm, g, l, nm.f("blk.%d.hc_ffn", l), m->mhc_c, fw, fs));
    if (l == 0) {
        MlpQ::Src s{ .norm = nm.ckpt("%s.post_attention_layernorm.weight", pre),
                     .gate = nm.ckpt("%s.mlp.gate_proj.weight", pre),
                     .up = nm.ckpt("%s.mlp.up_proj.weight", pre),
                     .down = nm.ckpt("%s.mlp.down_proj.weight", pre) };
        lay.dense.situ = true;
        lay.dense.situ_gate_cap = m->situ_gate;
        lay.dense.situ_up_cap = m->situ_up;
        RAD_ARCH_TRY(lay.dense.declare(b, nm, g, 0, m->dw, s, false, false));
    } else {
        /* The routed experts' IQR arm rides the model's own geometry: it is unset here (the
         * Geom default), so the block's norm stays plain -- a bf16 x plane, no E4M3 pair. The
         * i8 pairs are the wire's `hr` (the block's own had_quant_act_i8g over the norm's row)
         * and `eff`'s codes, which the block's gated quantiser writes (gated_had_quant_i8g
         * where a loaded library resolves it, the silu_mul + had_quant_act_i8g chain
         * otherwise). */
        RAD_ARCH_TRY(lay.moe.declare(b, nm, g, l, m->mw, m->moe_src[l], false, false));
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ declare */
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->is_draft || ctx->rank < 0 || ctx->rank >= MAX_RANKS ||
        rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    const int world = ctx->world_size ? ctx->world_size : 1;
    if (world > 1) {
        fprintf(stderr, "radiance: raon1mini: --tp %d; this plugin runs single rank (the RDA "
                        "block is single rank; tensor parallelism is a later pass)\n",
                world);
        return RAD_E_UNSUPPORTED;
    }
    /* The graph is written for the released Raon-1-mini and reads none of these from the
     * checkpoint, so a checkpoint that differs in any of them is refused by name. */
    const struct {
        const char* what;
        int64_t     got, want;
    } shape[] = {
        { "hidden_size", meta->n_embd, kEmb },
        { "num_hidden_layers", meta->n_layers, kLayers },
        { "vocab_size", meta->n_vocab, kVocab },
        { "num_experts", cfg(meta, "num_experts", 0), kExperts },
        { "num_experts_per_token", cfg(meta, "num_experts_per_token", 0), kTopK },
        { "raon_mhc_streams", cfg(meta, "raon_mhc_streams", 0), kStreams },
        { "first_k_dense_replace", cfg(meta, "first_k_dense_replace", 0), 1 },
        { "moe_layer_freq", cfg(meta, "moe_layer_freq", 0), 1 },
        { "q_lora_rank", cfg(meta, "q_lora_rank", 0), kQLora },
        { "kv_lora_rank", cfg(meta, "kv_lora_rank", 0), kKV },
        { "qk_nope_head_dim", cfg(meta, "qk_nope_head_dim", 0), kNNope },
        { "qk_rope_head_dim", cfg(meta, "qk_rope_head_dim", 0), kNPe },
        { "v_head_dim", cfg(meta, "v_head_dim", 0), kV } };
    for (const auto& s : shape)
        if (s.got != s.want) {
            fprintf(stderr, "radiance: raon1mini: the checkpoint's %s is %lld; this plugin serves "
                            "the Raon-1-mini geometry, where it is %lld\n",
                    s.what, (long long)s.got, (long long)s.want);
            return RAD_E_UNSUPPORTED;
        }
    /* The experts' intermediate: the release's 1088, or zero-padded up to a multiple of 128
     * (tools/pad_tp.py --moe-ffn) for the routed experts' IQR container, whose down projection
     * reads K in 128-column scale groups; the release width itself tiles none. What is served is
     * the container's own width, probed from layer 1's down projections below. */
    {
        const int64_t moe_ff = cfg(meta, "moe_intermediate_size", 0);
        if (moe_ff != kExpFF && (moe_ff < kExpFF || moe_ff % RAD_SCALE_GROUP)) {
            fprintf(stderr, "radiance: raon1mini: the checkpoint's moe_intermediate_size is "
                            "%lld; this plugin serves the Raon-1-mini geometry (1088), or that "
                            "zero-padded to a multiple of 128 for the rotated int8 expert arm\n",
                    (long long)moe_ff);
            return RAD_E_UNSUPPORTED;
        }
    }
    if (ctx->max_spec > 31) {
        fprintf(stderr, "radiance: raon1mini: --num-speculative-tokens %d; the RDA verify pass "
                        "takes at most 32 rows a sequence\n",
                ctx->max_spec);
        return RAD_E_UNSUPPORTED;
    }
    /* Both paged-MLA rows this card ships take the cache in bf16 and nothing else (the E4M3
     * rows exist only for the non-paged mla_attn), so any other cache dtype refused here
     * would otherwise survive declare and abort step 0 on a kernel refusal. */
    if (ctx->kv_dtype && ctx->kv_dtype != RAD_BF16) {
        fprintf(stderr, "radiance: raon1mini: --kv-cache-dtype %s; its paged MLA caches hold "
                        "bf16 only\n",
                rad_dtype_name(ctx->kv_dtype));
        return RAD_E_UNSUPPORTED;
    }
    auto& slot = ctx->shape_probe ? probe_model : models[rad_build_slot(ctx)];
    slot = std::make_unique<Model>();
    auto& m = *slot;
    auto& g = m.g;
    m.nm = Names(ctx->scope);
    auto& nm = m.nm;
    RAD_ARCH_TRY(geometry(g, meta, ctx));
    m.mla_mask.assign(kLayers, false);
    std::string why;
    if (read_mask(meta, &m.mla_mask, &why)) {
        fprintf(stderr, "radiance: raon1mini: %s\n", why.c_str());
        return RAD_E_FORMAT;
    }
    m.mla_c = { .heads = kHeads, .nope = kNNope, .pe = kNPe, .v = kV, .q_lora = kQLora,
                .kv_lora = kKV, .eps = cfg_f(meta, "mla_latent_norm_eps", 1e-6),
                .gate = cfg(meta, "mla_use_output_gate", 1) != 0 };
    m.rda_c = { .heads = kHeads, .dim = kHead, .width = cfg(meta, "rda_config.conv_kernel_size", 4),
                .rank = cfg(meta, "rda_decay_rank", kRank),
                .lower = cfg_f(meta, "rda_config.gate_lower_bound", -5.0), .norm_eps = g.eps };
    m.mhc_c = { .streams = kStreams,
                .eps = cfg_f(meta, "raon_mhc_selector_eps", 1e-5),
                .post_factor = cfg_f(meta, "raon_mhc_post_factor", 2.0) };
    m.situ_gate = cfg_f(meta, "activation_situ_beta", 4.0);
    m.situ_up = cfg_f(meta, "activation_situ_linear_beta", 25.0);
    /* The routed layers, probed before any buffer is sized (their encodings settle the planes).
     * The SiTU flags below are set when the container's format is known. */
    m.moe_src.resize(kLayers);
    /* The experts' intermediate, read from layer 1's down projections before the first probe:
     * a bf16 container reads no quantised scale grid, so the stored width is the served width
     * (the raw release stores 1088, the IQR container the zero-padded one tools/pad_tp.py
     * writes). Seeding the probe with the release constant instead would refuse a padded
     * container it is about to serve. The builder answers from the recipe at convert, the
     * container at load; a synthetic builder with no model answers unknown and we keep the
     * release width. */
    {
        auto lastdim = [&](const char* src) -> int64_t {
            int64_t shp[RAD_MAX_RANK] = {};
            RadEncoding enc{};
            uint32_t rank = 0;
            if (rad_weight_encoding(b, src, &enc, shp, &rank) != 0 || rank < 2) return 0;
            return shp[rank - 1];
        };
        const int64_t cfg_ff = cfg(meta, "moe_intermediate_size", 0);
        const MoeQ::Src s1 = moe_source(nm, 1);
        m.exp_ff = lastdim(nm.ckpt("%s.%lld.%s.weight", s1.experts, (int64_t)0, s1.expert_down));
        m.sh_ff = lastdim(nm.ckpt("%s.down_proj.weight", s1.shared));
        /* The builder's tensor shapes win; a recipe-side builder answers none of them, and the
         * config the checkpoint ships carries the padded width just as truthfully. */
        if (!m.exp_ff) m.exp_ff = cfg_ff;
        if (!m.sh_ff) m.sh_ff = cfg_ff;
        if (!m.exp_ff) m.exp_ff = kExpFF;
        if (!m.sh_ff) m.sh_ff = kExpFF;
    }
    for (int l = 1; l < kLayers; ++l) {
        auto& s = m.moe_src[l];
        s = moe_source(nm, l);
        s.cfg.n_expert = s.cfg.n_expert_all = kExperts;
        s.cfg.top_k = kTopK;
        s.cfg.n_ff_exp = m.exp_ff;
        s.cfg.n_ff_shared = m.sh_ff;
        s.cfg.rows = g.max_tok;
        s.cfg.sigmoid_router = 1;
        /* The shared expert is ungated (the oracle's forward: `out = out + shared(flat)`):
         * MoeQ fills its gate with 1 rather than mapping a shared_expert_gate weight, which the
         * checkpoint has none of. */
        s.cfg.shared_ungated = 1;
        s.cfg.route_scale = cfg_f(meta, "routed_scaling_factor", 1.0);
        s.cfg.norm_topk = cfg(meta, "moe_renormalize", 1);
        s.cfg.situ_gate_cap = m.situ_gate;
        s.cfg.situ_up_cap = m.situ_up;
        s.cfg.router_fuse = 1;
        RAD_ARCH_TRY(MoeQ::probe(b, nm, l, s, &s.cfg));
    }
    /* The capped SiTU lives on the bf16 plane the down GEMM reads (GateQuant has no quantised
     * form): the routed experts keep the caps where their container stores them wide (the bf16
     * arm), and run plain SiLU at the IQR container, whose product is the down GEMM's rotated
     * codes. The shared expert keeps the caps in every container (MoeQ's `shared_situ`). */
    for (int l = 1; l < kLayers; ++l) {
        MoeQ::Config& c = m.moe_src[(size_t)l].cfg;
        c.situ = (c.expert_bf16 || c.expert_ggml) ? 1 : 0;
        c.shared_situ = 1;
    }
    RAD_ARCH_TRY(buffers(b, &m));
    RAD_ARCH_TRY(kv_groups(b, &m));
    /* The drafter's taps, only when the container carries the drafter and the deployment
     * speculates: the four streams of each tapped layer, 400 MiB at a 2048-token chunk and five
     * tapped layers. Declared before the layers' buffers: the planner takes lifetimes in
     * declaration order, so a layer temporary must not share a tap row. `cast` does the copy
     * into a column slice (libr4d/r4d_rows.cpp). */
    if (ctx->max_spec > 0) {
        m.taps.n = m.taps.read(meta, g.n_layer);
        if (m.taps.n > 0) RAD_ARCH_TRY(m.taps.declare(b, nm, g, g.max_tok, m.h0));
    }
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("lm_head.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.norm.weight")));
    m.token = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, { g.n_vocab, kEmb }, RAD_ACCESS_VOCAB,
                     RAD_SHARD_ROW, grp_model());
    m.head = decl_w(b, nm.f("output.weight"), RAD_BF16, { g.n_vocab, kEmb }, RAD_ACCESS_VOCAB,
                    RAD_SHARD_ROW, grp_model());
    m.final_gain = decl_w(b, nm.f("output_norm.weight"), RAD_F32, { kEmb }, RAD_ACCESS_PER_TOKEN,
                          RAD_SHARD_NONE, grp_model());
    m.embed = rw(b,
                 RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", kEmb),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.token)),
                 {}, { m.x });
    m.expand = copy(b, g, m.x, m.h0);
    m.layers.resize(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        RAD_ARCH_TRY(layer(b, &m, l));
    }
    /* The tail: the four streams mean into one row (mhc_contract), the final RMS norm, the
     * gather to the output rows and the head. */
    m.contract = rw(b,
                    RAD_OP(b, "mhc_contract",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", kEmb),
                                      RAD_INT("hc", kStreams), RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS),
                    { m.h0 }, { m.x });
    m.norm = norm(b, g, m.final_gain, m.x, m.final_hidden);
    m.gather = rw(b,
                  RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n", kEmb),
                                    RAD_STR("dtype", "bf16")),
                         RAD_NOWEIGHTS),
                  { m.final_hidden }, { m.logit_input });
    m.head_op =
        rw(b,
           RAD_OP(b, "logits_gemm",
                  RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows), RAD_INT("n_vocab", g.n_vocab),
                             RAD_INT("n_embd", kEmb), RAD_STR("dtype", "bf16")),
                  RAD_WEIGHTS(m.head)),
           { m.logit_input }, { m.logits });
    /* ---- the DFlash2 drafter (arch/raon1mini/dflash2.h), at absolute layers 25.. of its own
     * KV group. Declared last so its buffers cannot overlap trunk temporaries; `taps.n` is
     * non-zero only when the container carries the drafter and max_spec is positive. */
    if (m.taps.n > 0) {
        RAD_ARCH_TRY(declare_raon_dflash2(&m.df2, &m.df2w, &m.kv_draft, b, nm, meta, ctx, g,
                                          m.taps, (int)g.n_layer, m.token, m.head));
        m.have_df2 = true;
    }
    rad_note(b, "Raon-1-mini: single rank, 25 mHC layers, 18 RDA + 7 gated NoPE-MLA, 128-expert "
                "top-6 sigmoid MoE with one shared expert and capped SiTU products");
    return RAD_OK;
}

/* ------------------------------------------------------------------ step */
static void step(RadCtx* c, const RadBatch* batch) {
    auto& m = *models[rad_slot(c)];
    /* A drafter pass runs only the drafter: positive is the query pass, proposing the whole
     * block at once, and negative the context pass, turning the tokens the trunk just committed
     * into the drafter's own K and V. Zero is a trunk step. */
    if (batch->draft_pass != 0) {
        if (!m.have_df2) {
            rad_step_fail(c, "the batch asks for a drafter pass and no drafter is declared: the "
                             "container has no `draft.` block, or declare ran at max_spec 0");
            return;
        }
        if (batch->draft_pass > 0) m.df2.step(c, batch);
        else                       m.df2.context(c, batch);
        return;
    }
    const int64_t T = batch->n_tok;
    RAD_ISSUE_N(c, m.embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.token), brows(m.x, T));
    for (int i = 0; i < kStreams; ++i)
        RAD_ISSUE_N(c, m.expand, T, brows(m.x, T), bcol(m.h0, i * kEmb, kEmb, T));
    for (int l = 0; l < kLayers; ++l) {
        auto& lay = m.layers[l];
        lay.attn_hc.read(c, T);
        if (lay.mla) {
            lay.mla_b.step(c, batch);
        } else {
            lay.norm.step(c, T);
            lay.rda.step(c, batch);
        }
        lay.attn_hc.write(c, T);
        lay.ffn_hc.read(c, T);
        if (l == 0)
            lay.dense.step(c, batch);
        else
            lay.moe.step(c, batch);
        lay.ffn_hc.write(c, T);
        /* The drafter's taps, after the layer: its four streams as the layer leaves them (the
         * state entering the next), copied into their column slices before the next layer's
         * write rewrites the row. */
        m.taps.issue(c, m.h0, T, l, kEmb);
    }
    RAD_ISSUE_N(c, m.contract, T, brows(m.h0, T), brows(m.x, T));
    RAD_ISSUE_N(c, m.norm, T, brows(m.x, T), RAD_W(m.final_gain), brows(m.final_hidden, T));
    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.gather, batch->n_out, brows(m.final_hidden, T),
                    praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.logit_input, batch->n_out));
        RAD_ISSUE_N(c, m.head_op, batch->n_out, brows(m.logit_input, batch->n_out), RAD_W(m.head),
                    brows(m.logits, batch->n_out));
    }
}
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    /* The MLA block declares the streamed store and the resolve (rad_block_raon_mla.h). */
    out->kv_stream_ok = 1;
    out->shape_probe_ok = 1;
    /* No paged-MLA row serves an E4M3 cache, so the engine's fp8 flag is refused for this
     * model at startup. */
    out->kv_fp8_ok = 0;
    /* Probing a prefill divergence at M > 16 with the chained form in the ring: chain off. */
    out->chain_pays = RAD_CHAIN_NONE;
    /* The DFlash2 drafter (arch/raon1mini/dflash2.h) proposes block_size - 1 drafts a pass,
     * fixed: its block is both the denoised positions and the proposal width. */
    if (raon_draft_is_dflash2(meta)) {
        const long long bs = rad_meta_geti(meta, "draft.dflash_config.block_size", 8);
        out->draft_depth = bs > 1 ? (int)(bs - 1) : 7;
        out->draft_depth_fixed = 1;
    }
    return RAD_OK;
}
}  // namespace raon1mini
#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_PROBE(raon1mini)
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(raon1mini, "raon1mini", "", "0.1.0",
                "Raon-1-mini 28.8B-A4B: four Raon_mHC streams over 18 RDA and 7 gated NoPE-MLA "
                "layers, 128-expert top-6 sigmoid MoE with one shared expert and capped SiTU "
                "products")
#endif
