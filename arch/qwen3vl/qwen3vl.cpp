/* Qwen3-VL dense decoder: per-head Q/K normalization, interleaved M-RoPE,
 * and request-owned vision DeepStack additions after the first decoder layers.
 * The text linears accept BF16 reference weights or the generic quantized grids;
 * the initial W4A8 recipe matches Gemma's signed INT4/F16 group-scale format. */
#include <arch/rad_arch.h>
#include <arch/rad_block_attn_q.h>
#include <arch/rad_block_mlp_q.h>
#include <arch/rad_block_vit.h>
#include <cstring>
#include <vector>
namespace qwen3vl {
using namespace rad::arch;
struct Layer { AttnQ attn; MlpQ mlp; };
struct Model {
    Names nm{""}; Geom g{};
    int64_t n_main = 0, n_rot = 0, trunk_g8 = RAD_SCALE_GROUP;
    bool trunk_i8 = false, explicit_bf16_or_row_i8 = false, media = false;
    rad_kvgroup kv_full = 0;
    rad_buf b_x = 0, b_hout = 0, b_logits = 0, b_qkv = 0, b_q = 0, b_k = 0, b_gate_up = 0;
    ActQ a_h{}, a_attn{}, a_ffn{};
    rad_weight w_tok = 0, w_out_norm = 0, w_lm_head = 0;
    rad_op op_embed = 0, op_embed_ar = 0, op_final_norm = 0, op_gather = 0, op_logits = 0;
    rad_op op_deepstack[RAD_ENCODER_MAX_AUX] = {};
    VisionTower vit{}; MediaRows media_rows{};
    std::vector<Layer> layers;
};
static Model g_model[MAX_SLOTS];
static int check_format(const RadModelMeta* meta) {
    if (meta->n_expert || (meta->quant && *meta->quant)) return RAD_E_UNSUPPORTED;
    return RAD_OK;
}
static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;

    /* Memory planning may redeclare at smaller token and encoder bounds. Those
     * temporary handles and dimensions must never replace the serving instance. */
    Model sizing_model;
    Model& m = ctx->shape_probe ? sizing_model : g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(check_format(meta));
    /* "bf16" is the activation dtype: everything but the two GEMM operands runs at it. */
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));

    Geom&  g  = m.g;
    Names& nm = m.nm;
    m.n_main = g.n_layer;
    m.media = VisionTower::present(meta) && ctx->max_enc_patches > 0;
    /* Original Qwen3-VL checkpoints use rope_scaling, unlike newer Qwen3.5's
     * rope_parameters. Preserve the published sections and require interleaving. */
    const char* sections = rad_meta_gets(meta, "text_config.rope_scaling.mrope_section",
                                       rad_meta_gets(meta, "rope_scaling.mrope_section", ""));
    if (!g.rope_mc && *sections) {
        const int interleaved = rad_meta_geti(meta, "text_config.rope_scaling.mrope_interleaved",
                                              rad_meta_geti(meta, "rope_scaling.mrope_interleaved", 0));
        if (!interleaved || std::strlen(sections) >= sizeof g.rope_sections) return RAD_E_INVAL;
        g.rope_mc = true;
        std::snprintf(g.rope_mode, sizeof g.rope_mode, "imrope");
        std::snprintf(g.rope_sections, sizeof g.rope_sections, "%s", sections);
    }
    if (!g.rope_mc || std::strcmp(g.rope_mode, "imrope")) return RAD_E_UNSUPPORTED;

    /* The rotary width is the whole head unless `partial_rotary_factor` says otherwise (Phi-style
     * models set it). A config that states nothing means the full head. */
    {
        double prf = rad_meta_getf(meta, "partial_rotary_factor", 0.0);
        if (!(prf > 0.0)) prf = rad_meta_getf(meta, "rope_parameters.partial_rotary_factor", 0.0);
        m.n_rot = prf > 0.0 ? (int64_t)(g.head_dim * prf) : g.head_dim;
    }
    if (m.n_rot <= 0 || m.n_rot > g.head_dim || (m.n_rot & 1)) {
        fprintf(stderr, "radiance: qwen3vl: rotary width %lld is not an even width inside head_dim "
                        "%lld\n", (long long)m.n_rot, (long long)g.head_dim);
        return RAD_E_INVAL;
    }
    RAD_ARCH_TRY(yarn_from(g, meta, "", m.n_rot));

    /* ---- the KV cache. One group: every layer is full attention. */
    RadKVGroupDecl fd{};
    fd.kind      = RAD_KV_FULL;
    fd.dtype     = rad_kv_cache_dtype(ctx, RAD_BF16);
    fd.n_head_kv = g.n_head_kv;
    fd.head_dim  = g.head_dim;
    m.kv_full = rad_decl_kv_group(b, nm.f("kv_attn"), &fd);
    g.kv_dtype = rad_dtype_name(fd.dtype);

    /* ---- the trunk's stored format, read from the first layer's fused q|k|v before any
     * activation is declared: only an int8 trunk's activations carry an int8 code pair. The probe
     * maps the weight through the layer's own LinearQ, which then does not map it again; the
     * resize before the layer loop keeps the layers sized here. */
    const int64_t q_dim = g.q_dim(), kv_dim = g.kv_dim();
    m.layers.resize((size_t)m.n_main);
    if (m.n_main > 0) {
        const char* pre = "model.language_model.layers";
        RAD_ARCH_TRY(m.layers[0].attn.qkv.probe(
            b, nm, g, nm.f("blk.0.attn_qkv"),
            { nm.ckpt("%s.0.self_attn.q_proj.weight", pre),
              nm.ckpt("%s.0.self_attn.k_proj.weight", pre),
              nm.ckpt("%s.0.self_attn.v_proj.weight", pre) }));
        RadEncoding enc{};
        m.explicit_bf16_or_row_i8 = weight_enc(b, nm.f("blk.0.attn_qkv.weight"), &enc) &&
            (rad_enc_is(&enc, "plain") || linear_is_row_i8(enc));
        m.trunk_i8 = weight_enc(b, nm.f("blk.0.attn_qkv.weight"), &enc) &&
                     (linear_is_w8h(enc) || linear_is_wnh(enc));
        if (m.trunk_i8) m.trunk_g8 = linear_w8h_group(enc);
    }
    if (m.trunk_i8 && (g.n_embd % m.trunk_g8 || q_dim % m.trunk_g8 || g.n_ff % m.trunk_g8)) {
        fprintf(stderr, "radiance: qwen3vl: the int8 trunk keeps one scale a %lld of K, which does "
                        "not divide this rank's widths (hidden %lld, attention %lld, "
                        "feed-forward %lld)\n",
                (long long)m.trunk_g8, (long long)g.n_embd, (long long)q_dim, (long long)g.n_ff);
        return RAD_E_UNSUPPORTED;
    }

    /* ---- activations. An int8 trunk's quantisers sit in their producers where the kernels serve
     * the rotated forms: the norms write had_quant_act_i8g's codes for q|k|v and gate|up, the
     * gated product for the down projection, and the attention output's own quantiser for the
     * out-projection, so no projection declares one and the activation carries no E4M3 pair.
     * Where a form is not declared (the CPU kernels), the producer keeps its E4M3 pair and each
     * projection quantises its own input from the bf16 plane. */
    if (m.trunk_i8) {
        if (rad_op_declared(b, "rmsnorm_had_quant_i8g") &&
            (g.world != 2 || rad_op_declared(b, "ar_rmsnorm_had_quant_i8g")))
            m.a_h.q8_fed = m.a_h.q8_rot = true;
        if (rad_op_declared(b, "gated_had_quant_i8g")) m.a_ffn.q8_fed = m.a_ffn.q8_rot = true;
        if (rad_op_declared(b, "had_quant_act_i8g")) m.a_attn.q8_fed = m.a_attn.q8_rot = true;
    }
    m.b_x      = decl_b(b, nm.f("x"),        g.act_dtype, {g.max_tok, g.n_embd});
    m.a_h.x    = decl_b(b, nm.f("h"),        g.act_dtype, {g.max_tok, g.n_embd});
    if (!m.explicit_bf16_or_row_i8) RAD_ARCH_TRY(m.a_h.declare_qs(b, nm, g, "h", g.n_embd, 0, m.trunk_i8, !m.a_h.q8_fed,
                                 m.trunk_g8));
    m.b_qkv    = decl_b(b, nm.f("attn_qkv"), g.act_dtype, {g.max_tok, q_dim + 2 * kv_dim});
    m.b_k = decl_b(b, nm.f("attn_k"), g.act_dtype, {g.max_tok, kv_dim});
    m.b_q      = decl_b(b, nm.f("attn_q"),   g.act_dtype, {g.max_tok, q_dim});
    m.a_attn.x = decl_b(b, nm.f("attn_out"), g.act_dtype, {g.max_tok, q_dim});
    if (!m.explicit_bf16_or_row_i8) RAD_ARCH_TRY(m.a_attn.declare_qs(b, nm, g, "attn_out", q_dim, 0, m.trunk_i8,
                                    !m.a_attn.q8_fed, m.trunk_g8));
    m.b_gate_up = decl_b(b, nm.f("gate_up"), g.act_dtype, {g.max_tok, 2 * g.n_ff});
    m.a_ffn.x   = decl_b(b, nm.f("ffn"),     g.act_dtype, {g.max_tok, g.n_ff});
    if (!m.explicit_bf16_or_row_i8) RAD_ARCH_TRY(m.a_ffn.declare_qs(b, nm, g, "ffn", g.n_ff, 0, m.trunk_i8, !m.a_ffn.q8_fed,
                                   m.trunk_g8));
    m.b_hout   = decl_b(b, nm.f("h_out"),    g.act_dtype, {g.max_logit_rows, g.n_embd});

    m.b_logits = decl_b(b, nm.f("logits"),   RAD_F32,     {g.max_logit_rows, g.n_vocab});
    RAD_ARCH_TRY(rad_declare_logits(b, m.b_logits));

    /* ---- the vocabulary edges, both row-sharded with the vocabulary. A tied head is the
     * alternative source: without `lm_head.weight` the embedding table serves as both, as in small
     * LLaMA derivatives. The head is declared at its codes' dtype (bf16, or E4M3 where a recipe
     * made it block fp8), queried after its name map entry. */
    RAD_ARCH_TRY(map_copy(b, nm.f("token_embd.weight"), nm.ckpt("model.language_model.embed_tokens.weight")));
    RAD_ARCH_TRY(map_copy(b, nm.f("output_norm.weight"), nm.ckpt("model.language_model.norm.weight")));
    if (rad_meta_geti(meta, "tie_word_embeddings", 0))
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("output.weight"), nm.ckpt("lm_head.weight"),
                                  nm.ckpt("model.language_model.embed_tokens.weight")));
    else RAD_ARCH_TRY(map_copy(b, nm.f("output.weight"), nm.ckpt("lm_head.weight")));
    m.w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16, {g.n_vocab, g.n_embd},
                     RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());
    m.w_out_norm = decl_w(b, nm.f("output_norm.weight"), RAD_F32, {g.n_embd},
                          RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_model());
    m.w_lm_head = decl_w(b, nm.f("output.weight"),
                         weight_codes_dtype(b, nm.f("output.weight"), RAD_BF16),
                         {g.n_vocab, g.n_embd}, RAD_ACCESS_VOCAB, RAD_SHARD_ROW, grp_model());

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                        RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n_embd", g.n_embd),
                                   RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", g.dtype),
                                   RAD_INT("vocab_offset", g.vocab_off)),
                        RAD_WEIGHTS(m.w_tok)),
                    {}, {m.b_x});
    /* Always exact: each token's embedding comes from one rank and the others contribute zero, so
     * a lossy wire would only add error. */
    if (g.world > 1)
        m.op_embed_ar = rw(b, RAD_OP(b, "all_reduce",
                               RAD_PARAMS(RAD_INT("world_size", g.world),
                                          RAD_RANGE("numel", g.n_embd, g.max_tok * g.n_embd),
                                          RAD_STR("dtype", g.dtype), RAD_INT("exact", 1)),
                               RAD_NOWEIGHTS),
                           {m.b_x}, {m.b_x});

    /* Encoder passes run separately; the core retains all base and DeepStack rows. */
    if (m.media) {
        RAD_ARCH_TRY(m.vit.declare(b, meta, ctx, nm, g.n_embd, (int)g.n_layer + 64,
                                   true, false, "model.visual", true));
        if (m.vit.n_ds > g.n_layer) return RAD_E_INVAL;
        RAD_ARCH_TRY(m.media_rows.declare(b, g.max_tok, g.n_embd, m.b_x));
    }

    AttnQ::Wire aw{};
    aw.x = m.b_x; aw.h = m.a_h; aw.qkv = m.b_qkv; aw.q = m.b_q; aw.k = m.b_k; aw.attn = m.a_attn;
    MlpQ::Wire mw{};
    mw.x = m.b_x; mw.h = m.a_h; mw.gate_up = m.b_gate_up; mw.ffn = m.a_ffn;

    for (int64_t l = 0; l < m.n_main; ++l) {
        Layer& lay = m.layers[(size_t)l];
        /* Residual fold and collective placement: rad_linear.h, layer_fold. */
        /* DeepStack adds to a replicated, completed residual after each of the
         * first decoder layers. Keep both residual junctions explicit initially. */

        const char* pre = "model.language_model.layers";
        AttnQ::Src as{};
        as.norm = nm.ckpt("%s.%lld.input_layernorm.weight",  pre, (long long)l);
        as.q    = nm.ckpt("%s.%lld.self_attn.q_proj.weight", pre, (long long)l);
        as.k    = nm.ckpt("%s.%lld.self_attn.k_proj.weight", pre, (long long)l);
        as.v    = nm.ckpt("%s.%lld.self_attn.v_proj.weight", pre, (long long)l);
        as.o    = nm.ckpt("%s.%lld.self_attn.o_proj.weight", pre, (long long)l);
        as.q_norm = nm.ckpt("%s.%lld.self_attn.q_norm.weight", pre, (long long)l);
        as.k_norm = nm.ckpt("%s.%lld.self_attn.k_norm.weight", pre, (long long)l);
        lay.attn.mode = g.rope_mode;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, (int)l, m.kv_full));
        RAD_ARCH_TRY(lay.attn.declare(b, nm, g, (int)l, m.kv_full, m.n_rot, aw, as,
                                      false, true, kArNone, false));

        MlpQ::Src ms{};
        ms.norm = nm.ckpt("%s.%lld.post_attention_layernorm.weight", pre, (long long)l);
        ms.gate = nm.ckpt("%s.%lld.mlp.gate_proj.weight",            pre, (long long)l);
        ms.up   = nm.ckpt("%s.%lld.mlp.up_proj.weight",              pre, (long long)l);
        ms.down = nm.ckpt("%s.%lld.mlp.down_proj.weight",            pre, (long long)l);
        lay.mlp.gq_ffn.silu_only = m.explicit_bf16_or_row_i8;
        RAD_ARCH_TRY(lay.mlp.declare(b, nm, g, (int)l, mw, ms, false, true, kArNone, false));
        if (m.media && l < m.vit.n_ds) {
            m.op_deepstack[l] = rw(b, RAD_OP(b, "scatter_add_rows",
                RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                           RAD_STR("dtype", "bf16")), RAD_NOWEIGHTS), {m.b_x}, {m.b_x});
            if (!m.op_deepstack[l]) return RAD_E_INVAL;
        }
    }

    m.op_final_norm = rw(b, RAD_OP(b, "rmsnorm",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                        RAD_F64("eps", g.eps), RAD_F64("wadd", 0.0),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(m.w_out_norm)),
                         {m.b_x}, {m.a_h.x});
    m.op_gather = rw(b, RAD_OP(b, "gather_rows",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                    RAD_INT("n", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {m.a_h.x}, {m.b_hout});
    m.op_logits = rw(b, RAD_OP(b, "logits_gemm",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_logit_rows),
                                    RAD_INT("n_vocab", g.n_vocab),
                                    RAD_INT("n_embd", g.n_embd), RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(m.w_lm_head)),
                     {m.b_hout}, {m.b_logits});

    rad_note(b, "Qwen3-VL: %lld full-attention layers, per-head Q/K norms, interleaved M-RoPE; "
                "%d request-owned DeepStack features", (long long)g.n_layer, m.vit.n_ds);
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    Model& m = g_model[rad_slot(c)];
    if (batch->enc) { m.vit.step(c, batch); return; }
    if (batch->draft_pass) { rad_step_fail(c, "Qwen3-VL has no paired drafter"); return; }
    if (batch->n_mm_rows && (batch->n_mm_aux != m.vit.n_ds || !m.media)) {
        rad_step_fail(c, "Qwen3-VL media rows lack their matching DeepStack planes"); return;
    }
    const int64_t rows = batch->n_tok;
    RAD_ISSUE(c, m.op_embed, praw(batch->token_ids, RAD_I32, rows), RAD_W(m.w_tok), brows(m.b_x, rows));
    if (m.media) m.media_rows.step(c, batch, m.b_x, rows);
    if (m.op_embed_ar)
        RAD_ISSUE_N(c, m.op_embed_ar, rows * m.g.n_embd, brows(m.b_x, rows), RAD_NONE);
    for (size_t layer = 0; layer < m.layers.size(); ++layer) {
        m.layers[layer].attn.step(c, batch);
        m.layers[layer].mlp.step(c, batch);
        if (batch->n_mm_rows && layer < (size_t)m.vit.n_ds) {
            /* Residual and tap are complete on every rank here, unlike the
             * rank-zero-only base embeddings before their vocabulary reduction. */
            if (!batch->mm_aux[layer]) { rad_step_fail(c, "Missing DeepStack plane"); return; }
            RAD_ISSUE_N(c, m.op_deepstack[layer], batch->n_mm_rows,
                        praw2(batch->mm_aux[layer], RAD_BF16, batch->n_mm_rows, m.g.n_embd),
                        praw(batch->mm_rows, RAD_I32, batch->n_mm_rows), brows(m.b_x, rows));
        }
    }
    RAD_ISSUE(c, m.op_final_norm, brows(m.b_x, rows), RAD_W(m.w_out_norm), brows(m.a_h.x, rows));
    if (batch->n_out) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out, brows(m.a_h.x, rows),
                    praw(batch->out_ids, RAD_I32, batch->n_out), brows(m.b_hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_logits, batch->n_out, brows(m.b_hout, batch->n_out),
                    RAD_W(m.w_lm_head), brows(m.b_logits, batch->n_out));
    }
}
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->draft_depth = 0;
    /* The vision tower's merged block, so a pass size the core picks itself is whole output rows. */
    if (VisionTower::present(meta)) {
        const int64_t k = rad_meta_geti(meta, "vision_config.spatial_merge_size", 0);
        if (k > 0 && k <= INT64_MAX / k) out->enc_merge = k * k;
    }
    out->shape_probe_ok = 1;
    return RAD_OK;
}
} // namespace qwen3vl
#ifndef RAD_ARCH_NO_EXPORTS
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(qwen3vl)
RAD_ARCH_PLUGIN(qwen3vl, "qwen3vl", "", "0.1.0",
                "Qwen3-VL dense text and vision, including request-owned DeepStack features")
#endif
