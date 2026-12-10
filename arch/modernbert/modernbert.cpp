/* modernbert -- ModernBERT as transformers ships it: a ModernBertModel pooled to an embedding on
 * /v1/embeddings, a ModernBertForSequenceClassification pooled to its logits. bf16 weights and
 * activations, f32 norms and biases. Like nomicbert it declares a pooled output and no logits, so
 * the engine runs it with no sampler and no KV cache, every sequence whole in one step, and
 * returns each sequence's pooled row.
 *
 * The encoder is laya's (arch/laya/laya.cpp), declared again under the architecture id
 * `modernbert`. A checkpoint names its tensors the way transformers writes them: bare in a
 * ModernBertModel, under `model.` in a ModernBertForSequenceClassification, which adds
 * head.dense, head.norm and classifier. Layer 0 has no attn_norm.
 *
 * ============================== THE SHAPE ==============================
 *
 *   encoder (ModernBERT): token embedding, then LayerNorm; every norm has no bias, no linear has one
 *     h += Wo attn(rope(Wqkv LN_a(h)))       no LN_a on layer 0
 *     h += Wo (gelu(Wi_in LN_m(h)) * Wi_gate LN_m(h))     Wi is one [2 ff, E] tensor, [in | gate]
 *     a final LayerNorm
 *   attention: a `full_attention` layer (layer_types) attends over the whole sequence with the full
 *   rotary theta, the others over |i - j| <= local_attention / 2 with the sliding one; NeoX rotary
 *   over the whole head, scale 1 / sqrt(head_dim)
 *   pooling: every sequence's rows mean-pooled, or its first ([CLS]) row gathered; the pooled row
 *   is cast to f32 and returned, and /v1/embeddings L2-normalises it
 */
#include <arch/rad_arch.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace modernbert {

using namespace rad::arch;

struct Layer {
    bool sliding = false;
    rad_weight w_attn_norm = 0, w_qkv = 0, w_out = 0, w_mlp_norm = 0, w_wi = 0, w_wo = 0;
    rad_op op_attn_norm = 0, op_qkv = 0, op_rope = 0, op_attn = 0, op_out = 0, op_add_attn = 0;
    rad_op op_mlp_norm = 0, op_wi = 0, op_act = 0, op_wo = 0, op_add_mlp = 0;
};

struct Model {
    Names nm{""};
    Geom  g{};
    int64_t F = 0;          /* the encoder's feed-forward width */

    bool classify = false, cls_pool = false;
    int64_t n_labels = 0;

    rad_buf b_o = 0, b_x = 0, b_h = 0, b_qkv = 0, b_att = 0, b_wi = 0, b_ff = 0,
            b_pool = 0, b_pool2 = 0, b_logit = 0, b_pooled = 0;

    rad_weight w_tok = 0, w_emb_norm = 0, w_final_norm = 0;
    rad_weight w_dense = 0, w_head_norm = 0, w_cls = 0, b_cls = 0;
    rad_op op_embed = 0, op_emb_norm = 0, op_final_norm = 0, op_gather = 0;
    rad_op op_mean = 0, op_dense = 0, op_head_act = 0, op_head_norm = 0, op_cls = 0, op_cast = 0;

    std::vector<Layer> layers;
};

static Model g_model[MAX_SLOTS];

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->draft_depth = 0;
    return RAD_OK;
}

/* Which layers attend over the sliding window: `layer_types` as the config states it, or every
 * layer but each global_attn_every_n_layers-th in configs written before transformers 5. */
static int sliding_layers(const RadModelMeta* meta, int64_t n_layer, std::vector<bool>* out) {
    out->assign((size_t)n_layer, false);
    if (const char* lt = rad_meta_gets(meta, "layer_types", nullptr)) {
        int64_t l = 0;
        for (const char* p = lt; *p;) {
            while (*p == ' ') ++p;
            const char* e = p;
            while (*e && *e != ' ') ++e;
            if (e == p) break;
            const std::string t(p, e);
            if (l >= n_layer || (t != "full_attention" && t != "sliding_attention")) return RAD_E_INVAL;
            (*out)[(size_t)l++] = t == "sliding_attention";
            p = e;
        }
        return l == n_layer ? RAD_OK : RAD_E_INVAL;
    }
    const int64_t every = rad_meta_geti(meta, "global_attn_every_n_layers", 0);
    if (every <= 0) return RAD_E_INVAL;
    for (int64_t l = 0; l < n_layer; ++l) (*out)[(size_t)l] = l % every != 0;
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || rad_build_slot(ctx) >= MAX_SLOTS)
        return RAD_E_INVAL;
    if (ctx->world_size > 1) {
        fprintf(stderr, "radiance: modernbert runs on one card (--tp 1)\n");
        return RAD_E_UNSUPPORTED;
    }
    RadArchProbe pr{};
    RAD_ARCH_TRY(probe(meta, &pr));

    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    RAD_ARCH_TRY(geom_from(m.g, meta, ctx, "bf16", RAD_BF16));
    Geom&  g  = m.g;
    Names& nm = m.nm;
    const int64_t T = g.max_tok, E = g.n_embd, S = g.max_seqs;
    m.F = g.n_ff;
    const int64_t F = m.F;

    /* The variant flags this plugin does not serve, refused by name. */
    for (const char* k : { "norm_bias", "attention_bias", "mlp_bias" })
        if (rad_meta_geti(meta, k, 0) != 0) {
            fprintf(stderr, "radiance: modernbert: the encoder sets %s; ModernBERT as transformers "
                            "ships it has no bias there\n", k);
            return RAD_E_UNSUPPORTED;
        }
    auto act_of = [&](const char* key, const char* dflt) -> const char* {
        const char* a = rad_meta_gets(meta, key, dflt);
        if (!std::strcmp(a, "gelu")) return "gelu";
        if (!std::strcmp(a, "gelu_pytorch_tanh")) return "gelu_tanh";
        fprintf(stderr, "radiance: modernbert: %s '%s'; this plugin serves gelu and "
                        "gelu_pytorch_tanh\n", key, a);
        return nullptr;
    };
    const char* act = act_of("hidden_activation", "gelu");
    const char* cact = act_of("classifier_activation", "gelu");
    if (!act || !cact) return RAD_E_UNSUPPORTED;
    m.classify = std::strstr(rad_meta_gets(meta, "architectures", ""),
                             "ForSequenceClassification") != nullptr;
    const char* pooling = rad_meta_gets(meta, "classifier_pooling", "cls");
    if (std::strcmp(pooling, "cls") && std::strcmp(pooling, "mean")) {
        fprintf(stderr, "radiance: modernbert: classifier_pooling '%s' is neither cls nor mean\n",
                pooling);
        return RAD_E_UNSUPPORTED;
    }
    m.cls_pool = !std::strcmp(pooling, "cls");
    if (m.classify) {
        if (rad_meta_geti(meta, "classifier_bias", 0) != 0) {
            fprintf(stderr, "radiance: modernbert: classifier_bias is set; the head's dense is "
                            "served without one\n");
            return RAD_E_UNSUPPORTED;
        }
        char key[32];
        for (;; ++m.n_labels) {            /* id2label.0, id2label.1, ...: one logit a label */
            snprintf(key, sizeof key, "id2label.%lld", (long long)m.n_labels);
            if (!rad_meta_gets(meta, key, nullptr)) break;
        }
        if (m.n_labels < 1) {
            fprintf(stderr, "radiance: modernbert: a sequence classifier whose config numbers no "
                            "id2label\n");
            return RAD_E_INVAL;
        }
    }
    const int64_t P = m.classify ? m.n_labels : E;
    if (g.n_head_kv != g.n_head || g.head_dim * g.n_head != E) {
        fprintf(stderr, "radiance: modernbert: %lld heads of %lld (%lld for keys) do not tile "
                        "hidden %lld\n", (long long)g.n_head, (long long)g.head_dim,
                (long long)g.n_head_kv, (long long)E);
        return RAD_E_INVAL;
    }
    std::vector<bool> sliding;
    if (sliding_layers(meta, g.n_layer, &sliding) != RAD_OK) {
        fprintf(stderr, "radiance: modernbert: neither layer_types (%lld entries of "
                        "full_attention or sliding_attention) nor global_attn_every_n_layers says "
                        "which layers attend locally\n", (long long)g.n_layer);
        return RAD_E_INVAL;
    }
    const int64_t local = rad_meta_geti(meta, "local_attention", 128);
    /* transformers masks the local layers to |i - j| <= local_attention / 2; attn_dense's window
     * keeps |i - j| < window. */
    const int64_t window = local / 2 + 1;
    const double theta_full = rad_meta_getf(meta, "rope_parameters.full_attention.rope_theta",
                                            rad_meta_getf(meta, "global_rope_theta", 160000.0));
    const double theta_slide = rad_meta_getf(meta, "rope_parameters.sliding_attention.rope_theta",
                                             rad_meta_getf(meta, "local_rope_theta", 10000.0));
    if (local < 2 || !(theta_full > 0.0) || !(theta_slide > 0.0)) {
        fprintf(stderr, "radiance: modernbert: local_attention %lld and rotary thetas %g and %g "
                        "are not a ModernBERT model\n", (long long)local, theta_full, theta_slide);
        return RAD_E_INVAL;
    }

    /* ---- activations. b_pool is every sequence's pooled row in bf16, b_pooled the f32 row the
     * engine returns; b_pool2 and b_logit belong to the classifier head. */
    m.b_o    = decl_b(b, nm.f("o"),    RAD_BF16, { T, E });
    m.b_x    = decl_b(b, nm.f("x"),    RAD_BF16, { T, E });
    m.b_h    = decl_b(b, nm.f("h"),    RAD_BF16, { T, E });
    m.b_qkv  = decl_b(b, nm.f("qkv"),  RAD_BF16, { T, 3 * E });
    m.b_att  = decl_b(b, nm.f("attn"), RAD_BF16, { T, E });
    m.b_wi   = decl_b(b, nm.f("wi"),   RAD_BF16, { T, 2 * F });
    m.b_ff   = decl_b(b, nm.f("ff"),   RAD_BF16, { T, F });
    m.b_pool  = decl_b(b, nm.f("pool"),  RAD_BF16, { S, E });
    m.b_pool2 = decl_b(b, nm.f("pool2"), RAD_BF16, { S, E });
    if (m.classify) m.b_logit = decl_b(b, nm.f("logit"), RAD_BF16, { S, P });
    m.b_pooled = decl_b(b, nm.f("pooled"), RAD_F32, { S, P }, RAD_BUF_PERSIST);
    if (!m.b_o || !m.b_x || !m.b_h || !m.b_qkv || !m.b_att || !m.b_wi || !m.b_ff || !m.b_pool ||
        !m.b_pool2 || !m.b_pooled || (m.classify && !m.b_logit))
        return RAD_E_INVAL;
    RAD_ARCH_TRY(rad_declare_pooled(b, m.b_pooled));

    /* ---- weights. Linears and tables bf16, norms and biases f32. The encoder's checkpoint
     * names carry `model.` in a classifier and nothing in a bare model, so every encoder
     * weight names both; the first source the container holds wins. */
    const int A = RAD_ACCESS_PER_TOKEN, N = RAD_SHARD_NONE;
    auto w_enc = [&](const char* name, const char* src, uint32_t dt,
                     std::initializer_list<int64_t> shape, int access = RAD_ACCESS_PER_TOKEN) {
        if (map_copy_alt(b, nm.f("%s", name), nm.ckpt("model.%s", src), nm.ckpt("%s", src)) != RAD_OK)
            return (rad_weight)0;
        return decl_w(b, nm.f("%s", name), dt, shape, access, N, grp_model());
    };
    m.w_tok        = w_enc("token_embd.weight", "embeddings.tok_embeddings.weight", RAD_BF16,
                           { g.n_vocab, E }, RAD_ACCESS_VOCAB);
    m.w_emb_norm   = w_enc("emb_norm.weight", "embeddings.norm.weight", RAD_F32, { E });
    m.w_final_norm = w_enc("output_norm.weight", "final_norm.weight", RAD_F32, { E });
    if (!m.w_tok || !m.w_emb_norm || !m.w_final_norm) return RAD_E_INVAL;
    if (m.classify) {   /* the head keeps its bare checkpoint names; norms and biases are f32 */
        auto w_head = [&](const char* name, const char* src, uint32_t dt,
                          std::initializer_list<int64_t> shape) {
            if (map_copy(b, nm.f("%s", name), nm.ckpt("%s", src)) != RAD_OK) return (rad_weight)0;
            return decl_w(b, nm.f("%s", name), dt, shape, A, N, grp_model());
        };
        m.w_dense     = w_head("cls.dense.weight", "head.dense.weight", RAD_BF16, { E, E });
        m.w_head_norm = w_head("cls.norm.weight", "head.norm.weight", RAD_F32, { E });
        m.w_cls       = w_head("cls.out.weight", "classifier.weight", RAD_BF16, { m.n_labels, E });
        m.b_cls       = w_head("cls.out.bias", "classifier.bias", RAD_F32, { m.n_labels });
        if (!m.w_dense || !m.w_head_norm || !m.w_cls || !m.b_cls) return RAD_E_INVAL;
    }

    /* ---- ops, each kind stated once. */
    auto lnorm = [&](int64_t rows, rad_weight w) {
        return RAD_OP(b, "layernorm",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", E),
                                 RAD_F64("eps", g.eps), RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(w));
    };
    auto gemm = [&](int64_t rows, int64_t n_out, int64_t n_in, rad_weight w) {
        return RAD_OP(b, "gemm_nt",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", n_out), RAD_INT("K", n_in),
                                 RAD_STR("dtype", "bf16")),
                      RAD_WEIGHTS(w));
    };
    auto gemmb = [&](int64_t rows, int64_t n_out, int64_t n_in, const char* act_name, rad_weight w,
                     rad_weight bw) {
        return RAD_OP(b, "gemm_nt_bias",
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", n_out), RAD_INT("K", n_in),
                                 RAD_STR("dtype", "bf16"), RAD_STR("act", act_name)),
                      RAD_WEIGHTS(w, bw));
    };
    auto unary = [&](const char* op, int64_t rows, int64_t n) {
        return RAD_OP(b, op,
                      RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS);
    };
    auto attn = [&](int64_t head_dim, double scale, int64_t win) {
        return win > 0 ? RAD_OP(b, "attn_dense",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", head_dim),
                                           RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                           RAD_STR("dtype", "bf16"), RAD_F64("scale", scale),
                                           RAD_INT("max_seqlen", T), RAD_INT("window", win)),
                                RAD_NOWEIGHTS)
                       : RAD_OP(b, "attn_dense",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", head_dim),
                                           RAD_INT("gqa", 1), RAD_INT("causal", 0),
                                           RAD_STR("dtype", "bf16"), RAD_F64("scale", scale),
                                           RAD_INT("max_seqlen", T)),
                                RAD_NOWEIGHTS);
    };
    auto rope = [&](double theta) {
        return RAD_OP(b, "rope",
                      RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", g.head_dim),
                                 RAD_INT("n_head", g.n_head), RAD_INT("n_head_kv", g.n_head_kv),
                                 RAD_F64("theta", theta), RAD_F64("scale", 1.0),
                                 RAD_STR("mode", "neox")),
                      RAD_NOWEIGHTS);
    };

    m.op_embed = rw(b, RAD_OP(b, "embed_lookup",
                              RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n_embd", E),
                                         RAD_INT("n_vocab", g.n_vocab), RAD_STR("dtype", "bf16"),
                                         RAD_INT("vocab_offset", 0), RAD_F64("mult", 1.0)),
                              RAD_WEIGHTS(m.w_tok)),
                    {}, { m.b_o });
    m.op_emb_norm = rw(b, lnorm(T, m.w_emb_norm), { m.b_o }, { m.b_x });

    m.layers.resize((size_t)g.n_layer);
    for (int64_t l = 0; l < g.n_layer; ++l) {
        Layer& y = m.layers[(size_t)l];
        y.sliding = sliding[(size_t)l];
        const long long ll = (long long)l;
        const RadWeightGroup gl = grp_layer((int)l);
        if (l > 0)
            RAD_ARCH_TRY(map_copy_alt(b, nm.f("blk.%lld.attn_norm.weight", ll),
                                      nm.ckpt("model.layers.%lld.attn_norm.weight", ll),
                                      nm.ckpt("layers.%lld.attn_norm.weight", ll)));
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("blk.%lld.attn_qkv.weight", ll),
                                  nm.ckpt("model.layers.%lld.attn.Wqkv.weight", ll),
                                  nm.ckpt("layers.%lld.attn.Wqkv.weight", ll)));
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("blk.%lld.attn_out.weight", ll),
                                  nm.ckpt("model.layers.%lld.attn.Wo.weight", ll),
                                  nm.ckpt("layers.%lld.attn.Wo.weight", ll)));
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("blk.%lld.ffn_norm.weight", ll),
                                  nm.ckpt("model.layers.%lld.mlp_norm.weight", ll),
                                  nm.ckpt("layers.%lld.mlp_norm.weight", ll)));
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("blk.%lld.ffn_in_gate.weight", ll),
                                  nm.ckpt("model.layers.%lld.mlp.Wi.weight", ll),
                                  nm.ckpt("layers.%lld.mlp.Wi.weight", ll)));
        RAD_ARCH_TRY(map_copy_alt(b, nm.f("blk.%lld.ffn_down.weight", ll),
                                  nm.ckpt("model.layers.%lld.mlp.Wo.weight", ll),
                                  nm.ckpt("layers.%lld.mlp.Wo.weight", ll)));
        if (l > 0)
            y.w_attn_norm = decl_w(b, nm.f("blk.%lld.attn_norm.weight", ll), RAD_F32, { E }, A, N, gl);
        y.w_qkv      = decl_w(b, nm.f("blk.%lld.attn_qkv.weight", ll), RAD_BF16, { 3 * E, E }, A, N, gl);
        y.w_out      = decl_w(b, nm.f("blk.%lld.attn_out.weight", ll), RAD_BF16, { E, E }, A, N, gl);
        y.w_mlp_norm = decl_w(b, nm.f("blk.%lld.ffn_norm.weight", ll), RAD_F32, { E }, A, N, gl);
        y.w_wi       = decl_w(b, nm.f("blk.%lld.ffn_in_gate.weight", ll), RAD_BF16, { 2 * F, E }, A, N, gl);
        y.w_wo       = decl_w(b, nm.f("blk.%lld.ffn_down.weight", ll), RAD_BF16, { E, F }, A, N, gl);
        if ((l > 0 && !y.w_attn_norm) || !y.w_qkv || !y.w_out || !y.w_mlp_norm || !y.w_wi || !y.w_wo)
            return RAD_E_INVAL;

        const rad_buf att_in = l > 0 ? m.b_h : m.b_x;
        if (l > 0) y.op_attn_norm = rw(b, lnorm(T, y.w_attn_norm), { m.b_x }, { m.b_h });
        y.op_qkv  = rw(b, gemm(T, 3 * E, E, y.w_qkv), { att_in }, { m.b_qkv });
        y.op_rope = rw(b, rope(y.sliding ? theta_slide : theta_full), { m.b_qkv }, { m.b_qkv });
        y.op_attn = rw(b, attn(g.head_dim, 1.0 / std::sqrt((double)g.head_dim), y.sliding ? window : 0),
                       { m.b_qkv }, { m.b_att });
        y.op_out  = rw(b, gemm(T, E, E, y.w_out), { m.b_att }, { m.b_o });
        y.op_add_attn = rw(b, unary("add", T, E), { m.b_x, m.b_o }, { m.b_x });
        y.op_mlp_norm = rw(b, lnorm(T, y.w_mlp_norm), { m.b_x }, { m.b_h });
        y.op_wi   = rw(b, gemm(T, 2 * F, E, y.w_wi), { m.b_h }, { m.b_wi });
        y.op_act  = rw(b, RAD_OP(b, "act_mul",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", F),
                                            RAD_STR("act", act), RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { m.b_wi }, { m.b_ff });
        y.op_wo   = rw(b, gemm(T, E, F, y.w_wo), { m.b_ff }, { m.b_o });
        y.op_add_mlp = rw(b, unary("add", T, E), { m.b_x, m.b_o }, { m.b_x });
        if ((l > 0 && !y.op_attn_norm) || !y.op_qkv || !y.op_rope || !y.op_attn || !y.op_out ||
            !y.op_add_attn || !y.op_mlp_norm || !y.op_wi || !y.op_act || !y.op_wo || !y.op_add_mlp)
            return RAD_E_INVAL;
    }
    m.op_final_norm = rw(b, lnorm(T, m.w_final_norm), { m.b_x }, { m.b_h });

    /* ---- pooling: one row a sequence, the classifier head's input or the embedding. */
    if (m.cls_pool)
        m.op_gather = rw(b, unary("gather_rows", S, E), { m.b_h }, { m.b_pool });
    else
        m.op_mean = rw(b, RAD_OP(b, "seg_mean",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", E),
                                            RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { m.b_h }, { m.b_pool });
    if (!m.classify)
        m.op_cast = cast_op(b, S, E, "bf16", "f32", m.b_pool, m.b_pooled);
    if ((m.cls_pool ? !m.op_gather : !m.op_mean) || (!m.classify && !m.op_cast)) return RAD_E_INVAL;
    if (m.classify) {   /* transformers' head: norm(act(dense(pooled))), then the classifier */
        m.op_dense     = rw(b, gemm(S, E, E, m.w_dense), { m.b_pool }, { m.b_pool2 });
        m.op_head_act  = rw(b, unary(cact, S, E), { m.b_pool2 }, { m.b_pool2 });
        m.op_head_norm = rw(b, lnorm(S, m.w_head_norm), { m.b_pool2 }, { m.b_pool });
        m.op_cls       = rw(b, gemmb(S, P, E, "none", m.w_cls, m.b_cls), { m.b_pool }, { m.b_logit });
        m.op_cast      = cast_op(b, S, P, "bf16", "f32", m.b_logit, m.b_pooled);
        if (!m.op_dense || !m.op_head_act || !m.op_head_norm || !m.op_cls || !m.op_cast)
            return RAD_E_INVAL;
    }
    if (!m.op_embed || !m.op_emb_norm || !m.op_final_norm) return RAD_E_INVAL;

    int64_t n_sliding = 0;
    for (bool s : sliding) n_sliding += s ? 1 : 0;
    rad_note(b, "modernbert: %lld layers (%lld sliding over %lld, rotary %g and %g), hidden %lld, "
                "ffn %lld, %lld heads of %lld; %s-pooled to %lld %s",
             (long long)g.n_layer, (long long)n_sliding, (long long)local, theta_full, theta_slide,
             (long long)E, (long long)F, (long long)g.n_head, (long long)g.head_dim,
             m.cls_pool ? "cls" : "mean", (long long)P, m.classify ? "logits" : "dimensions");
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    const Geom& g = m.g;
    const int64_t T = batch->n_tok, S = batch->n_seq, E = g.n_embd, F = m.F;
    if (T <= 0 || S <= 0) return;
    if (!batch->cu_seqlens) {
        rad_step_fail(c, "modernbert: the step carries no sequence bounds");
        return;
    }
    const RadOperand cu  = praw(batch->cu_seqlens, RAD_I32, S + 1);
    const RadOperand pos = praw(batch->positions, RAD_I32, T);

    /* ---- the encoder over every sequence at once. */
    RAD_ISSUE_N(c, m.op_embed, T, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_o, T));
    RAD_ISSUE_N(c, m.op_emb_norm, T, brows(m.b_o, T), RAD_W(m.w_emb_norm), RAD_NONE, brows(m.b_x, T));
    for (size_t l = 0; l < m.layers.size(); ++l) {
        const Layer& y = m.layers[l];
        rad_buf att_in = m.b_x;
        if (l > 0) {
            RAD_ISSUE_N(c, y.op_attn_norm, T, brows(m.b_x, T), RAD_W(y.w_attn_norm), RAD_NONE,
                        brows(m.b_h, T));
            att_in = m.b_h;
        }
        RAD_ISSUE_N(c, y.op_qkv, T, brows(att_in, T), RAD_W(y.w_qkv), brows(m.b_qkv, T));
        RAD_ISSUE_N(c, y.op_rope, T, brows(m.b_qkv, T), pos);
        RAD_ISSUE_N(c, y.op_attn, T, bcol(m.b_qkv, 0, E, T), bcol(m.b_qkv, E, E, T),
                    bcol(m.b_qkv, 2 * E, E, T), cu, brows(m.b_att, T));
        RAD_ISSUE_N(c, y.op_out, T, brows(m.b_att, T), RAD_W(y.w_out), brows(m.b_o, T));
        RAD_ISSUE_N(c, y.op_add_attn, T, brows(m.b_x, T), brows(m.b_o, T), brows(m.b_x, T));
        RAD_ISSUE_N(c, y.op_mlp_norm, T, brows(m.b_x, T), RAD_W(y.w_mlp_norm), RAD_NONE,
                    brows(m.b_h, T));
        RAD_ISSUE_N(c, y.op_wi, T, brows(m.b_h, T), RAD_W(y.w_wi), brows(m.b_wi, T));
        RAD_ISSUE_N(c, y.op_act, T, bcol(m.b_wi, 0, F, T), bcol(m.b_wi, F, F, T), brows(m.b_ff, T));
        RAD_ISSUE_N(c, y.op_wo, T, brows(m.b_ff, T), RAD_W(y.w_wo), brows(m.b_o, T));
        RAD_ISSUE_N(c, y.op_add_mlp, T, brows(m.b_x, T), brows(m.b_o, T), brows(m.b_x, T));
    }
    RAD_ISSUE_N(c, m.op_final_norm, T, brows(m.b_x, T), RAD_W(m.w_final_norm), RAD_NONE,
                brows(m.b_h, T));

    /* ---- one pooled row a sequence. */
    if (m.cls_pool)   /* each sequence's first row: cu_seqlens[s] is where sequence s starts */
        RAD_ISSUE_N(c, m.op_gather, S, brows(m.b_h, T), praw(batch->cu_seqlens, RAD_I32, S),
                    brows(m.b_pool, S));
    else
        RAD_ISSUE(c, m.op_mean, brows(m.b_h, T), cu, brows(m.b_pool, S));
    if (!m.classify)
        RAD_ISSUE_N(c, m.op_cast, S, brows(m.b_pool, S), brows(m.b_pooled, S));
    if (m.classify) {
        RAD_ISSUE_N(c, m.op_dense, S, brows(m.b_pool, S), RAD_W(m.w_dense), brows(m.b_pool2, S));
        RAD_ISSUE_N(c, m.op_head_act, S, brows(m.b_pool2, S), brows(m.b_pool2, S));
        RAD_ISSUE_N(c, m.op_head_norm, S, brows(m.b_pool2, S), RAD_W(m.w_head_norm), RAD_NONE,
                    brows(m.b_pool, S));
        RAD_ISSUE_N(c, m.op_cls, S, brows(m.b_pool, S), RAD_W(m.w_cls), RAD_W(m.b_cls), RAD_NONE,
                    brows(m.b_logit, S));
        RAD_ISSUE_N(c, m.op_cast, S, brows(m.b_logit, S), brows(m.b_pooled, S));
    }
}

}  /* namespace modernbert */

/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(modernbert, "modernbert", "", "0.1.0",
                "ModernBERT as transformers ships it: a ModernBertModel pooled (mean or [CLS]) to "
                "an embedding on /v1/embeddings, a ModernBertForSequenceClassification to its "
                "logits; bf16")
RAD_ARCH_PROBE(modernbert)
