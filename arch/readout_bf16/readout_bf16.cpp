/* readout_bf16 -- the 255-code decision readout models (GLiDE, PKU-KCL-Meteor, Adjudex,
 * pplx-decider) over the Qwen3.5 trunk of qwen35_bf16, bf16, served on /v1/systemone.
 *
 * This is arch/qwen35_bf16/qwen35_bf16.cpp built again under its own architecture id, as clef
 * is: the trunk's declare is that file's, asked for whole prompts read both ways and no lm_head
 * (qwen35_bf16::TrunkOptions), and this file adds the readout, the recurrent depth and the step
 * (arch/common/rad_block_readout.h). A container selects it with `rad-convert --arch readout`
 * and `decision.type=readout`, which reads decision_config.json and readout.safetensors beside
 * the checkpoint (tools/rad_convert.cpp, readout_metadata).
 */
#define RAD_ARCH_NO_EXPORTS 1
#include "../qwen35_bf16/qwen35_bf16.cpp"
#undef RAD_ARCH_NO_EXPORTS

#include <arch/rad_block_readout.h>

#include <cstdio>

namespace readout_bf16 {

using namespace rad::arch;

/* Per instance, beside the trunk's own state (qwen35_bf16::g_model). */
static ReadoutHead    g_head[MAX_SLOTS];
static ReadoutMidloop g_loop[MAX_SLOTS];

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    RAD_ARCH_TRY(qwen35_bf16::probe(meta, out));
    /* No drafter and no steering: a decision model generates nothing. */
    out->draft_depth = 0;
    out->draft_depth_fixed = 0;
    out->tree_pays = 0;
    out->control_vector_ok = 0;
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx) return RAD_E_INVAL;
    const int slot = rad_build_slot(ctx);
    if (ctx->rank < 0 || ctx->rank >= MAX_RANKS || slot < 0 || slot >= MAX_SLOTS)
        return RAD_E_INVAL;
    if (!ReadoutHead::present(meta)) {
        std::fprintf(stderr, "radiance: readout_bf16 serves a container converted with --arch "
                             "readout --set decision.type=readout; this one declares no "
                             "decision readout\n");
        return RAD_E_INVAL;
    }
    ReadoutMidloop& loop = g_loop[slot];
    loop = ReadoutMidloop{};
    RAD_ARCH_TRY(loop.parse(meta, meta->n_layers));

    qwen35_bf16::TrunkOptions opt;
    opt.whole_prompts = true;
    opt.lm_head = false;
    opt.vision_gated = true;
    opt.n_whole_x = loop.whole_x(opt.whole_x, (int)(sizeof opt.whole_x / sizeof opt.whole_x[0]));
    if (opt.n_whole_x < 0) return RAD_E_INVAL;
    RAD_ARCH_TRY(qwen35_bf16::declare_trunk(b, meta, ctx, opt));
    qwen35_bf16::Model& m = qwen35_bf16::g_model[slot];
    ReadoutHead& h = g_head[slot];
    h = ReadoutHead{};
    /* The trunk's final norm is GemmaRMSNorm, x_hat * (1 + w) (qwen35_bf16.cpp). */
    RAD_ARCH_TRY(h.declare(b, meta, m.nm, m.g, m.w_out_norm, 1.0));
    RAD_ARCH_TRY(loop.declare(b, m.nm, m.g, m.b_x));
    RAD_ARCH_TRY(h.declare_ops(b, m.nm, m.g, m.b_x));
    if (loop.on())
        rad_note(b, "recurrent depth: %d block(s) from layer %d, %d passes each", loop.n_blocks,
                 loop.first[0], loop.passes);
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    qwen35_bf16::Model& m = qwen35_bf16::g_model[rad_slot(c)];
    /* An encoder pass runs only the vision tower. */
    if (batch->enc) {
        m.vit.step(c, batch);
        return;
    }
    if (!readout_step_ok(c, batch, m.g)) return;
    const int64_t T = batch->n_tok;
    RAD_ISSUE(c, m.op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_x, T));
    m.mrows.step(c, batch, m.b_x, T);
    /* At two ranks the vocabulary-sharded embedding's reduction (the trunk's step issues it here). */
    if (m.op_embed_ar)
        RAD_ISSUE_N(c, m.op_embed_ar, T * m.g.n_embd, brows(m.b_x, T), RAD_NONE);
    g_loop[rad_slot(c)].run(c, (int64_t)m.layers.size(), T, m.b_x, [&](int64_t li) {
        const qwen35_bf16::Layer& l = m.layers[(size_t)li];
        if (l.full) l.attn.step(c, batch);
        else        l.gdn.step(c, batch);
        l.mlp.step(c, batch);
        l.proj.step(c, batch, 0, T);
    });
    g_head[rad_slot(c)].step(c, batch, m.b_x);
}

}  /* namespace readout_bf16 */

/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(readout_bf16)
RAD_ARCH_PLUGIN(readout_bf16, "readout", "", "0.1.0",
                "255-code decision readout models (GLiDE, PKU-KCL-Meteor, Adjudex, pplx-decider): "
                "the Qwen3.5 trunk of qwen35_bf16, bf16, its full attention over the whole "
                "prompt, for /v1/systemone")
