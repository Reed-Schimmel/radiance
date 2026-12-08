/* readout_w8a8 -- the 255-code decision readout models over the rotated int8 (IQ8R) Qwen3.5
 * trunk of qwen35_w8a8, served on /v1/systemone.
 *
 * arch/qwen35_fp8/qwen35_fp8.cpp built again as qwen35_w8a8 is (QWEN35_W8A8), under its own
 * namespace and the architecture id `readout`: the trunk's declare is that file's, asked for whole
 * prompts read both ways, no lm_head and the recurrent-depth blocks' boundaries left whole in the
 * residual stream (TrunkOptions); this file adds the readout and the step, as readout_bf16 does
 * over the bf16 trunk (arch/common/rad_block_readout.h). The readout itself stays bf16. A
 * container selects it with `rad-convert --arch readout --set decision.type=readout` and an IQ8R
 * recipe (data/recipes/qwen35-readout-iq8r.recipe).
 */
#define QWEN35_W8A8    1
#define QWEN35_NS      qwen35_readout_w8a8
#define QWEN35_ARCH_ID "readout"
#define RAD_ARCH_NO_EXPORTS 1
#include "../qwen35_fp8/qwen35_fp8.cpp"
#undef RAD_ARCH_NO_EXPORTS

#include <arch/rad_block_readout.h>

#include <cstdio>

namespace readout_w8a8 {

using namespace rad::arch;
namespace trunk = qwen35_readout_w8a8;

static ReadoutHead    g_head[MAX_SLOTS];
static ReadoutMidloop g_loop[MAX_SLOTS];

static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    RAD_ARCH_TRY(trunk::probe(meta, out));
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
        std::fprintf(stderr, "radiance: readout_w8a8 serves a container converted with --arch "
                             "readout --set decision.type=readout; this one declares no "
                             "decision readout\n");
        return RAD_E_INVAL;
    }
    ReadoutMidloop& loop = g_loop[slot];
    loop = ReadoutMidloop{};
    RAD_ARCH_TRY(loop.parse(meta, meta->n_layers));

    trunk::TrunkOptions opt;
    opt.whole_prompts = true;
    opt.lm_head = false;
    opt.vision_gated = true;
    opt.n_whole_x = loop.whole_x(opt.whole_x, (int)(sizeof opt.whole_x / sizeof opt.whole_x[0]));
    if (opt.n_whole_x < 0) return RAD_E_INVAL;
    RAD_ARCH_TRY(trunk::declare_trunk(b, meta, ctx, opt));
    trunk::Model& m = trunk::g_model[slot];
    ReadoutHead& h = g_head[slot];
    h = ReadoutHead{};
    RAD_ARCH_TRY(h.declare(b, meta, m.nm, m.g, m.w_out_norm, 1.0));
    RAD_ARCH_TRY(loop.declare(b, m.nm, m.g, m.b_x));
    RAD_ARCH_TRY(h.declare_ops(b, m.nm, m.g, m.b_x));
    if (loop.on())
        rad_note(b, "recurrent depth: %d block(s) from layer %d, %d passes each", loop.n_blocks,
                 loop.first[0], loop.passes);
    return RAD_OK;
}

static void step(RadCtx* c, const RadBatch* batch) {
    trunk::Model& m = trunk::g_model[rad_slot(c)];
    if (batch->enc) {
        m.vit.step(c, batch);
        return;
    }
    if (!readout_step_ok(c, batch, m.g)) return;
    const int64_t T = batch->n_tok;
    RAD_ISSUE(c, m.op_embed, praw(batch->token_ids, RAD_I32, T), RAD_W(m.w_tok), brows(m.b_x, T));
    m.mrows.step(c, batch, m.b_x, T);
    /* At two ranks the vocabulary-sharded embedding's reduction, where layer 0's norm does not
     * fold it (the trunk's step issues it likewise). */
    if (m.op_embed_ar && !ar_wire_is_exact(m.g, T))
        RAD_ISSUE_N(c, m.op_embed_ar, T * m.g.n_embd, brows(m.b_x, T), RAD_NONE);
    /* The rope table the fused attention prologue reads, on the steps it serves (as the trunk's
     * step fills it). */
    if (m.op_rope_cs && T <= qk_fuse_rows(m.g) && !rope_mixed(batch))
        RAD_ISSUE_N(c, m.op_rope_cs, T, rope_pos1(batch, T), RAD_B(m.b_rope_cs));
    g_loop[rad_slot(c)].run(c, (int64_t)m.layers.size(), T, m.b_x, [&](int64_t li) {
        const trunk::Layer& l = m.layers[(size_t)li];
        if (l.full) l.attn.step(c, batch);
        else        l.gdn.step(c, batch);
        l.mlp.step(c, batch);
        l.proj.step(c, batch, 0, T);
    });
    g_head[rad_slot(c)].step(c, batch, m.b_x);
}

}  /* namespace readout_w8a8 */

RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PROBE(readout_w8a8)
RAD_ARCH_PLUGIN(readout_w8a8, "readout", "w8a8_fwht128", "0.1.0",
                "255-code decision readout models (GLiDE, PKU-KCL-Meteor, Adjudex, pplx-decider): "
                "the Qwen3.5 trunk of qwen35_w8a8, rotated int8 (IQ8R), its full attention over "
                "the whole prompt, for /v1/systemone")
