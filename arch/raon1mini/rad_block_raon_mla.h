/* rad_block_raon_mla.h -- Raon-1 gated MLA attention, bf16 operands, absorbed latent cache.
 * No positional encoding anywhere.
 *
 *   q_a gemm -> rmsnorm -> q_b gemm, row-split at the weight:
 *       q_nope [tok, H*128]   q_pe [tok, H*64]
 *   kv_a gemm -> [tok, 576] = latent | shared pe; rmsnorm(latent columns) in place,
 *       the pe tail un-normed; kv_store writes that row whole (one kv head a token).
 *   mla_project(absorb)  q_nope x kv_b -> q_latent [tok, H*512]
 *   mla_attn_paged       q_latent|q_pe against the cache rows -> context [tok, H*512]
 *   mla_project(expand)  context x kv_b -> per-head values [tok, H*128]
 *   -> mul sigmoid(g_proj(x)) -> o gemm
 *
 * KRAFTON Raon-1 (mini and nano share this attention). The oracle is the released
 * modeling_raon1_mini.py, class Raon1MiniMLA; its docstring is the authority for what this block
 * does and does not do:
 *
 *   * NO RoPE. The 64 "rope" channels are extra unrotated key/query channels SHARED across heads
 *     (`k_pe` expanded over heads). There is no rotary op in this block and no cos/sin operand in
 *     the step; a plugin that reaches for decl_rope here is copying from rad_block_attn_gated_q.h.
 *     The absorbed form passes those channels through mla_attn_paged's rope_dim slot: the kernel
 *     only dots them against the cache row's pe tail, rotation-free, and the cache carries one pe
 *     row a token (a single kv head) -- exactly the oracle's shared-k_pe expansion.
 *   * Scores are 192-wide dot products (128 nope + the 64 shared channels), so the softmax scale
 *     is 1/sqrt(192) = 1/sqrt(qk) and is passed explicitly; mla_attn_paged has no default scale.
 *   * Both latent norms are plain RMS norms with the checkpoint gain plus one and
 *     `mla_latent_norm_eps` 1e-6 -- the config's own epsilon, NOT the geom's rms_norm_eps; it
 *     arrives through Config::eps, which the architecture reads from the checkpoint.
 *   * The output gate multiplies the attention context in the ACTIVATION dtype:
 *     `context * torch.sigmoid(g_proj(hidden))` with both operands bf16, before `o_proj`. The gate
 *     is per value channel (g_proj is [heads*v, n_embd]), not a head scalar, so it does NOT use
 *     mla_attn_paged's optional per-head gate operand (a [tok, >=heads] column of logits the
 *     kernel sigmoidises against a whole head); it is applied after the expand, where the context
 *     is the per-head v the oracle gates. Keep the sigmoid and the mul in the block's dtype; an
 *     fp32 gate here does not match the released reference bit plan.
 *
 * The form is the absorbed one: the cache stores the 576-wide latent row (one kv head), and the
 * kv_b projections ride the attention through mla_project's absorb and expand -- the same pair of
 * ops and the same cache geometry bailing_hybrid serves, so every op here exists in the kernel
 * libraries. Absorb and expand against kv_b are exact: the scores of q_nope . Wkv_nope^T equal the
 * materialized q . k, and expand maps the latent context to exactly the materialized per-head v
 * (the softmax weights are the same row for row), so the gate lands on the oracle's tensor.
 */
#ifndef RAD_BLOCK_RAON_MLA_H
#define RAD_BLOCK_RAON_MLA_H

#include <cmath>

#include <arch/rad_arch.h>
#include "rad_norm_bf16.h"

namespace rad {
namespace arch {

struct RaonMlaBF16 {
    /* Geometry of the attention. Values are the released config's (config.json):
     * heads 40, qk_nope 128, qk_pe 64, v 128, q_lora 576, kv_lora 512, eps 1e-6.
     * The architecture pins them from the checkpoint; the block declares shapes from the struct,
     * never from Geom's head_dim, which describes the rotary-era dense blocks and would be wrong
     * here (qk 192 / v 128 split). */
    struct Config {
        int64_t heads   = 40;
        int64_t nope    = 128;   /* per-head unrotated key/query width */
        int64_t pe      = 64;    /* shared channels appended to every head's key and query */
        int64_t v       = 128;   /* per-head value width */
        int64_t q_lora  = 576;
        int64_t kv_lora = 512;
        double  eps     = 1e-6;  /* mla_latent_norm_eps, both latent norms */
        bool    gate    = true;  /* mla_use_output_gate; true in every released checkpoint */
        int64_t qk()  const { return nope + pe; }        /* 192: the score width */
        int64_t cw()  const { return kv_lora + pe; }     /* 576: the cache row */
        int64_t qd()  const { return heads * (nope + pe); }   /* q_b rows a token */
        int64_t vd()  const { return heads * v; }             /* per-head v rows a token */
        int64_t knvw() const { return nope + v; }              /* per-head kv_b row width, 256 */
    };

    /* Activation buffers, declared once by the plugin and shared by every layer of this kind.
     * `h` (the normed input, then the o output) and `value` (the expanded, then gated, values)
     * are ActQ so the int8 latent / gate / output projections can self-quantise the bf16 plane
     * the norm and the expand/gate write (q8_fed false); in the bf16 recipe only the plane is
     * read, as before. */
    struct Wire {
        rad_buf x     = 0;   /* [max_tok, n_embd]          the residual stream */
        ActQ  h       = {};  /* [max_tok, n_embd]          normed input, then the o output */
        rad_buf qlat  = 0;   /* [max_tok, q_lora]          q_a out, then normed in place */
        rad_buf kflat = 0;   /* [max_tok, kv_lora + pe]    kv_a out: latent | shared pe */
        rad_buf qn    = 0;   /* [max_tok, heads*nope]      q_b's nope rows */
        rad_buf qpe   = 0;   /* [max_tok, heads*pe]        q_b's pe rows (never rotated) */
        rad_buf q_lat = 0;   /* [max_tok, heads*kv_lora]   absorbed query */
        rad_buf attn  = 0;   /* [max_tok, heads*kv_lora]   attention context (latent) */
        ActQ  value   = {};  /* [max_tok, heads*v]         expanded values, then gated */
        rad_buf gate  = 0;   /* [max_tok, heads*v]         g_proj out, then sigmoid in place */
    };

    /* Checkpoint-side names, supplied by the plugin (spec §2.4). The names are the released
     * module paths so the converter map stays greppable against the oracle. */
    struct Src {
        const char* norm      = nullptr;  /* input_layernorm.weight */
        const char* q_a       = nullptr;  /* self_attn.q_a_proj.weight */
        const char* q_a_norm  = nullptr;  /* self_attn.q_a_layernorm.weight */
        const char* q_b       = nullptr;  /* self_attn.q_b_proj.weight */
        const char* kv_a      = nullptr;  /* self_attn.kv_a_proj_with_mqa.weight */
        const char* kv_a_norm = nullptr;  /* self_attn.kv_a_layernorm.weight */
        const char* kv_b      = nullptr;  /* self_attn.kv_b_proj.weight */
        const char* gate      = nullptr;  /* self_attn.g_proj.weight (gate config) */
        const char* o         = nullptr;  /* self_attn.o_proj.weight */
    };

    Geom        g{};
    Config      c{};
    Wire        w{};
    int         layer = 0;
    rad_kvgroup kv    = 0;

    /* One page is 16 tokens; the first op after the group to carry a block size claims it
     * (rad_builder.cpp, find_kv_consumer), so the ops are declared at it and it is read back to
     * check -- never asked for before the ops exist. */
    static constexpr int64_t kBlock = 16;

    rad_weight w_norm = 0, w_q_a_norm = 0, w_q_nope = 0, w_q_pe = 0;
    rad_weight w_kv_a_norm = 0, w_kv_b = 0;

    rad_op op_q_a_norm = 0, op_q_nope = 0, op_q_pe = 0;
    rad_op op_kv_norm = 0, op_store = 0;
    rad_op op_absorb = 0, op_attn = 0, op_expand = 0;
    rad_op op_sigmoid = 0, op_gate = 0;
    rad_op op_ar = 0, op_add = 0;
    /* The q latent, kv latent, gate and output projections are encoding-driven (LinearQ): the
     * released checkpoint ships them bf16, so the bf16 recipe serves them unchanged, but a
     * rotated-int8 (IQ8_R) recipe quantises them, reading the normed input and the gated values
     * self-quantising from the bf16 plane. The q_nope / q_rope projections stay bf16 (their
     * K = q_lora = 576 is not a 256 block) and ride the raw GEMMs below. */
    LinearQ lq_q_a{}, lq_kv_a{}, lq_gate{}, lq_out{};
    NormBF16 nq{};
    bool ar_out = false;

    int  declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup group,
                 const Config& cfg, const Wire& wire, const Src& src, bool fold = false,
                 bool add_out = true, bool ar_in = false, bool ar_out_ = false);
    void step(RadCtx* c, const RadBatch* batch) const;
};

inline int RaonMlaBF16::declare(RadBuilder* b, Names& nm, const Geom& geom, int l,
                                rad_kvgroup group, const Config& cfg, const Wire& wire,
                                const Src& src, bool fold, bool add_out, bool ar_in,
                                bool ar_out_) {
    ar_out = ar_out_;
    g = geom; c = cfg; w = wire; layer = l; kv = group;

    const int64_t qk    = c.qk();      /* 192 */
    const int64_t cw    = c.cw();      /* 576: the cache row */
    const int64_t v_dim = c.vd();      /* heads*v  */
    const int64_t lat   = c.kv_lora;   /* 512 */

    if (c.heads < 1 || c.nope < 1 || c.pe < 1 || c.v < 1 || c.q_lora < 1 || lat < 1)
        return RAD_E_INVAL;
    /* KV-head replication is unsupported for the same reason rad_block_attn_gated_q.h states: the
     * row shard below hands a rank whole heads only up to the head count. */
    if (g.world > c.heads) {
        fprintf(stderr, "radiance: %s cannot serve world_size = %d with %lld heads\n",
                __func__, g.world, (long long)c.heads);
        return RAD_E_UNSUPPORTED;
    }
    RAD_ARCH_TRY(rad_bind_layer_kv(b, l, kv));
    const auto grp = grp_layer(l);

    /* ---- weights, [out, in] as checkpoints have them. The q_b projections row-shard by head
     * (their rows are head-major blocks); the latent projections q_a, kv_a are full-width and
     * replicated; o_proj column-shards with the partial-sum all-reduce. The q latent, kv latent,
     * gate and output projections are encoding-driven (LinearQ): their name maps are made by
     * lq_*.declare below, so they have no map_copy here. */
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_norm.weight", l),     src.norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_q_a_norm.weight", l), src.q_a_norm));
    /* q_b stores one head-major [nope | pe] row per head (out_features heads*qk); the two GEMMs
     * read row windows of it. Successive ROWS maps for one name extend it in call order
     * (rad_builder.h), eight heads a map. */
    auto part = [&](const char* name, int64_t off, int64_t width) -> int {
        for (int64_t h0 = 0; h0 < c.heads; h0 += 8) {
            RadNameMap m = map_base(name, RAD_MAP_ROWS);
            for (int64_t h = h0; h < std::min(h0 + 8, c.heads); ++h) {
                m.src[m.n_src] = src.q_b;
                m.src_index[m.n_src] = (int)(h * qk + off);
                m.src_rows[m.n_src] = (int)width;
                ++m.n_src;
            }
            RAD_ARCH_TRY(rad_decl_name_map(b, &m));
        }
        return RAD_OK;
    };
    RAD_ARCH_TRY(part(nm.f("blk.%d.attn_q_rope.weight", l), c.nope, c.pe));
    RAD_ARCH_TRY(part(nm.f("blk.%d.attn_q_nope.weight", l), 0, c.nope));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_kv_a_norm.weight", l), src.kv_a_norm));
    RAD_ARCH_TRY(map_copy(b, nm.f("blk.%d.attn_kv_b.weight", l),     src.kv_b));

    w_norm = decl_w(b, nm.f("blk.%d.attn_norm.weight", l), RAD_F32, {g.n_embd},
                    RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
    RAD_ARCH_TRY(lq_q_a.declare(b, nm, g, nm.f("blk.%d.attn_q_a", l), c.q_lora, g.n_embd,
                                RAD_SHARD_NONE, grp, {src.q_a}, w.h, w.qlat));
    /* The gain vectors are shared across heads and tiny: replicated. */
    w_q_a_norm = decl_w(b, nm.f("blk.%d.attn_q_a_norm.weight", l), RAD_F32, {c.q_lora},
                        RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
    const LinearBF16 q_nope = decl_linear_bf16(b, g, nm.f("blk.%d.attn_q_nope.weight", l),
                                               {c.heads * c.nope, c.q_lora}, RAD_SHARD_ROW, grp);
    const LinearBF16 q_pe = decl_linear_bf16(b, g, nm.f("blk.%d.attn_q_rope.weight", l),
                                             {c.heads * c.pe, c.q_lora}, RAD_SHARD_ROW, grp);
    RAD_ARCH_TRY(lq_kv_a.declare(b, nm, g, nm.f("blk.%d.attn_kv_a", l), cw, g.n_embd,
                                 RAD_SHARD_NONE, grp, {src.kv_a}, w.h, w.kflat));
    w_kv_a_norm = decl_w(b, nm.f("blk.%d.attn_kv_a_norm.weight", l), RAD_F32, {lat},
                         RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp);
    /* kv_b is not a GEMM's weight: mla_project reads its per-head [k_nope | v] row windows as
     * the absorb's and the expand's projection (as bailing_hybrid's kv_b). */
    w_kv_b = decl_w(b, nm.f("blk.%d.attn_kv_b.weight", l), RAD_BF16,
                    {c.heads * c.knvw(), lat}, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp);
    if (c.gate)
        RAD_ARCH_TRY(lq_gate.declare(b, nm, g, nm.f("blk.%d.attn_gate", l), v_dim, g.n_embd,
                                     RAD_SHARD_ROW, grp, {src.gate}, w.h, w.gate));
    RAD_ARCH_TRY(lq_out.declare(b, nm, g, nm.f("blk.%d.attn_output", l), g.n_embd, v_dim,
                                RAD_SHARD_COL, grp, {src.o}, w.value, w.h.x));
    w_q_nope = q_nope.w; w_q_pe = q_pe.w;
    if (!w_norm || !w_q_a_norm || !w_kv_a_norm || !w_kv_b) return RAD_E_INVAL;

    /* The input norm is the shared bf16 fold (its `add_out`/`ar_in` mirror AttnGatedBF16); it
     * writes the normed plane w.h.x, which the int8 latent / gate projections self-quantise. */
    RAD_ARCH_TRY(nq.declare(b, g, w_norm, w.x, w.h.x, fold, ar_in));

    /* Latent norm: gain-plus-one (wadd), the MLA epsilon from the config, NOT g.eps. In place,
     * safe as every row-local norm (the scale is computed before the row is written). */
    op_q_a_norm = rw(b, RAD_OP(b, "rmsnorm",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", c.q_lora),
                                    RAD_F64("eps", c.eps), RAD_F64("wadd", g.wadd),
                                    RAD_STR("dtype", g.dtype)),
                         RAD_WEIGHTS(w_q_a_norm)),
                     {w.qlat}, {w.qlat});
    op_q_nope = rw(b, RAD_OP(b, "gemm_nt",
                       RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", c.heads * c.nope),
                                  RAD_INT("K", c.q_lora), RAD_STR("dtype", q_nope.dtype)),
                       RAD_WEIGHTS(w_q_nope)),
                   {w.qlat}, {w.qn});
    op_q_pe = rw(b, RAD_OP(b, "gemm_nt",
                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", c.heads * c.pe),
                                RAD_INT("K", c.q_lora), RAD_STR("dtype", q_pe.dtype)),
                     RAD_WEIGHTS(w_q_pe)),
                 {w.qlat}, {w.qpe});

    /* The normed latent overwrites its own columns of the cache row (the read is a column view at
     * issue); the pe tail is NOT normed (the oracle does not norm k_pe). */
    op_kv_norm = rw(b, RAD_OP(b, "rmsnorm",
                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", lat),
                                     RAD_F64("eps", c.eps), RAD_F64("wadd", g.wadd),
                                     RAD_STR("dtype", g.dtype)),
                          RAD_WEIGHTS(w_kv_a_norm)),
                      {w.kflat}, {w.kflat});
    /* The whole 576-wide row is the cache: kv_store splits it at cw/2 into its k and v operands
     * and the halves land back-to-back (the split point is arbitrary -- attention reads the row
     * whole). */
    op_store = rw(b, RAD_OP(b, "kv_store",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("head_dim", cw / 2),
                                       RAD_INT("n_head_kv", 1), RAD_INT("block_size", kBlock),
                                       RAD_STR("kv_dtype", g.kv_dtype)),
                            RAD_NOWEIGHTS),
                   {w.kflat}, {});

    /* The absorbed query and the paged latent attention -- bailing_hybrid's pair, without the
     * rope ops: the pe channels reach the kernel unrotated by design. */
    op_absorb = rw(b, RAD_OP(b, "mla_project",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", c.heads),
                                        RAD_INT("head_dim", c.nope), RAD_INT("latent_dim", lat),
                                        RAD_STR("mode", "absorb"), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(w_kv_b)),
                   {w.qn}, {w.q_lat});
    /* No gate operand: the kernel's is a head scalar, this model's is a per-channel column of
     * logits applied to the expanded values (see the header); RAD_NONE keeps the slot absent. */
    op_attn = rw(b, RAD_OP(b, "mla_attn_paged",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", c.heads),
                                      RAD_INT("latent_dim", lat), RAD_INT("rope_dim", c.pe),
                                      RAD_INT("block_size", kBlock),
                                      RAD_F64("scale", 1.0 / std::sqrt((double)qk)),
                                      RAD_STR("dtype", g.dtype)),
                           RAD_NOWEIGHTS),
                 {w.q_lat, w.qpe}, {w.attn});
    op_expand = rw(b, RAD_OP(b, "mla_project",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", c.heads),
                                        RAD_INT("head_dim", c.v), RAD_INT("latent_dim", lat),
                                        RAD_STR("mode", "expand"), RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(w_kv_b)),
                   {w.attn}, {w.value.x});
    if (!op_store || !op_absorb || !op_attn || !op_expand) return RAD_E_INVAL;

    const int64_t block = rad_kv_block_size(b, kv);
    if (block != kBlock) {
        fprintf(stderr, "radiance: raon1mini: the latent cache's block is %lld tokens and its "
                        "ops are declared at %lld\n",
                (long long)block, (long long)kBlock);
        return RAD_E_INVAL;
    }

    if (c.gate) {
        /* sigmoid + mul stay in the activation dtype, matching the oracle's bf16
         * `context * sigmoid(g_proj(hidden))`, on the expanded values. */
        op_sigmoid = rw(b, RAD_OP(b, "sigmoid",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", v_dim),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_NOWEIGHTS),
                        {w.gate}, {w.gate});
        op_gate = rw(b, RAD_OP(b, "mul",
                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", v_dim),
                                    RAD_STR("dtype", g.dtype)),
                         RAD_NOWEIGHTS),
                     {w.value.x, w.gate}, {w.value.x});
    }

    if (g.world > 1)
        op_ar = decl_all_reduce(b, g, w.h.x);
    if (add_out)
        op_add = add_op(b, g.max_tok, g.n_embd, g.dtype, w.x, w.h.x, w.x);

    return op_q_a_norm && op_q_nope && op_q_pe && op_kv_norm && op_store &&
                   (!c.gate || (op_gate && op_sigmoid))
               ? RAD_OK
               : RAD_E_INVAL;
}

inline void RaonMlaBF16::step(RadCtx* ctx, const RadBatch* batch) const {
    const RadKVGroupBatch* kvb = kv_batch(batch, kv);
    const int32_t* slot  = kvb ? kvb->slot_mapping : nullptr;
    const int32_t* table = kvb ? kvb->block_table  : nullptr;
    const int32_t* used  = kvb ? kvb->seqused      : nullptr;
    const int64_t  T     = batch->n_tok;
    const int64_t  cw    = c.cw();

    nq.step(ctx, T);
    lq_q_a.step(ctx, w.h, w.qlat, T);
    RAD_ISSUE(ctx, op_q_a_norm, brows(w.qlat, T), RAD_W(w_q_a_norm), brows(w.qlat, T));
    RAD_ISSUE(ctx, op_q_nope,   brows(w.qlat, T), RAD_W(w_q_nope),   brows(w.qn, T));
    RAD_ISSUE(ctx, op_q_pe,     brows(w.qlat, T), RAD_W(w_q_pe),     brows(w.qpe, T));
    lq_kv_a.step(ctx, w.h, w.kflat, T);
    /* The norm reads and rewrites the leading kv_lora columns of the 576-wide cache row. */
    RAD_ISSUE_N(ctx, op_kv_norm, T,
                bcol(w.kflat, 0, c.kv_lora, T), RAD_W(w_kv_a_norm),
                bcol(w.kflat, 0, c.kv_lora, T));
    RAD_ISSUE_N(ctx, op_store, T,
                bcol(w.kflat, 0, cw / 2, T), bcol(w.kflat, cw / 2, cw / 2, T),
                praw(slot, RAD_I32, T), kv_cache(kv, layer));
    RAD_ISSUE_N(ctx, op_absorb, T, brows(w.qn, T), RAD_W(w_kv_b), brows(w.q_lat, T));
    RAD_ISSUE_N(ctx, op_attn, T,
                brows(w.q_lat, T), brows(w.qpe, T), kv_cache(kv, layer),
                praw2(table, RAD_I32, batch->n_seq, kvb ? kvb->block_table_pitch : 0),
                praw(used, RAD_I32, batch->n_seq),
                praw(batch->cu_seqlens, RAD_I32, batch->n_seq + 1),
                RAD_NONE,
                brows(w.attn, T));
    RAD_ISSUE_N(ctx, op_expand, T, brows(w.attn, T), RAD_W(w_kv_b), brows(w.value.x, T));

    if (c.gate) {
        lq_gate.step(ctx, w.h, w.gate, T);
        RAD_ISSUE(ctx, op_sigmoid, brows(w.gate, T),  brows(w.gate, T));
        RAD_ISSUE(ctx, op_gate,    brows(w.value.x, T), brows(w.gate, T), brows(w.value.x, T));
    }

    lq_out.step(ctx, w.value, w.h.x, T);
    if (op_ar && !(ar_out && ar_wire_is_exact(g, T)))
        RAD_ISSUE_N(ctx, op_ar, T * g.n_embd, brows(w.h.x, T), RAD_NONE);
    if (op_add) RAD_ISSUE(ctx, op_add, brows(w.x, T), brows(w.h.x, T), brows(w.x, T));
}

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_BLOCK_RAON_MLA_H */
