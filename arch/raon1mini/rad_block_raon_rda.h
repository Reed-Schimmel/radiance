/* Raon Delta Attention (RDA) layer: the eight bf16 projections around the
 * recurrent core (RaonRda), and the core itself over already projected inputs (RdaState),
 * where ple_conv supplies exactly causal depthwise convolution + SiLU (fp32 accumulation,
 * one rounding to the activation dtype), and kda_update supplies the bounded-sigmoid decay,
 * the L2-normalised q/k and the V-first delta rule, cold start and accepted-history
 * rollback included. The caller supplies the normalized input and owns the mHC residual
 * connection. Serves single rank; tensor parallelism is an open extension (TODO below).
 *
 * ============================== WHAT DIFFERS FROM KIMI DELTA ATTENTION (KDA) ==============
 *
 * rad_block_glm_kda.h (GLM-5.3) is the shape template. Three differences against the
 * released modeling_raon1_mini.py (Raon1MiniRDA):
 *
 *   Erase/write gate. The template's KDA has a plain beta. RDA's write gate is
 *   sigmoid(beta_raw + rda_delta) and its erase gate sigmoid(beta_raw); the oracle
 *   realises the pair as a fp32 scale of v before the recurrence, with one rounding to
 *   the activation dtype:
 *
 *       v *= exp(logsigmoid(beta_raw + rda_delta) - logsigmoid(beta_raw))
 *
 *   So the core takes one more projection (rda_w_proj) and one more op (rda_v_scale)
 *   than KdaState. The recurrence itself reads the scaled v and the plain sigmoid of
 *   beta_raw, as kda_update's beta operand already does.
 *
 *   Gate branch. gate_lower_bound = -5.0 in the released config, so
 *   log_alpha = -5.0 * sigmoid(exp(A_log) * (decay + dt_bias)) and the recurrence
 *   multiplies the state by exp(log_alpha). kda_update's bounded branch is exactly
 *   this formula; the -softplus branch (gate_lower_bound None in the HF code) is not
 *   implemented anywhere in-tree and must not be added for this model. Where llama.cpp's
 *   build_rda_gate describes -softplus, this block follows the HF oracle instead.
 *
 *   Output gate. KDA's gated RMS norm uses the same op (gdn_gated_rmsnorm) with
 *   act = "sigmoid" instead of "silu", and the oracle's rms_norm_eps (1e-5) instead
 *   of the geometry's eps: out = rmsnorm(out) * gain * sigmoid(gate), fp32, one
 *   rounding, then o_proj.
 *
 * ============================== ROUNDING DEVIATIONS, MEASURED AT PARITY ====================
 *
 * The oracle rounds three intermediates to the activation dtype that kda_update does
 * not; they were measured not to move the served tokens:
 *   - q/k after L2 normalisation (and q's head_dim^-0.5 scale): kda_update normalises
 *     in fp32 from the bf16 operand and never rounds the normalised head;
 *   - beta after sigmoid: the oracle stores bf16(sigmoid(beta_raw)) and the
 *     recurrence reads it back; kda_update applies the sigmoid in fp32 to the bf16
 *     beta_raw.
 * One rounding each, on values already near unit norm or inside [0, 1]; if greedy
 * tokens diverge the fix is a pre-rounding pass, not a re-derivation of the math.
 *
 * ============================== STATE =============================
 *
 * The recurrent state is [H, 128, 128] fp32 per sequence (rows = value dim, columns =
 * key dim), as kda_update's rank-4 cache [slots, H, V, K]; declare the kv group as
 * RAD_KV_LINEAR / RAD_F32 / n_head_kv = H / state_dim = { 128, 128 } (glm5next.cpp's
 * kv_kda does the same for 16 heads). The conv window is RAD_KV_CONV / RAD_BF16 with
 * head_dim = 3 * width, conv_width = 4. The checkpoint ships the conv taps as
 * [width, 1, 4] per q/k/v; the importer squeezes the depthwise extent, so the weight
 * below is [3 * width, 4] (rad_block_gdn_q.h's conv1d note).
 *
 * Layer masks are 1-based in the released config (is_rda_layer: (idx + 1) in
 * rda_layers); the arch plugin asserts max(mla_layers) == num_hidden_layers at load
 * because the off-by-one loads clean and runs silently wrong.
 */
#ifndef RAD_BLOCK_RAON_RDA_H
#define RAD_BLOCK_RAON_RDA_H
#include <arch/rad_linear.h>
#include <cmath>

namespace rad {
namespace arch {
struct RdaState {
    struct Config {
        int64_t heads = 40, dim = 128, width = 4, rank = 128;
        double lower = -5.0;  /* gate_lower_bound; finite and negative selects the bounded branch */
        double norm_eps = 1e-5;  /* config.rms_norm_eps, the output norm's eps */
    };
    struct Src {
        const char *q_conv = nullptr, *k_conv = nullptr, *v_conv = nullptr, *alog = nullptr,
                   *bias = nullptr, *norm = nullptr;
    };
    struct Wire {
        rad_buf qkv = 0, conv = 0, vsc = 0, a = 0, beta = 0, beta_r = 0, delta = 0, gate = 0;
        /* The recurrent output. An ActQ (not a rad_buf) so the layer's o_proj can serve it
         * self-quantising: the core writes the bf16 plane, the int8 o_proj quantises its own
         * input from that plane. In the bf16 recipe the plane only is read, unchanged. */
        ActQ out = {};
    };
    Geom g{};
    Config c{};
    Wire w{};
    int layer = 0;
    rad_kvgroup state = 0, history = 0;
    rad_weight taps = 0, alog = 0, bias = 0, norm = 0;
    rad_op op_conv = 0, op_vscale = 0, op_beta = 0, op_verify = 0, op_prefill = 0, op_norm = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, rad_kvgroup st, rad_kvgroup cv,
                const Config& cfg, const Wire& wire, const Src& src) {
        g = geom;
        c = cfg;
        w = wire;
        layer = l;
        state = st;
        history = cv;
        if (!b || !st || !cv || c.heads < 1 || c.dim != 128 || c.width != 4 || c.rank < 1 ||
            g.max_spec > 31 || !std::isfinite(c.lower) || c.lower >= 0 || !std::isfinite(c.norm_eps) ||
            c.norm_eps <= 0 || !w.qkv || !w.conv || !w.vsc || !w.a || !w.beta || !w.beta_r ||
            !w.delta ||
            !w.gate || !w.out.x || w.qkv == w.conv || w.conv == w.vsc || !src.q_conv || !src.k_conv ||
            !src.v_conv || !src.alog || !src.bias || !src.norm)
            return RAD_E_INVAL;
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, st));
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, cv));
        const int64_t width = c.heads * c.dim;
        const char *tn = nm.f("blk.%d.ssm_conv.weight", l), *an = nm.f("blk.%d.ssm_a", l),
                   *bn = nm.f("blk.%d.ssm_dt_bias", l), *nn = nm.f("blk.%d.ssm_norm.weight", l);
        RAD_ARCH_TRY(map_concat(b, tn, { src.q_conv, src.k_conv, src.v_conv }));
        RAD_ARCH_TRY(map_copy(b, an, src.alog));
        RAD_ARCH_TRY(map_copy(b, bn, src.bias));
        RAD_ARCH_TRY(map_copy(b, nn, src.norm));
        taps = decl_w(b, tn, RAD_BF16, { 3 * width, c.width }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW,
                      grp_layer(l), 0, { width, width, width });
        /* A_log and dt_bias stay f32 (the IQ8_R recipes' keep-list); the norm gain too. */
        alog =
            decl_w(b, an, RAD_F32, { c.heads }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
        bias = decl_w(b, bn, RAD_F32, { width }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, grp_layer(l));
        norm =
            decl_w(b, nn, RAD_F32, { c.dim }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(l));
        if (!taps || !alog || !bias || !norm) return RAD_E_INVAL;
        op_conv = rw(b,
                     RAD_OP(b, "ple_conv",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", 3 * width),
                                       RAD_INT("width", c.width), RAD_INT("dilation", 1),
                                       RAD_STR("dtype", "bf16")),
                            RAD_WEIGHTS(taps)),
                     { w.qkv }, { w.conv });
        /* rda_v_scale (libref/ref_rda.cpp, libavx/avx_rda.cpp): one pass over
         * v [M, heads*head_v] bf16, beta and delta [M, heads]:
         *   out = round_bf16(v * exp(logsigmoid(beta + delta) - logsigmoid(beta))),
         * everything in fp32, the rounding on the store only. No weights. The v operand
         * is the third column slice of conv, passed as bcol at the issue below. */
        op_vscale = rw(b,
                       RAD_OP(b, "rda_v_scale",
                              RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", c.heads),
                                         RAD_INT("head_v", c.dim), RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                       { w.conv, w.beta, w.delta }, { w.vsc });
        /* kda_update reads beta in the model dtype (its sigmoid is fp32 on the bf16 raw, as the
         * oracle rounds it); rda_v_scale above reads the f32 plane, so round a copy. Declared
         * before the kda ops: the arena plans lifetimes in declare order, and a buffer written
         * at a later plan slot than its readers is bytes the packer may hand to someone else. */
        op_beta = cast_op(b, g.max_tok, c.heads, "f32", "bf16", w.beta, w.beta_r);
        for (int verify = 0; verify < 2; ++verify) {
            /* kda_update's beta operand is the bf16 rounding of the b_proj output: it applies
             * the sigmoid itself, so the oracle's beta rounding (see the header) is the one
             * measured deviation. The v operand is the scaled v, not conv's. */
            const rad_op op = rw(
                b,
                RAD_OP(b, "kda_update",
                       RAD_PARAMS(
                           RAD_RANGE("M", 1, g.max_tok), RAD_INT("heads", c.heads),
                           RAD_INT("head_k", c.dim), RAD_INT("head_v", c.dim),
                           RAD_F64("lower_bound", c.lower),
                           RAD_F64("scale", 1.0 / std::sqrt((double)c.dim)),
                           RAD_F64("l2_eps", 1e-6), RAD_STR("mode", verify ? "verify" : "prefill"),
                           RAD_STR("dtype", "bf16"),
                           RAD_STR("state_form", g.max_spec > 0 ? "anchor" : "per_candidate")),
                       RAD_WEIGHTS(alog, bias)),
                { w.conv, w.vsc, w.a, w.beta_r }, { w.out.x });
            if (verify)
                op_verify = op;
            else
                op_prefill = op;
        }
        op_norm = rw(b,
                     RAD_OP(b, "gdn_gated_rmsnorm",
                            RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("channels", c.dim),
                                       RAD_F64("eps", c.norm_eps), RAD_STR("act", "sigmoid")),
                            RAD_WEIGHTS(norm)),
                     { w.out.x, w.gate }, { w.out.x });
        return op_conv && op_vscale && op_beta && op_verify && op_prefill && op_norm
                   ? RAD_OK
                   : RAD_E_INVAL;
    }
    void step(RadCtx* ctx, const RadBatch* batch) const {
        const auto *st = kv_batch(batch, state), *cv = kv_batch(batch, history);
        if (!st || !cv || !st->state_index || !cv->state_index) {
            rad_step_fail(ctx, "RDA requires recurrent and convolution state indices");
            return;
        }
        const int64_t T = batch->n_tok, S = batch->n_seq, width = c.heads * c.dim;
        const int64_t pitch = st->state_index_pitch > 0 ? st->state_index_pitch : 1;
        int64_t D = 0, DT = 0;
        batch_split(batch, &D, &DT);
        for (int verify = 1; verify >= 0; --verify) {
            const int64_t seq0 = verify ? 0 : D, seqs = verify ? D : S - D, rows = verify ? DT : T;
            if (!seqs) continue;
            const RadOperand cu = praw(batch->cu_seqlens + seq0, RAD_I32, seqs + 1);
            const RadOperand init = praw(batch->ctx_lens + seq0, RAD_I32, seqs);
            const RadOperand accepted =
                verify ? praw(batch->num_accepted, RAD_I32, seqs) : RAD_NONE;
            RAD_ISSUE_N(ctx, op_conv, rows, brows(w.qkv, rows), RAD_W(taps),
                        kv_cache(history, layer), cu, RAD_NONE,
                        praw(cv->state_index + seq0, RAD_I32, seqs), init, accepted,
                        brows(w.conv, rows));
            /* The v slice of conv; beta and delta need no convolution. */
            RAD_ISSUE_N(ctx, op_vscale, rows, bcol(w.conv, 2 * width, width, rows),
                        brows(w.beta, rows), brows(w.delta, rows), brows(w.vsc, rows));
            RAD_ISSUE_N(ctx, op_beta, rows, brows(w.beta, rows), brows(w.beta_r, rows));
            RAD_ISSUE_N(ctx, verify ? op_verify : op_prefill, rows, bcol(w.conv, 0, width, rows),
                        bcol(w.conv, width, width, rows), brows(w.vsc, rows),
                        brows(w.a, rows), brows(w.beta_r, rows), RAD_W(alog), RAD_W(bias),
                        kv_cache(state, layer),
                        praw2(st->state_index + seq0 * pitch, RAD_I32, seqs, pitch), cu, accepted,
                        init, brows(w.out.x, rows));
        }
        RAD_ISSUE_N(ctx, op_norm, T, brows(w.out.x, T), brows(w.gate, T), RAD_W(norm),
                    brows(w.out.x, T));
    }
};

struct RaonRda {
    struct Wire {
        /* The normalised input the eight projections read. An ActQ so the int8 ones (q/k/v,
         * forget-up, gate, output) either read the norm's fed codes or quantise the plane
         * themselves; in the bf16 recipe it is a plain bf16 plane, as before. */
        ActQ input = {};
        rad_buf decay_low = 0, out = 0;
        RdaState::Wire core{};
    };
    Geom g{};
    struct F32Proj {
        rad_weight w = 0;
        rad_op     op = 0, op_cast = 0;
        rad_buf    tmp = 0;
        LinearQ    lin{};
        int declare(RadBuilder* b, Names& nm, const Geom& g, const char* base, int64_t n_out,
                    int64_t n_in, RadWeightGroup group, const char* src, const ActQ& in, rad_buf y) {
            const char* wn = nm.f("%s.weight", base);
            RAD_ARCH_TRY(map_copy(b, wn, src));
            RadEncoding enc{};
            const bool have = rad_weight_encoding(b, wn, &enc, nullptr, nullptr) == RAD_OK;
            const bool plain_w = !have || (rad_enc_is(&enc, "plain") && enc.n_planes == 1 &&
                                           (enc.plane[0].dtype == RAD_BF16 ||
                                            enc.plane[0].dtype == RAD_F32));
            if (plain_w) {
                const uint32_t wdt = (have && enc.plane[0].dtype == RAD_F32) ? RAD_F32 : RAD_BF16;
                w = decl_w(b, wn, wdt, { n_out, n_in }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_ROW, group);
                if (!w) return RAD_E_INVAL;
                op = rw(b,
                        RAD_OP(b, "gemm_nt_f32",
                               RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("N", n_out),
                                          RAD_INT("K", n_in), RAD_STR("dtype", g.dtype),
                                          RAD_STR("w_dtype", wdt == RAD_F32 ? "f32" : "bf16")),
                               RAD_WEIGHTS(w)),
                        { in.x }, { y });
                return op ? RAD_OK : RAD_E_INVAL;
            }
            tmp = decl_b(b, nm.f("%s.bf16", base), RAD_BF16, { g.max_tok, n_out });
            if (!tmp) return RAD_E_INVAL;
            /* wn was already registered via map_copy above; skip LinearQ's duplicate map_linear. */
            lin.mapped = true;
            RAD_ARCH_TRY(
                lin.declare(b, nm, g, base, n_out, n_in, RAD_SHARD_ROW, group, { src }, in, tmp));
            op_cast = cast_op(b, g.max_tok, n_out, "bf16", "f32", tmp, y);
            return op_cast ? RAD_OK : RAD_E_INVAL;
        }
        void step(RadCtx* c, const ActQ& in, rad_buf y, int64_t T) const {
            if (op) {
                RAD_ISSUE_N(c, op, T, brows(in.x, T), RAD_W(w), brows(y, T));
                return;
            }
            lin.step(c, in, tmp, T);
            RAD_ISSUE_N(c, op_cast, T, brows(tmp, T), brows(y, T));
        }
    };
    Wire w{};
    RdaState core{};
    LinearQ qkv{}, gate{}, decay_a{}, decay_b{}, output{};
    F32Proj beta{}, delta{};
    /* TODO: tensor parallelism, as GlmTp::heads splits KdaState's. The head run, the
     * q/k/v rows, the conv taps, the state and o_proj's columns would all split; A_log,
     * dt_bias and the two rank projections replicate; the output all-reduce comes with it.
     * The block serves single rank. */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int layer, const Wire& wire,
                const char* prefix, const RdaState::Config& cfg, const RdaState::Src& src,
                rad_kvgroup state, rad_kvgroup history) {
        g = geom;
        w = wire;
        /* The eight projections are encoding-driven (LinearQ): the released checkpoint ships
         * them bf16, so the bf16 recipe serves them unchanged, but a rotated-int8 (IQ8_R)
         * recipe quantises the q/k/v, forget-up, gate and output projections. The keep-list --
         * A_log, dt_bias, the norm, the conv taps and the beta/rda_delta rank projections, plus
         * the forget-down (K = 128, not a 256 block) -- stays bf16. The input is the normed
         * ActQ; the core output is an ActQ the o_proj self-quantises from. */
        if (!b || !prefix || g.n_embd <= 0 || g.world > 1 || !w.input.x || !w.decay_low ||
            !w.out || w.input.x == w.out)
            return RAD_E_INVAL;
        const int64_t width = cfg.heads * cfg.dim, heads = cfg.heads, hidden = g.n_embd;
        const auto group = grp_layer(layer);
        auto act = [](rad_buf x) {
            ActQ a{};
            a.x = x;
            return a;
        };
        RAD_ARCH_TRY(qkv.declare(
            b, nm, g, nm.f("blk.%d.attn_qkv", layer), 3 * width, hidden, RAD_SHARD_ROW, group,
            { nm.ckpt("%s.q_proj.weight", prefix), nm.ckpt("%s.k_proj.weight", prefix),
              nm.ckpt("%s.v_proj.weight", prefix) },
            w.input, w.core.qkv, 0, { width, width, width }));
        RAD_ARCH_TRY(beta.declare(b, nm, g, nm.f("blk.%d.attn_beta", layer), heads, hidden, group,
                                  nm.ckpt("%s.b_proj.weight", prefix), w.input, w.core.beta));
        RAD_ARCH_TRY(delta.declare(b, nm, g, nm.f("blk.%d.attn_rda_delta", layer), heads, hidden,
                                   group, nm.ckpt("%s.rda_w_proj.weight", prefix), w.input,
                                   w.core.delta));
        /* Both low-rank down-projections before the up-projection, in step() as here: the
         * five reads of the input share one ordered point of a recorded pass. */
        RAD_ARCH_TRY(decay_a.declare(b, nm, g, nm.f("blk.%d.attn_forget_a", layer), cfg.rank,
                                     hidden, RAD_SHARD_NONE, group,
                                     { nm.ckpt("%s.f_a_proj.weight", prefix) }, w.input,
                                     w.decay_low));
        RAD_ARCH_TRY(gate.declare(b, nm, g, nm.f("blk.%d.attn_gate", layer), width, hidden,
                                  RAD_SHARD_ROW, group, { nm.ckpt("%s.g_proj.weight", prefix) },
                                  w.input, w.core.gate));
        RAD_ARCH_TRY(decay_b.declare(b, nm, g, nm.f("blk.%d.attn_forget_b", layer), width,
                                     cfg.rank, RAD_SHARD_ROW, group,
                                     { nm.ckpt("%s.f_b_proj.weight", prefix) },
                                     act(w.decay_low), w.core.a));
        RAD_ARCH_TRY(core.declare(b, nm, g, layer, state, history, cfg, w.core, src));
        RAD_ARCH_TRY(output.declare(b, nm, g, nm.f("blk.%d.attn_output", layer), hidden, width,
                                    RAD_SHARD_COL, group, { nm.ckpt("%s.o_proj.weight", prefix) },
                                    w.core.out, w.out));
        return RAD_OK;
    }
    void step(RadCtx* ctx, const RadBatch* batch) const {
        const int64_t T = batch->n_tok;
        auto act = [](rad_buf x) {
            ActQ a{};
            a.x = x;
            return a;
        };
        qkv.step(ctx, w.input, w.core.qkv, T);
        beta.step(ctx, w.input, w.core.beta, T);
        delta.step(ctx, w.input, w.core.delta, T);
        decay_a.step(ctx, w.input, w.decay_low, T);
        gate.step(ctx, w.input, w.core.gate, T);
        decay_b.step(ctx, act(w.decay_low), w.core.a, T);
        core.step(ctx, batch);
        output.step(ctx, w.core.out, w.out, T);
    }
};
}
} // namespace rad::arch
#endif
