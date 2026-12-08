/* realplksr -- RealPLKSR (neosr's partial large-kernel super-resolution network: 4xNomosWebPhoto_
 * RealPLKSR, 4x-UltraSharpV2_Lite, ...): a picture to the same picture `scale` times its size a
 * side. An image filter (abi/rad_builder.h, rad_declare_image_filter): the core cuts the picture
 * into overlapping tiles and runs one pass a tile.
 *
 * ============================== THE MODEL ==============================
 *
 * As rad-convert's importer names it (core/format/checkpoint.cpp, open_realplksr), under plk.:
 *
 *   feats.0      3x3, 3 -> dim
 *   feats.1..B   PLK blocks, each, from its input x:
 *                  channel_mixer  3x3 dim -> mlp, Mish, 3x3 mlp -> dim
 *                  lk             a k x k convolution (k 17) over the first pdim channels, the
 *                                 rest passed through
 *                  attn           element attention: x * sigmoid(3x3 dim -> dim of x)
 *                  refine         1x1 dim -> dim
 *                  norm           GroupNorm(4) (`norm`)
 *                and adds x back. The LayerNorm releases (`layer_norm`, traiNNer-redux's
 *                variant: 4x-UltraSharpV2_Lite) normalise the block's input over its channels
 *                first instead (eps 1e-6), and add refine's output back with no norm after it.
 *   feats.B+2    3x3, dim -> 3 s^2, plus the picture repeated s^2 times a channel, then a pixel
 *                shuffle by s: the network learns the difference from a nearest upsample
 *
 * Every convolution is im2col_nhwc then gemm_nt_bias, the activation in the GEMM's epilogue. The
 * large kernel reads a copy of its pdim channels and writes its result over them in place (the
 * GEMM's output a column slice). The last convolution's output and the residual go through
 * pixel_shuffle straight into the f32 result.
 *
 * ============================== THE TILE ==============================
 *
 * 256 input pixels a side (the large kernel's column buffer, 256^2 x pdim k^2, is 0.6 GB at pdim
 * 16 and k 17), 24 of them halo: the large kernels see far, and a GroupNorm's statistics are a
 * tile's.
 */
#include <arch/rad_arch.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace realplksr {

using namespace rad::arch;

enum { kTile = 256, kHalo = 24, kGroups = 4 };
enum { kGnStats = kGroups * (2 + 3 * 1024) };

struct Conv {
    rad_weight w = 0, b = 0;
    rad_op     col = 0, gemm = 0;
    int64_t    cin = 0, cout = 0, k = 3;
};

struct Block {
    Conv   mix0, mix2, lk, attn, refine;
    rad_op op_lkin = 0, op_gate = 0, op_norm = 0, op_add = 0;
    rad_weight nw = 0, nb = 0;
};

struct Model {
    Names   nm{""};
    int64_t scale = 4, blocks = 28, dim = 64, mlp = 128, pdim = 16, kern = 17, last = 30;
    bool    layer = false;
    int64_t P = kTile * kTile;
    Conv    first, out;
    std::vector<Block> blk;
    rad_op  op_shuffle = 0;
    rad_buf b_n = 0;                 /* the LayerNorm releases' normalised input */
    rad_buf b_x = 0, b_h = 0, b_a = 0, b_g = 0, b_lk = 0, b_col = 0, b_colk = 0, b_o = 0,
            b_stats = 0, b_out = 0;
};

static Model g_model[RAD_MAX_SLOTS];

/* ================================================================== declare */
/* A k x k convolution, `cin` -> `cout`, at the tile's pixels: its im2col into `col` and a GEMM
 * over its cin k^2 columns, `act` in the epilogue. */
static int conv(RadBuilder* b, Model& m, Conv& c, const char* src, int64_t cin, int64_t cout,
                int64_t k, rad_buf x, rad_buf col, const char* act, rad_buf y) {
    Names& nm = m.nm;
    const char* wn = nm.f("%s.weight", src);
    const char* bn = nm.f("%s.bias", src);
    if (map_copy(b, wn, nm.ckpt("%s.weight", src)) < 0) return RAD_E_INVAL;
    if (map_copy(b, bn, nm.ckpt("%s.bias", src)) < 0) return RAD_E_INVAL;
    c.cin = cin;
    c.cout = cout;
    c.k = k;
    c.w = decl_w(b, wn, RAD_BF16, { cout, cin * k * k }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                 grp_layer(0));
    c.b = decl_w(b, bn, RAD_BF16, { cout }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
    if (!c.w || !c.b) return RAD_E_INVAL;
    if (k > 1) {
        c.col = RAD_OP(b, "im2col_nhwc",
                       RAD_PARAMS(RAD_RANGE("M", 1, m.P), RAD_INT("cin", cin), RAD_INT("k", k),
                                  RAD_INT("stride", 1), RAD_STR("pad", "same"), RAD_INT("up", 1),
                                  RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS);
        if (!c.col) return RAD_E_INVAL;
        if (x) rw(b, c.col, { x }, { col });
        else   rw(b, c.col, {}, { col });
    }
    c.gemm = RAD_OP(b, "gemm_nt_bias",
                    RAD_PARAMS(RAD_RANGE("M", 1, m.P), RAD_INT("N", cout),
                               RAD_INT("K", cin * k * k), RAD_STR("dtype", "bf16"),
                               RAD_STR("act", act)),
                    RAD_WEIGHTS(c.w, c.b));
    if (!c.gemm) return RAD_E_INVAL;
    rw(b, c.gemm, { k > 1 ? col : x }, { y });
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || rad_build_slot(ctx) >= RAD_MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    if (ctx->world_size > 1) {
        fprintf(stderr, "radiance: realplksr runs on one card (--tp 1)\n");
        return RAD_E_UNSUPPORTED;
    }
    m.scale = rad_meta_geti(meta, "plk.scale", 4);
    m.blocks = rad_meta_geti(meta, "plk.blocks", 28);
    m.dim = rad_meta_geti(meta, "plk.dim", 64);
    m.mlp = rad_meta_geti(meta, "plk.mlp", 128);
    m.pdim = rad_meta_geti(meta, "plk.pdim", 16);
    m.kern = rad_meta_geti(meta, "plk.kernel", 17);
    m.last = rad_meta_geti(meta, "plk.last", m.blocks + 2);
    m.layer = std::strcmp(rad_meta_gets(meta, "plk.norm", "group"), "layer") == 0;
    if (m.scale < 1 || m.scale > 8 || m.blocks < 1 || m.dim < 8 || m.dim % kGroups || m.pdim < 1 ||
        m.pdim > m.dim || m.kern < 1 || m.kern % 2 == 0 || m.last != m.blocks + 2) {
        fprintf(stderr, "radiance: realplksr: the container's geometry is not a RealPLKSR this "
                        "plugin serves; convert the checkpoint with rad-convert\n");
        return RAD_E_UNSUPPORTED;
    }
    Names& nm = m.nm;
    const int64_t P = m.P, dim = m.dim, s = m.scale;
    m.b_x = decl_b(b, nm.f("x"), RAD_BF16, { P, dim });
    m.b_h = decl_b(b, nm.f("h"), RAD_BF16, { P, m.mlp });
    m.b_a = decl_b(b, nm.f("a"), RAD_BF16, { P, dim });
    m.b_g = decl_b(b, nm.f("g"), RAD_BF16, { P, dim });
    m.b_lk = decl_b(b, nm.f("lk_in"), RAD_BF16, { P, m.pdim });
    m.b_col = decl_b(b, nm.f("col"), RAD_BF16, { P, std::max(dim, m.mlp) * 9 });
    m.b_colk = decl_b(b, nm.f("col_lk"), RAD_BF16, { P, m.pdim * m.kern * m.kern });
    m.b_o = decl_b(b, nm.f("o"), RAD_BF16, { P, 3 * s * s });
    if (!m.layer) m.b_stats = decl_b(b, nm.f("gn_stats"), RAD_F32, { 1, kGnStats });
    else          m.b_n = decl_b(b, nm.f("ln"), RAD_BF16, { P, dim });
    m.b_out = decl_b(b, nm.f("image_out"), RAD_F32, { P * s * s, 3 }, RAD_BUF_PERSIST);

    RAD_ARCH_TRY(conv(b, m, m.first, "plk.feats.0", 3, dim, 3, 0, m.b_col, "none", m.b_x));
    m.blk.resize((size_t)m.blocks);
    for (int64_t i = 0; i < m.blocks; ++i) {
        Block& B = m.blk[(size_t)i];
        const long long l = (long long)(i + 1);
        const char* nn = m.layer ? nm.ckpt("plk.feats.%lld.layer_norm", l)
                                 : nm.ckpt("plk.feats.%lld.norm", l);
        const char* nwn = nm.f("%s.weight", nn);
        const char* nbn = nm.f("%s.bias", nn);
        if (map_copy(b, nwn, nm.ckpt("%s.weight", nn)) < 0) return RAD_E_INVAL;
        if (map_copy(b, nbn, nm.ckpt("%s.bias", nn)) < 0) return RAD_E_INVAL;
        B.nw = decl_w(b, nwn, RAD_BF16, { dim }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        B.nb = decl_w(b, nbn, RAD_BF16, { dim }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
        if (!B.nw || !B.nb) return RAD_E_INVAL;
        if (m.layer) {
            B.op_norm = RAD_OP(b, "layernorm",
                               RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", dim),
                                          RAD_F64("eps", 1e-6), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(B.nw, B.nb));
            if (!B.op_norm) return RAD_E_INVAL;
            rw(b, B.op_norm, { m.b_x }, { m.b_n });
        } else {
            B.op_norm = RAD_OP(b, "group_norm",
                               RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", dim),
                                          RAD_INT("groups", kGroups), RAD_F64("eps", 1e-5),
                                          RAD_STR("act", "none"), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(B.nw, B.nb));
            if (!B.op_norm) return RAD_E_INVAL;
            rw(b, B.op_norm, { m.b_g, m.b_stats }, { m.b_a, m.b_stats });
        }
        RAD_ARCH_TRY(conv(b, m, B.mix0, nm.ckpt("plk.feats.%lld.channel_mixer.0", l), dim, m.mlp, 3,
                          m.layer ? m.b_n : m.b_x, m.b_col, "mish", m.b_h));
        RAD_ARCH_TRY(conv(b, m, B.mix2, nm.ckpt("plk.feats.%lld.channel_mixer.2", l), m.mlp, dim, 3,
                          m.b_h, m.b_col, "none", m.b_a));
        /* The large kernel's channels, copied out, then its result written over them. */
        B.op_lkin = RAD_OP(b, "cast",
                           RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", m.pdim),
                                      RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                           RAD_NOWEIGHTS);
        if (!B.op_lkin) return RAD_E_INVAL;
        rw(b, B.op_lkin, { m.b_a }, { m.b_lk });
        RAD_ARCH_TRY(conv(b, m, B.lk, nm.ckpt("plk.feats.%lld.lk.conv", l), m.pdim, m.pdim, m.kern,
                          m.b_lk, m.b_colk, "none", m.b_a));
        RAD_ARCH_TRY(conv(b, m, B.attn, nm.ckpt("plk.feats.%lld.attn.f.0", l), dim, dim, 3, m.b_a,
                          m.b_col, "sigmoid", m.b_g));
        B.op_gate = RAD_OP(b, "mul",
                           RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", dim),
                                      RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS);
        if (!B.op_gate) return RAD_E_INVAL;
        rw(b, B.op_gate, { m.b_a, m.b_g }, { m.b_a });
        RAD_ARCH_TRY(conv(b, m, B.refine, nm.ckpt("plk.feats.%lld.refine", l), dim, dim, 1, m.b_a,
                          0, "none", m.b_g));
        B.op_add = RAD_OP(b, "add",
                          RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", dim),
                                     RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS);
        if (!B.op_add) return RAD_E_INVAL;
        rw(b, B.op_add, { m.layer ? m.b_g : m.b_a, m.b_x }, { m.b_x });
    }
    RAD_ARCH_TRY(conv(b, m, m.out, nm.ckpt("plk.feats.%lld", (long long)m.last), dim, 3 * s * s, 3,
                      m.b_x, m.b_col, "none", m.b_o));
    m.op_shuffle = RAD_OP(b, "pixel_shuffle",
                          RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("C", 3), RAD_INT("r", s),
                                     RAD_STR("dtype", "bf16")),
                          RAD_NOWEIGHTS);
    if (!m.op_shuffle) return RAD_E_INVAL;
    rw(b, m.op_shuffle, { m.b_o }, { m.b_out });

    RadImageFilterDecl d{};
    const char* nmeta = rad_meta_gets(meta, "general.name", "");
    d.name = *nmeta ? nmeta : "realplksr";
    d.scale = (int32_t)s;
    d.tile = kTile;
    d.halo = kHalo;
    d.max_pixels = 0;
    d.image_out = m.b_out;
    RAD_ARCH_TRY(rad_declare_image_filter(b, &d));
    rad_note(b, "RealPLKSR x%lld: %lld blocks of %lld features, a %lldx%lld kernel over %lld, %s; "
                "tiles of %d pixels (halo %d)", (long long)s, (long long)m.blocks, (long long)dim,
             (long long)m.kern, (long long)m.kern, (long long)m.pdim,
             m.layer ? "LayerNorm" : "GroupNorm", (int)kTile, (int)kHalo);
    return RAD_OK;
}

/* ================================================================== the pass */
static RadOperand img(RadCtx* c, rad_buf h, int64_t ch) {
    return RAD_P_T2(rad_buf_ptr(c, h), RAD_BF16, kTile, kTile * ch);
}

/* A convolution from image `x` (`cin` channels; a plain [P, cin] for 1x1) into rows `y`. */
static void conv_issue(RadCtx* c, const Model& m, const Conv& v, RadOperand x, rad_buf col,
                       RadOperand y) {
    const int64_t P = m.P, K = v.cin * v.k * v.k;
    if (v.k > 1) {
        /* The first K columns of `col`, at its declared pitch. */
        RAD_ISSUE_N(c, v.col, P, x, bcol(col, 0, K, P));
        RAD_ISSUE_N(c, v.gemm, P, bcol(col, 0, K, P), RAD_W(v.w), RAD_W(v.b), RAD_NONE, y);
    } else {
        RAD_ISSUE_N(c, v.gemm, P, x, RAD_W(v.w), RAD_W(v.b), RAD_NONE, y);
    }
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    const RadFilterBatch* F = batch->filt_b;
    if (batch->gen != RAD_GEN_PASS_FILTER || !F) {
        rad_step_fail(c, "realplksr is an image filter and runs filter passes only");
        return;
    }
    if (F->tile != kTile || F->scale != m.scale) {
        rad_step_fail(c, "realplksr: a filter pass of another tile or scale than declared");
        return;
    }
    const int64_t P = m.P, dim = m.dim;
    const RadOperand pix = RAD_P_T2(F->pixels, RAD_F32, kTile, kTile * 3);
    conv_issue(c, m, m.first, pix, m.b_col, brows(m.b_x, P));
    for (const Block& B : m.blk) {
        if (m.layer)
            RAD_ISSUE_N(c, B.op_norm, P, brows(m.b_x, P), RAD_W(B.nw), RAD_W(B.nb), brows(m.b_n, P));
        conv_issue(c, m, B.mix0, img(c, m.layer ? m.b_n : m.b_x, dim), m.b_col, brows(m.b_h, P));
        conv_issue(c, m, B.mix2, img(c, m.b_h, m.mlp), m.b_col, brows(m.b_a, P));
        RAD_ISSUE_N(c, B.op_lkin, P, bcol(m.b_a, 0, m.pdim, P), brows(m.b_lk, P));
        conv_issue(c, m, B.lk, img(c, m.b_lk, m.pdim), m.b_colk, bcol(m.b_a, 0, m.pdim, P));
        conv_issue(c, m, B.attn, img(c, m.b_a, dim), m.b_col, brows(m.b_g, P));
        RAD_ISSUE_N(c, B.op_gate, P, brows(m.b_a, P), brows(m.b_g, P), brows(m.b_a, P));
        conv_issue(c, m, B.refine, brows(m.b_a, P), 0, brows(m.b_g, P));
        if (!m.layer)
            RAD_ISSUE_N(c, B.op_norm, P, brows(m.b_g, P), RAD_W(B.nw), RAD_W(B.nb), RAD_NONE,
                        RAD_P_T2(rad_buf_ptr(c, m.b_stats), RAD_F32, 1, kGnStats),
                        brows(m.b_a, P));
        RAD_ISSUE_N(c, B.op_add, P, brows(m.layer ? m.b_g : m.b_a, P), brows(m.b_x, P),
                    brows(m.b_x, P));
    }
    conv_issue(c, m, m.out, img(c, m.b_x, dim), m.b_col, brows(m.b_o, P));
    const int64_t s = m.scale;
    RAD_ISSUE_N(c, m.op_shuffle, P, RAD_P_T2(rad_buf_ptr(c, m.b_o), RAD_BF16, kTile, kTile * 3 * s * s),
                pix, RAD_P_T2(rad_buf_ptr(c, m.b_out), RAD_F32, kTile * s, kTile * s * 3));
}

/* ================================================================== the probe */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->gen_rows = (int64_t)kTile * kTile;
    out->gen_filter = 1;
    return RAD_OK;
}

}  /* namespace realplksr */

RAD_ARCH_PROBE(realplksr)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(realplksr, "realplksr", "", "0.1.0",
                "RealPLKSR (4xNomosWebPhoto_RealPLKSR, 4x-UltraSharpV2_Lite, ...): a picture "
                "upscaled in overlapping tiles by a partial large-kernel network; bf16")
