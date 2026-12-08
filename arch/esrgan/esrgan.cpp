/* esrgan -- ESRGAN's RRDBNet (Real-ESRGAN, 4x-UltraSharp, NMKD and the other community
 * upscalers): a picture to the same picture 1, 2, 4 or 8 times its size a side. An image filter
 * (abi/rad_builder.h, rad_declare_image_filter): the core cuts the picture into overlapping
 * tiles and runs one pass a tile.
 *
 * ============================== THE MODEL ==============================
 *
 * BasicSR's RRDBNet, as rad-convert's ESRGAN importer names it (core/format/checkpoint.cpp,
 * open_esrgan), its geometry in the esrgan.* keys:
 *
 *   (x2 and x1 models) pixel_unshuffle by 2 or 4, so the trunk runs at half or a quarter of the
 *   picture's side with 12 or 48 channels in;
 *   conv_first   3x3, in -> nf
 *   body         `blocks` RRDBs, each three residual dense blocks; a dense block is five 3x3
 *                convolutions, the k-th reading the block's input and the k-1 outputs before it
 *                side by side (nf + (k-1) gc channels), the first four gc wide under a leaky
 *                ReLU at 0.2, the fifth nf wide; its output x + 0.2 conv5. An RRDB adds its three
 *                blocks' result to its input at 0.2 again.
 *   conv_body    3x3, nf -> nf, added to conv_first's output
 *   conv_up{k}   for each upsampling step: nearest 2x, 3x3, leaky ReLU
 *   conv_hr      3x3, leaky ReLU; conv_last 3x3 nf -> 3
 *
 * Every 3x3 convolution is im2col_nhwc then gemm_nt_bias over the weight read as [cout, cin 9].
 * The channel order of im2col's columns is (ci k + i) k + j, channel-major, so a convolution over
 * channels laid side by side is one GEMM over their columns side by side: a dense block keeps one
 * column buffer, each output's columns written once into the next slice, and conv k reads the
 * first (nf + (k-1) gc) 9 columns. No channel is ever copied to concatenate.
 *
 * The values: the picture as 0..1 floats, bf16 through the network (the release is f32; the
 * recipe casts it), the result cast to f32 for the core, which clamps and rounds it to bytes as
 * Real-ESRGAN does.
 *
 * ============================== THE TILE ==============================
 *
 * A tile's result is at most 1024 pixels a side: 512 input pixels for x1 and x2, 256 for x4, 128
 * for x8, 16 of them halo on every side. The largest buffer is the column buffer of the
 * full-resolution convolutions, (1024^2) x nf 9 bf16 (1.2 GB at nf 64).
 */
#include <arch/rad_arch.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace esrgan {

using namespace rad::arch;

enum { kHalo = 16, kOutSide = 1024 };

struct Conv {
    rad_weight w = 0, b = 0;
    rad_op     col = 0, gemm = 0;
    int64_t    cin = 0, cout = 0;
};

struct Dense {
    Conv   c[5];
    rad_op add = 0;
};

struct Model {
    Names   nm{""};
    int64_t nf = 64, gc = 32, blocks = 23, ups = 2, unshuffle = 1, in_ch = 3, scale = 4;
    int64_t T = 256, Tt = 256, Pt = 0, Pout = 0;   /* tile, trunk side, trunk and output pixels */
    rad_op  op_unshuffle = 0;
    Conv    first, body, hr, last;
    std::vector<Conv>  up;
    std::vector<Dense> dense;                     /* blocks * 3 */
    std::vector<rad_op> rrdb_add;                 /* blocks */
    rad_op  op_cast = 0;
    /* trunk */
    rad_buf b_in = 0, b_feat = 0, b_x = 0, b_r[2] = {}, b_ck = 0, b_c5 = 0, b_f2 = 0, b_colt = 0;
    /* full resolution */
    std::vector<rad_buf> b_up;
    rad_buf b_hr = 0, b_rgb = 0, b_colh = 0, b_out = 0;
};

static Model g_model[RAD_MAX_SLOTS];

/* ================================================================== declare */
/* A 3x3 convolution at `side` x `side` output pixels from `in_side` input pixels (in_side * 2 with
 * `up`): its im2col into `col` at column `col0` (pitch `col_w`), and a GEMM over the first
 * `k_cols` columns of that buffer. */
static int conv(RadBuilder* b, Model& m, Conv& c, const char* src, int64_t cin, int64_t cout,
                int64_t side, bool up, rad_buf x, rad_buf col, int64_t col_w, const char* act,
                rad_buf y, rad_buf res = 0, bool im2col = true) {
    Names& nm = m.nm;
    const char* wn = nm.f("%s.weight", src);
    const char* bn = nm.f("%s.bias", src);
    if (map_copy(b, wn, nm.ckpt("%s.weight", src)) < 0) return RAD_E_INVAL;
    if (map_copy(b, bn, nm.ckpt("%s.bias", src)) < 0) return RAD_E_INVAL;
    c.cin = cin;
    c.cout = cout;
    c.w = decl_w(b, wn, RAD_BF16, { cout, cin * 9 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                 grp_layer(0));
    c.b = decl_w(b, bn, RAD_BF16, { cout }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
    if (!c.w || !c.b) return RAD_E_INVAL;
    const int64_t P = side * side;
    if (im2col) {
        c.col = RAD_OP(b, "im2col_nhwc",
                       RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("cin", cin), RAD_INT("k", 3),
                                  RAD_INT("stride", 1), RAD_STR("pad", "same"),
                                  RAD_INT("up", up ? 2 : 1), RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS);
        if (!c.col) return RAD_E_INVAL;
        if (x) rw(b, c.col, { x }, { col });
        else   rw(b, c.col, {}, { col });
    }
    (void)col_w;
    c.gemm = RAD_OP(b, "gemm_nt_bias",
                    RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("N", cout), RAD_INT("K", cin * 9),
                               RAD_STR("dtype", "bf16"), RAD_STR("act", act)),
                    RAD_WEIGHTS(c.w, c.b));
    if (!c.gemm) return RAD_E_INVAL;
    if (res) rw(b, c.gemm, { col, res }, { y });
    else     rw(b, c.gemm, { col }, { y });
    return RAD_OK;
}

static rad_op add_scaled(RadBuilder* b, int64_t rows, int64_t n, double alpha, rad_buf a,
                         rad_buf x, rad_buf y) {
    rad_op op = RAD_OP(b, "add_scaled",
                       RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_F64("alpha", alpha),
                                  RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS);
    if (op) rw(b, op, { a, x }, { y });
    return op;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || rad_build_slot(ctx) >= RAD_MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    if (ctx->world_size > 1) {
        fprintf(stderr, "radiance: esrgan runs on one card (--tp 1)\n");
        return RAD_E_UNSUPPORTED;
    }
    m.nf = rad_meta_geti(meta, "esrgan.feat", 64);
    m.gc = rad_meta_geti(meta, "esrgan.grow", 32);
    m.blocks = rad_meta_geti(meta, "esrgan.blocks", 23);
    m.ups = rad_meta_geti(meta, "esrgan.ups", 2);
    m.unshuffle = rad_meta_geti(meta, "esrgan.unshuffle", 1);
    m.in_ch = rad_meta_geti(meta, "esrgan.in_ch", 3);
    m.scale = rad_meta_geti(meta, "esrgan.scale", 4);
    if (m.nf < 8 || m.gc < 8 || m.nf % 8 || m.gc % 8 || m.blocks < 1 || m.ups < 0 || m.ups > 3 ||
        (m.unshuffle != 1 && m.unshuffle != 2 && m.unshuffle != 4) ||
        m.in_ch != 3 * m.unshuffle * m.unshuffle || m.scale * m.unshuffle != (1 << m.ups)) {
        fprintf(stderr, "radiance: esrgan: the container's geometry is not an RRDBNet this plugin "
                        "serves (features %lld, growth %lld, %lld blocks, %lld upsampling steps, "
                        "unshuffle %lld): convert the checkpoint with rad-convert --arch esrgan\n",
                (long long)m.nf, (long long)m.gc, (long long)m.blocks, (long long)m.ups,
                (long long)m.unshuffle);
        return RAD_E_UNSUPPORTED;
    }
    m.T = std::clamp<int64_t>(kOutSide / m.scale, 128, 512);
    m.Tt = m.T / m.unshuffle;
    m.Pt = m.Tt * m.Tt;
    const int64_t So = m.T * m.scale;
    m.Pout = So * So;
    Names& nm = m.nm;
    const int64_t nf = m.nf, gc = m.gc, wide = (nf + 4 * gc) * 9;

    /* ---- buffers */
    if (m.unshuffle > 1)
        m.b_in = decl_b(b, nm.f("in"), RAD_BF16, { m.Pt, m.in_ch });
    m.b_feat = decl_b(b, nm.f("feat"), RAD_BF16, { m.Pt, nf });
    m.b_x = decl_b(b, nm.f("x"), RAD_BF16, { m.Pt, nf });
    m.b_r[0] = decl_b(b, nm.f("r0"), RAD_BF16, { m.Pt, nf });
    m.b_r[1] = decl_b(b, nm.f("r1"), RAD_BF16, { m.Pt, nf });
    m.b_ck = decl_b(b, nm.f("ck"), RAD_BF16, { m.Pt, gc });
    m.b_c5 = decl_b(b, nm.f("c5"), RAD_BF16, { m.Pt, nf });
    m.b_f2 = decl_b(b, nm.f("f2"), RAD_BF16, { m.Pt, nf });
    m.b_colt = decl_b(b, nm.f("col_trunk"), RAD_BF16, { m.Pt, wide });
    m.b_colh = decl_b(b, nm.f("col_hr"), RAD_BF16, { m.Pout, nf * 9 });
    for (int64_t k = 0; k < m.ups; ++k)
        m.b_up.push_back(decl_b(b, nm.f("up%lld", (long long)k), RAD_BF16,
                                { m.Pt << (2 * (k + 1)), nf }));
    m.b_hr = decl_b(b, nm.f("hr"), RAD_BF16, { m.Pout, nf });
    m.b_rgb = decl_b(b, nm.f("rgb"), RAD_BF16, { m.Pout, 3 });
    m.b_out = decl_b(b, nm.f("image_out"), RAD_F32, { m.Pout, 3 }, RAD_BUF_PERSIST);

    /* ---- the input: the picture, or its unshuffle */
    if (m.unshuffle > 1) {
        m.op_unshuffle = RAD_OP(b, "pixel_unshuffle",
                                RAD_PARAMS(RAD_RANGE("M", 1, m.Pt), RAD_INT("C", 3),
                                           RAD_INT("r", m.unshuffle), RAD_STR("dtype", "bf16")),
                                RAD_NOWEIGHTS);
        if (!m.op_unshuffle) return RAD_E_INVAL;
        rw(b, m.op_unshuffle, {}, { m.b_in });
    }
    RAD_ARCH_TRY(conv(b, m, m.first, "esrgan.conv_first", m.in_ch, nf, m.Tt, false, m.b_in,
                      m.b_colt, wide, "none", m.b_feat));

    /* ---- the trunk */
    m.dense.resize((size_t)(m.blocks * 3));
    for (int64_t i = 0; i < m.blocks; ++i) {
        /* The first RRDB reads conv_first's output, which conv_body's residual reads again; the
         * rest read and write `x`. */
        const rad_buf xin = i == 0 ? m.b_feat : m.b_x;
        for (int d = 0; d < 3; ++d) {
            Dense& D = m.dense[(size_t)(i * 3 + d)];
            const rad_buf rin = d == 0 ? xin : m.b_r[(d - 1) & 1];
            const rad_buf rout = m.b_r[d & 1];
            for (int k = 0; k < 5; ++k) {
                const int64_t cin = nf + k * gc;
                const char* src = nm.ckpt("esrgan.body.%lld.rdb%d.conv%d", (long long)i, d + 1, k + 1);
                /* conv1 im2cols the block's input; conv k > 1 finds its newest input's columns
                 * written by conv k-1's own im2col (below), so declares none of its own. */
                RAD_ARCH_TRY(conv(b, m, D.c[k], src, cin, k < 4 ? gc : nf, m.Tt, false,
                                  k == 0 ? rin : 0, m.b_colt, wide, k < 4 ? "lrelu" : "none",
                                  k < 4 ? m.b_ck : m.b_c5, 0, k == 0));
                if (k < 4) {
                    /* conv k's output into the next slice of the columns. */
                    rad_op op = RAD_OP(b, "im2col_nhwc",
                                       RAD_PARAMS(RAD_RANGE("M", 1, m.Pt), RAD_INT("cin", gc),
                                                  RAD_INT("k", 3), RAD_INT("stride", 1),
                                                  RAD_STR("pad", "same"), RAD_INT("up", 1),
                                                  RAD_STR("dtype", "bf16")),
                                       RAD_NOWEIGHTS);
                    if (!op) return RAD_E_INVAL;
                    rw(b, op, { m.b_ck }, { m.b_colt });
                    D.c[k + 1].col = op;
                }
            }
            D.add = add_scaled(b, m.Pt, nf, 0.2, rin, m.b_c5, rout);
            if (!D.add) return RAD_E_INVAL;
        }
        rad_op op = add_scaled(b, m.Pt, nf, 0.2, xin, m.b_r[0], m.b_x);
        if (!op) return RAD_E_INVAL;
        m.rrdb_add.push_back(op);
    }
    RAD_ARCH_TRY(conv(b, m, m.body, "esrgan.conv_body", nf, nf, m.Tt, false, m.b_x, m.b_colt, wide,
                      "none", m.b_f2, m.b_feat));

    /* ---- upsampling and the output */
    m.up.resize((size_t)m.ups);
    rad_buf prev = m.b_f2;
    for (int64_t k = 0; k < m.ups; ++k) {
        const int64_t side = m.Tt << (k + 1);
        RAD_ARCH_TRY(conv(b, m, m.up[(size_t)k], nm.ckpt("esrgan.conv_up%lld", (long long)(k + 1)),
                          nf, nf, side, true, prev, m.b_colh, nf * 9, "lrelu", m.b_up[(size_t)k]));
        prev = m.b_up[(size_t)k];
    }
    RAD_ARCH_TRY(conv(b, m, m.hr, "esrgan.conv_hr", nf, nf, So, false, prev, m.b_colh, nf * 9,
                      "lrelu", m.b_hr));
    RAD_ARCH_TRY(conv(b, m, m.last, "esrgan.conv_last", nf, 3, So, false, m.b_hr, m.b_colh, nf * 9,
                      "none", m.b_rgb));
    m.op_cast = RAD_OP(b, "cast",
                       RAD_PARAMS(RAD_RANGE("M", 1, m.Pout), RAD_INT("n", 3), RAD_STR("from", "bf16"),
                                  RAD_STR("to", "f32")),
                       RAD_NOWEIGHTS);
    if (!m.op_cast) return RAD_E_INVAL;
    rw(b, m.op_cast, { m.b_rgb }, { m.b_out });

    RadImageFilterDecl d{};
    const char* nmeta = rad_meta_gets(meta, "general.name", "");
    d.name = *nmeta ? nmeta : "esrgan";
    d.scale = (int32_t)m.scale;
    d.tile = (int32_t)m.T;
    d.halo = kHalo;
    d.max_pixels = 0;
    d.image_out = m.b_out;
    RAD_ARCH_TRY(rad_declare_image_filter(b, &d));
    rad_note(b, "ESRGAN RRDBNet x%lld: %lld blocks of %lld features (growth %lld), tiles of %lld "
                "pixels (halo %d)", (long long)m.scale, (long long)m.blocks, (long long)nf,
             (long long)gc, (long long)m.T, (int)kHalo);
    return RAD_OK;
}

/* ================================================================== the pass */
/* An image view of a [side^2, ch] buffer: [side, side * ch]. */
static RadOperand img(RadCtx* c, rad_buf h, int64_t side, int64_t ch) {
    return RAD_P_T2(rad_buf_ptr(c, h), RAD_BF16, side, side * ch);
}

/* A convolution's im2col from `x` into columns [col0, col0 + cin 9) of `col` (pitch col_w). */
static void conv_col(RadCtx* c, rad_op op, RadOperand x, rad_buf col, int64_t col_w, int64_t col0,
                     int64_t cin, int64_t P) {
    RAD_ISSUE_N(c, op, P, x, bcol_at(col, 0, col_w, col0, cin * 9, P));
}
/* Its GEMM over the first cin 9 columns. */
static void conv_gemm(RadCtx* c, const Conv& v, rad_buf col, int64_t col_w, int64_t P,
                      RadOperand y, RadOperand res = RAD_NONE) {
    RAD_ISSUE_N(c, v.gemm, P, bcol_at(col, 0, col_w, 0, v.cin * 9, P), RAD_W(v.w), RAD_W(v.b), res,
                y);
}
/* A whole convolution at `side` output pixels a side, `x` an image of side / (up ? 2 : 1). */
static void conv_full(RadCtx* c, const Conv& v, rad_buf x, int64_t side, bool up, rad_buf col,
                      int64_t col_w, rad_buf y, RadOperand res = RAD_NONE) {
    const int64_t P = side * side, in_side = up ? side / 2 : side;
    conv_col(c, v.col, img(c, x, in_side, v.cin), col, col_w, 0, v.cin, P);
    conv_gemm(c, v, col, col_w, P, brows(y, P), res);
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    const RadFilterBatch* F = batch->filt_b;
    if (batch->gen != RAD_GEN_PASS_FILTER || !F) {
        rad_step_fail(c, "esrgan is an image filter and runs filter passes only");
        return;
    }
    if (F->tile != m.T || F->scale != m.scale) {
        rad_step_fail(c, "esrgan: a filter pass of another tile or scale than declared");
        return;
    }
    const int64_t nf = m.nf, gc = m.gc, wide = (nf + 4 * gc) * 9, Pt = m.Pt, Tt = m.Tt;
    const RadOperand pix = RAD_P_T2(F->pixels, RAD_F32, m.T, m.T * 3);

    /* conv_first, from the picture or its unshuffle. */
    if (m.unshuffle > 1) {
        RAD_ISSUE_N(c, m.op_unshuffle, Pt, pix, img(c, m.b_in, Tt, m.in_ch));
        conv_col(c, m.first.col, img(c, m.b_in, Tt, m.in_ch), m.b_colt, wide, 0, m.in_ch, Pt);
    } else {
        conv_col(c, m.first.col, pix, m.b_colt, wide, 0, m.in_ch, Pt);
    }
    conv_gemm(c, m.first, m.b_colt, wide, Pt, brows(m.b_feat, Pt));

    /* The trunk. */
    for (int64_t i = 0; i < m.blocks; ++i) {
        const rad_buf xin = i == 0 ? m.b_feat : m.b_x;
        for (int d = 0; d < 3; ++d) {
            const Dense& D = m.dense[(size_t)(i * 3 + d)];
            const rad_buf rin = d == 0 ? xin : m.b_r[(d - 1) & 1];
            const rad_buf rout = m.b_r[d & 1];
            conv_col(c, D.c[0].col, img(c, rin, Tt, nf), m.b_colt, wide, 0, nf, Pt);
            for (int k = 0; k < 5; ++k) {
                conv_gemm(c, D.c[k], m.b_colt, wide, Pt, brows(k < 4 ? m.b_ck : m.b_c5, Pt));
                if (k < 4)
                    conv_col(c, D.c[k + 1].col, img(c, m.b_ck, Tt, gc), m.b_colt, wide,
                             (nf + k * gc) * 9, gc, Pt);
            }
            RAD_ISSUE_N(c, D.add, Pt, brows(rin, Pt), brows(m.b_c5, Pt), brows(rout, Pt));
        }
        RAD_ISSUE_N(c, m.rrdb_add[(size_t)i], Pt, brows(xin, Pt), brows(m.b_r[0], Pt),
                    brows(m.b_x, Pt));
    }
    conv_full(c, m.body, m.b_x, Tt, false, m.b_colt, wide, m.b_f2, brows(m.b_feat, Pt));

    /* Upsampling, the high-resolution convolution and the last. */
    rad_buf prev = m.b_f2;
    for (int64_t k = 0; k < m.ups; ++k) {
        conv_full(c, m.up[(size_t)k], prev, Tt << (k + 1), true, m.b_colh, nf * 9,
                  m.b_up[(size_t)k]);
        prev = m.b_up[(size_t)k];
    }
    const int64_t So = m.T * m.scale;
    conv_full(c, m.hr, prev, So, false, m.b_colh, nf * 9, m.b_hr);
    conv_full(c, m.last, m.b_hr, So, false, m.b_colh, nf * 9, m.b_rgb);
    RAD_ISSUE_N(c, m.op_cast, m.Pout, brows(m.b_rgb, m.Pout), brows(m.b_out, m.Pout));
}

/* ================================================================== the probe */
/* The rows of a pass: a tile's pixels. */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    const int64_t scale = rad_meta_geti(meta, "esrgan.scale", 4);
    const int64_t T = std::clamp<int64_t>(kOutSide / std::max<int64_t>(scale, 1), 128, 512);
    out->gen_rows = T * T;
    out->gen_filter = 1;
    return RAD_OK;
}

}  /* namespace esrgan */

RAD_ARCH_PROBE(esrgan)
/* Every per-instance state above is indexed by slot (rad_build_slot / rad_slot). */
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(esrgan, "esrgan", "", "0.1.0",
                "ESRGAN's RRDBNet (Real-ESRGAN, 4x-UltraSharp, NMKD...): a picture upscaled 1, 2, "
                "4 or 8 times a side in overlapping tiles; bf16")
