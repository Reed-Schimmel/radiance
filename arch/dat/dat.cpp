/* dat -- DAT, the Dual Aggregation Transformer (Chen et al., ICCV 2023) as an upscaler:
 * 4xFaceUpSharpDAT, 4xRealWebPhoto_v4_dat2, 4xNomos2_hq_dat2, ...: a picture to the same picture
 * `scale` times its size a side. An image filter (abi/rad_builder.h, rad_declare_image_filter): the
 * core cuts the picture into overlapping tiles and runs one pass a tile.
 *
 * ============================== THE MODEL ==============================
 *
 * As rad-convert's importer names it (core/format/checkpoint.cpp, open_dat), under dat., C the
 * embedding and d = C / heads:
 *
 *   conv_first       3x3, 3 -> C (its bias already less the RGB mean's response)
 *   before_RG.1      LayerNorm over C
 *   layers.i         residual groups: blocks.j, then `conv` (1conv: 3x3; 3conv: 3x3 to C/4, lrelu,
 *                    1x1, lrelu, 3x3 back), added to the group's input
 *   blocks.j         x += attn(norm1(x)); x += ffn(norm2(x)). attn is
 *                      j even: spatial. qkv; the channels' first half attends within split_h x
 *                      split_w windows and the second within split_w x split_h ones (heads / 2
 *                      each, a position-bias table each: rpb0, rpb1), shifted by half a window in
 *                      Swin's pattern on some blocks; beside it a 3x3 depthwise conv + GELU of v
 *                      (BatchNorm folded); their adaptive interaction: the attention gated per
 *                      channel by ci(mean of the conv), the conv per token by si(attention)
 *                      j odd: channel. XCiT's cross-covariance attention per head over the tile,
 *                      the same conv of v; the conv gated per channel by ci(mean of the
 *                      attention), the attention per token by si(conv)
 *                    and then proj. ffn: fc1, GELU, the second half LayerNormed and through a 3x3
 *                    depthwise conv, times the first half (the spatial gate), fc2
 *   norm             LayerNorm, then conv_after_body (as a group's conv) plus conv_first's output
 *   upsampling       pixelshuffle: conv_before_upsample 3x3 to feat + leaky ReLU (0.01), then per
 *                    x2 a 3x3 to 4 feat and a pixel shuffle (or one to 9 feat for x3), conv_last
 *                    3x3 to RGB (its bias plus the mean); pixelshuffledirect: one 3x3 to 3 s^2
 *                    and a pixel shuffle
 *
 * Linear layers are gemm_nt_bias with the GELU, sigmoid or residual in the epilogue; convolutions
 * im2col_nhwc then gemm_nt_bias. The attention reads q, k and v as column slices of the qkv
 * projection: attn_swin twice (each half of the channels) or attn_xca_map + attn_xca_apply.
 *
 * ============================== THE TILE ==============================
 *
 * 256 input pixels a side, a multiple of every window (8 x 32 in the released models), 32 of them
 * halo. The channel attention and the interaction's means see the whole tile, as torch's model sees
 * whatever it is given (tiling with these is what every runner does).
 */
#include <arch/rad_arch.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace dat {

using namespace rad::arch;

enum { kTile = 256, kHalo = 32 };

struct Lin {
    rad_weight w = 0, b = 0;
    rad_op     op = 0;
};

struct Conv {
    rad_weight w = 0, b = 0;
    rad_op     col = 0, gemm = 0;
    int64_t    cin = 0, cout = 0, k = 3, side = 0;
};

struct Norm {
    rad_weight w = 0, b = 0;
    rad_op     op = 0;
};

struct Block {
    bool       spatial = true, shifted = false;
    Norm       n1, n2, sgn;
    Lin        qkv, proj, ci1, ci2, si1, si2, fc1, fc2;
    rad_weight rpb0 = 0, rpb1 = 0, temp = 0, dw_w = 0, dw_b = 0, sg_w = 0, sg_b = 0;
    rad_op     op_sw0 = 0, op_sw1 = 0, op_xmap = 0, op_xapply = 0, op_dw = 0, op_pool = 0,
               op_mix = 0, op_sg = 0;
};

struct Group {
    std::vector<Block> blk;
    rad_op op_save = 0;
    Conv   c1, c2, c3;               /* 1conv: c1 only */
};

struct Model {
    Names   nm{""};
    int64_t scale = 4, C = 180, heads = 6, hd = 30, sh = 8, sw = 32, ffn = 360, feat = 64;
    bool    three = false, direct = false;
    int64_t P = kTile * kTile;
    std::vector<int64_t> depth;
    Conv    first, after1, after2, after3, before, last;
    std::vector<Conv> up;            /* pixelshuffle: one a x2 (or the x3); direct: one */
    std::vector<rad_op> shuffle;
    Norm    pre, post;
    rad_op  op_cast = 0;
    std::vector<Group> grp;
    rad_buf b_f = 0, b_x = 0, b_rg = 0, b_n = 0, b_qkv = 0, b_att = 0, b_cv = 0, b_mix = 0,
            b_h = 0, b_ln = 0, b_sg = 0, b_mean = 0, b_cg1 = 0, b_cg = 0, b_sg1 = 0, b_tg = 0,
            b_A = 0, b_col = 0, b_r1 = 0, b_r2 = 0, b_rgb = 0, b_out = 0;
    std::vector<rad_buf> b_up;       /* each upsampling stage's output (shuffled) */
    rad_buf b_upc = 0;               /* a stage's convolution output, before its shuffle */
};

static Model g_model[RAD_MAX_SLOTS];

/* ================================================================== declare */
static rad_weight wt(RadBuilder* b, Model& m, const char* name, uint32_t dt,
                     std::initializer_list<int64_t> shape) {
    Names& nm = m.nm;
    const char* wn = nm.f("%s", name);
    if (map_copy(b, wn, nm.ckpt("%s", name)) < 0) return 0;
    return decl_w(b, wn, dt, shape, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, grp_layer(0));
}

/* gemm_nt_bias over `rows` rows: x [rows, K] -> y [rows, N], `act` and an optional residual. */
static int lin(RadBuilder* b, Model& m, Lin& l, const char* src, int64_t rows, int64_t N,
               int64_t K, const char* act, rad_buf x, rad_buf y, rad_buf res = 0) {
    Names& nm = m.nm;
    l.w = wt(b, m, nm.f("%s.weight", src), RAD_BF16, { N, K });
    l.b = wt(b, m, nm.f("%s.bias", src), RAD_BF16, { N });
    if (!l.w || !l.b) return RAD_E_INVAL;
    l.op = RAD_OP(b, "gemm_nt_bias",
                  RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                             RAD_STR("dtype", "bf16"), RAD_STR("act", act)),
                  RAD_WEIGHTS(l.w, l.b));
    if (!l.op) return RAD_E_INVAL;
    if (res) rw(b, l.op, { x, res }, { y });
    else     rw(b, l.op, { x }, { y });
    return RAD_OK;
}

/* A k x k convolution over a side x side image: im2col into `col`, then the GEMM. */
static int conv(RadBuilder* b, Model& m, Conv& c, const char* src, int64_t cin, int64_t cout,
                int64_t k, int64_t side, const char* act, rad_buf x, rad_buf y, rad_buf res = 0) {
    Names& nm = m.nm;
    const int64_t P = side * side;
    c.cin = cin;
    c.cout = cout;
    c.k = k;
    c.side = side;
    c.w = wt(b, m, nm.f("%s.weight", src), RAD_BF16, { cout, cin * k * k });
    c.b = wt(b, m, nm.f("%s.bias", src), RAD_BF16, { cout });
    if (!c.w || !c.b) return RAD_E_INVAL;
    if (k > 1) {
        c.col = RAD_OP(b, "im2col_nhwc",
                       RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("cin", cin), RAD_INT("k", k),
                                  RAD_INT("stride", 1), RAD_STR("pad", "same"), RAD_INT("up", 1),
                                  RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS);
        if (!c.col) return RAD_E_INVAL;
        if (x) rw(b, c.col, { x }, { m.b_col });
        else   rw(b, c.col, {}, { m.b_col });
    }
    c.gemm = RAD_OP(b, "gemm_nt_bias",
                    RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("N", cout), RAD_INT("K", cin * k * k),
                               RAD_STR("dtype", "bf16"), RAD_STR("act", act)),
                    RAD_WEIGHTS(c.w, c.b));
    if (!c.gemm) return RAD_E_INVAL;
    const rad_buf in = k > 1 ? m.b_col : x;
    if (res) rw(b, c.gemm, { in, res }, { y });
    else     rw(b, c.gemm, { in }, { y });
    return RAD_OK;
}

static int norm(RadBuilder* b, Model& m, Norm& n, const char* src, int64_t width, rad_buf x,
                rad_buf y) {
    Names& nm = m.nm;
    n.w = wt(b, m, nm.f("%s.weight", src), RAD_BF16, { width });
    n.b = wt(b, m, nm.f("%s.bias", src), RAD_BF16, { width });
    if (!n.w || !n.b) return RAD_E_INVAL;
    n.op = RAD_OP(b, "layernorm",
                  RAD_PARAMS(RAD_RANGE("M", 1, m.P), RAD_INT("n", width), RAD_F64("eps", 1e-5),
                             RAD_STR("dtype", "bf16")),
                  RAD_WEIGHTS(n.w, n.b));
    if (!n.op) return RAD_E_INVAL;
    rw(b, n.op, { x }, { y });
    return RAD_OK;
}

/* A residual group's closing convolution(s), the group's input `res` added: into `y`. */
static int group_conv(RadBuilder* b, Model& m, Conv& c1, Conv& c2, Conv& c3, const char* src,
                      rad_buf x, rad_buf y, rad_buf res) {
    Names& nm = m.nm;
    const int64_t C = m.C;
    if (!m.three) return conv(b, m, c1, src, C, C, 3, kTile, "none", x, y, res);
    RAD_ARCH_TRY(conv(b, m, c1, nm.f("%s.0", src), C, C / 4, 3, kTile, "lrelu", x, m.b_r1));
    RAD_ARCH_TRY(conv(b, m, c2, nm.f("%s.2", src), C / 4, C / 4, 1, kTile, "lrelu", m.b_r1, m.b_r2));
    return conv(b, m, c3, nm.f("%s.4", src), C / 4, C, 3, kTile, "none", m.b_r2, y, res);
}

/* Spatial blocks shifted in DAT's pattern: in an even group blocks 2, 6, 10, ..., in an odd one
 * blocks 0, 4, 8, .... */
static bool shifted(int64_t g, int64_t j) {
    return (g % 2 == 0 && j > 0 && (j - 2) % 4 == 0) || (g % 2 != 0 && j % 4 == 0);
}

static int declare_block(RadBuilder* b, Model& m, Block& B, int64_t g, int64_t j) {
    Names& nm = m.nm;
    const int64_t P = m.P, C = m.C, half = m.ffn / 2;
    const std::string pre = std::string("dat.layers.") + std::to_string(g) + ".blocks." +
                            std::to_string(j);
    const char* p = nm.f("%s", pre.c_str());
    B.spatial = j % 2 == 0;
    B.shifted = B.spatial && shifted(g, j);
    RAD_ARCH_TRY(norm(b, m, B.n1, nm.f("%s.norm1", p), C, m.b_x, m.b_n));
    RAD_ARCH_TRY(lin(b, m, B.qkv, nm.f("%s.attn.qkv", p), P, 3 * C, C, "none", m.b_n, m.b_qkv));
    const double scale = 1.0 / std::sqrt((double)m.hd);
    if (B.spatial) {
        const int64_t T = (2 * m.sh - 1) * (2 * m.sw - 1);
        B.rpb0 = wt(b, m, nm.f("%s.attn.rpb0", p), RAD_F32, { T, m.heads / 2 });
        B.rpb1 = wt(b, m, nm.f("%s.attn.rpb1", p), RAD_F32, { T, m.heads / 2 });
        if (!B.rpb0 || !B.rpb1) return RAD_E_INVAL;
        for (int br = 0; br < 2; ++br) {
            const int64_t wh = br ? m.sw : m.sh, ww = br ? m.sh : m.sw;
            rad_op op = RAD_OP(b, "attn_swin",
                               RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", m.hd),
                                          RAD_INT("n_head", m.heads / 2), RAD_INT("width", kTile),
                                          RAD_INT("win_h", wh), RAD_INT("win_w", ww),
                                          RAD_INT("shift_h", B.shifted ? wh / 2 : 0),
                                          RAD_INT("shift_w", B.shifted ? ww / 2 : 0),
                                          RAD_F64("scale", scale), RAD_STR("dtype", "bf16")),
                               RAD_WEIGHTS(br ? B.rpb1 : B.rpb0));
            if (!op) return RAD_E_INVAL;
            rw(b, op, { m.b_qkv }, { m.b_att });
            (br ? B.op_sw1 : B.op_sw0) = op;
        }
    } else {
        B.temp = wt(b, m, nm.f("%s.attn.temperature", p), RAD_F32, { m.heads });
        if (!B.temp) return RAD_E_INVAL;
        B.op_xmap = RAD_OP(b, "attn_xca_map",
                           RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", m.hd),
                                      RAD_INT("n_head", m.heads), RAD_STR("dtype", "bf16")),
                           RAD_WEIGHTS(B.temp));
        B.op_xapply = RAD_OP(b, "attn_xca_apply",
                             RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", m.hd),
                                        RAD_INT("n_head", m.heads), RAD_STR("dtype", "bf16")),
                             RAD_NOWEIGHTS);
        if (!B.op_xmap || !B.op_xapply) return RAD_E_INVAL;
        rw(b, B.op_xmap, { m.b_qkv }, { m.b_A });
        rw(b, B.op_xapply, { m.b_A, m.b_qkv }, { m.b_att });
    }
    /* The conv branch over v, BatchNorm folded, GELU. */
    B.dw_w = wt(b, m, nm.f("%s.attn.dwconv.weight", p), RAD_BF16, { C, 9 });
    B.dw_b = wt(b, m, nm.f("%s.attn.dwconv.bias", p), RAD_BF16, { C });
    if (!B.dw_w || !B.dw_b) return RAD_E_INVAL;
    B.op_dw = RAD_OP(b, "conv2d_dw",
                     RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", C), RAD_INT("width", kTile),
                                RAD_INT("k", 3), RAD_STR("act", "gelu"), RAD_STR("dtype", "bf16")),
                     RAD_WEIGHTS(B.dw_w, B.dw_b));
    if (!B.op_dw) return RAD_E_INVAL;
    rw(b, B.op_dw, { m.b_qkv }, { m.b_cv });
    /* The adaptive interaction: the channel gate from the mean of one branch, the token gate from
     * the other (spatial: mean of the conv, tokens of the attention; channel: the reverse). */
    const rad_buf pooled = B.spatial ? m.b_cv : m.b_att, tokens = B.spatial ? m.b_att : m.b_cv;
    B.op_pool = RAD_OP(b, "pool_rows",
                       RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", C), RAD_INT("k", P),
                                  RAD_STR("dtype", "bf16")),
                       RAD_NOWEIGHTS);
    if (!B.op_pool) return RAD_E_INVAL;
    rw(b, B.op_pool, { pooled }, { m.b_mean });
    RAD_ARCH_TRY(lin(b, m, B.ci1, nm.f("%s.attn.ci1", p), 1, C / 8, C, "gelu", m.b_mean, m.b_cg1));
    RAD_ARCH_TRY(lin(b, m, B.ci2, nm.f("%s.attn.ci2", p), 1, C, C / 8, "sigmoid", m.b_cg1, m.b_cg));
    RAD_ARCH_TRY(lin(b, m, B.si1, nm.f("%s.attn.si1", p), P, C / 16, C, "gelu", tokens, m.b_sg1));
    RAD_ARCH_TRY(lin(b, m, B.si2, nm.f("%s.attn.si2", p), P, 1, C / 16, "sigmoid", m.b_sg1, m.b_tg));
    B.op_mix = RAD_OP(b, "gate_mix",
                      RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", C), RAD_STR("dtype", "bf16")),
                      RAD_NOWEIGHTS);
    if (!B.op_mix) return RAD_E_INVAL;
    /* The channel gate multiplies the branch it was not pooled from, the token gate the branch it
     * was not computed from: tokens gc + pooled gr. */
    rw(b, B.op_mix, { tokens, m.b_cg, pooled, m.b_tg }, { m.b_mix });
    RAD_ARCH_TRY(lin(b, m, B.proj, nm.f("%s.attn.proj", p), P, C, C, "none", m.b_mix, m.b_x, m.b_x));
    /* The feed-forward with its spatial gate. */
    RAD_ARCH_TRY(norm(b, m, B.n2, nm.f("%s.norm2", p), C, m.b_x, m.b_n));
    RAD_ARCH_TRY(lin(b, m, B.fc1, nm.f("%s.ffn.fc1", p), P, m.ffn, C, "gelu", m.b_n, m.b_h));
    RAD_ARCH_TRY(norm(b, m, B.sgn, nm.f("%s.ffn.sg.norm", p), half, m.b_h, m.b_ln));
    B.sg_w = wt(b, m, nm.f("%s.ffn.sg.conv.weight", p), RAD_BF16, { half, 9 });
    B.sg_b = wt(b, m, nm.f("%s.ffn.sg.conv.bias", p), RAD_BF16, { half });
    if (!B.sg_w || !B.sg_b) return RAD_E_INVAL;
    B.op_sg = RAD_OP(b, "conv2d_dw",
                     RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", half), RAD_INT("width", kTile),
                                RAD_INT("k", 3), RAD_STR("act", "none"), RAD_STR("dtype", "bf16")),
                     RAD_WEIGHTS(B.sg_w, B.sg_b));
    if (!B.op_sg) return RAD_E_INVAL;
    rw(b, B.op_sg, { m.b_ln, m.b_h }, { m.b_sg });
    RAD_ARCH_TRY(lin(b, m, B.fc2, nm.f("%s.ffn.fc2", p), P, C, half, "none", m.b_sg, m.b_x, m.b_x));
    return RAD_OK;
}

static int declare(RadBuilder* b, const RadModelMeta* meta, const RadBuildCtx* ctx) {
    if (!b || !meta || !ctx || ctx->rank < 0 || rad_build_slot(ctx) >= RAD_MAX_SLOTS)
        return RAD_E_INVAL;
    Model& m = g_model[rad_build_slot(ctx)];
    m = Model{};
    m.nm = Names(ctx->scope);
    if (ctx->world_size > 1) {
        fprintf(stderr, "radiance: dat runs on one card (--tp 1)\n");
        return RAD_E_UNSUPPORTED;
    }
    m.scale = rad_meta_geti(meta, "dat.scale", 4);
    m.C = rad_meta_geti(meta, "dat.embed", 180);
    m.heads = rad_meta_geti(meta, "dat.heads", 6);
    m.sh = rad_meta_geti(meta, "dat.split_h", 8);
    m.sw = rad_meta_geti(meta, "dat.split_w", 32);
    m.ffn = rad_meta_geti(meta, "dat.ffn", 360);
    m.feat = rad_meta_geti(meta, "dat.feat", 64);
    m.three = std::strcmp(rad_meta_gets(meta, "dat.resi", "1conv"), "3conv") == 0;
    m.direct = std::strcmp(rad_meta_gets(meta, "dat.upsampler", "pixelshuffle"),
                           "pixelshuffledirect") == 0;
    const int64_t layers = rad_meta_geti(meta, "dat.layers", 0);
    for (int64_t i = 0; i < layers; ++i)
        m.depth.push_back(rad_meta_geti(meta, m.nm.f("dat.depth.%lld", (long long)i), 0));
    m.hd = m.heads > 0 ? m.C / m.heads : 0;
    bool ok = layers >= 1 && m.heads >= 2 && m.heads % 2 == 0 && m.C % m.heads == 0 &&
              m.hd <= 64 && m.C >= 16 && m.ffn >= 2 && m.ffn % 2 == 0 && m.feat >= 1 &&
              m.sh >= 1 && m.sw >= 1 && rad_meta_geti(meta, "dat.qkv_bias", 1) == 1 &&
              kTile % m.sh == 0 && kTile % m.sw == 0 &&
              (m.scale == 2 || m.scale == 3 || m.scale == 4 || m.scale == 8);
    for (int64_t d : m.depth) ok = ok && d >= 1;
    if (!ok) {
        fprintf(stderr, "radiance: dat: the container's geometry is not a DAT this plugin serves "
                        "(an even head count of at most 64-wide heads, windows dividing %d, qkv "
                        "biases, x2/x3/x4/x8); convert the checkpoint with rad-convert\n", (int)kTile);
        return RAD_E_UNSUPPORTED;
    }
    Names& nm = m.nm;
    const int64_t P = m.P, C = m.C, s = m.scale, nf = m.feat;
    /* The upsampling stages' sides: pixelshuffle's convs run at kTile, 2 kTile, ... (x3: kTile). */
    std::vector<int64_t> stage_side;
    if (!m.direct) {
        if (s == 3) stage_side.push_back(kTile);
        else for (int64_t sd = kTile; sd < kTile * s; sd *= 2) stage_side.push_back(sd);
    }
    const int64_t So = kTile * s, Po = So * So;
    int64_t col_w = (int64_t)P * C * 9;
    for (int64_t sd : stage_side) col_w = std::max(col_w, sd * sd * nf * 9);
    col_w = std::max(col_w, Po * nf * 9);   /* conv_last at the output side */

    m.b_f = decl_b(b, nm.f("f"), RAD_BF16, { P, C });
    m.b_x = decl_b(b, nm.f("x"), RAD_BF16, { P, C });
    m.b_rg = decl_b(b, nm.f("rg"), RAD_BF16, { P, C });
    m.b_n = decl_b(b, nm.f("n"), RAD_BF16, { P, C });
    m.b_qkv = decl_b(b, nm.f("qkv"), RAD_BF16, { P, 3 * C });
    m.b_att = decl_b(b, nm.f("att"), RAD_BF16, { P, C });
    m.b_cv = decl_b(b, nm.f("cv"), RAD_BF16, { P, C });
    m.b_mix = decl_b(b, nm.f("mix"), RAD_BF16, { P, C });
    m.b_h = decl_b(b, nm.f("h"), RAD_BF16, { P, m.ffn });
    m.b_ln = decl_b(b, nm.f("ln"), RAD_BF16, { P, m.ffn / 2 });
    m.b_sg = decl_b(b, nm.f("sg"), RAD_BF16, { P, m.ffn / 2 });
    m.b_mean = decl_b(b, nm.f("mean"), RAD_BF16, { 1, C });
    m.b_cg1 = decl_b(b, nm.f("cg1"), RAD_BF16, { 1, C / 8 });
    m.b_cg = decl_b(b, nm.f("cg"), RAD_BF16, { 1, C });
    m.b_sg1 = decl_b(b, nm.f("sg1"), RAD_BF16, { P, C / 16 });
    m.b_tg = decl_b(b, nm.f("tg"), RAD_BF16, { P, 1 });
    m.b_A = decl_b(b, nm.f("xca_map"), RAD_F32, { C, m.hd });
    m.b_col = decl_b(b, nm.f("col"), RAD_BF16, { (col_w + 63) / 64, 64 });
    if (m.three) {
        m.b_r1 = decl_b(b, nm.f("r1"), RAD_BF16, { P, C / 4 });
        m.b_r2 = decl_b(b, nm.f("r2"), RAD_BF16, { P, C / 4 });
    }
    m.b_rgb = decl_b(b, nm.f("rgb"), RAD_BF16, { Po, 3 });
    m.b_out = decl_b(b, nm.f("image_out"), RAD_F32, { Po, 3 }, RAD_BUF_PERSIST);

    RAD_ARCH_TRY(conv(b, m, m.first, "dat.conv_first", 3, C, 3, kTile, "none", 0, m.b_f));
    RAD_ARCH_TRY(norm(b, m, m.pre, "dat.before_RG.1", C, m.b_f, m.b_x));
    m.grp.resize((size_t)layers);
    for (int64_t g = 0; g < layers; ++g) {
        Group& G = m.grp[(size_t)g];
        G.op_save = RAD_OP(b, "cast",
                           RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", C),
                                      RAD_STR("from", "bf16"), RAD_STR("to", "bf16")),
                           RAD_NOWEIGHTS);
        if (!G.op_save) return RAD_E_INVAL;
        rw(b, G.op_save, { m.b_x }, { m.b_rg });
        G.blk.resize((size_t)m.depth[(size_t)g]);
        for (int64_t j = 0; j < m.depth[(size_t)g]; ++j)
            RAD_ARCH_TRY(declare_block(b, m, G.blk[(size_t)j], g, j));
        RAD_ARCH_TRY(group_conv(b, m, G.c1, G.c2, G.c3, nm.f("dat.layers.%lld.conv", (long long)g),
                                m.b_x, m.b_x, m.b_rg));
    }
    RAD_ARCH_TRY(norm(b, m, m.post, "dat.norm", C, m.b_x, m.b_n));
    RAD_ARCH_TRY(group_conv(b, m, m.after1, m.after2, m.after3, "dat.conv_after_body", m.b_n, m.b_x,
                            m.b_f));
    if (m.direct) {
        m.up.resize(1);
        m.b_upc = decl_b(b, nm.f("upc"), RAD_BF16, { P, 3 * s * s });
        RAD_ARCH_TRY(conv(b, m, m.up[0], "dat.upsample.0", C, 3 * s * s, 3, kTile, "none", m.b_x,
                          m.b_upc));
        rad_op op = RAD_OP(b, "pixel_shuffle",
                           RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("C", 3), RAD_INT("r", s),
                                      RAD_STR("dtype", "bf16")),
                           RAD_NOWEIGHTS);
        if (!op) return RAD_E_INVAL;
        rw(b, op, { m.b_upc }, { m.b_rgb });
        m.shuffle.push_back(op);
    } else {
        const int64_t r = s == 3 ? 3 : 2;
        m.b_up.push_back(decl_b(b, nm.f("u0"), RAD_BF16, { P, nf }));
        RAD_ARCH_TRY(conv(b, m, m.before, "dat.conv_before_upsample.0", C, nf, 3, kTile,
                          "lrelu001", m.b_x, m.b_up[0]));
        const int64_t maxp = stage_side.back() * stage_side.back();
        m.b_upc = decl_b(b, nm.f("upc"), RAD_BF16, { maxp, r * r * nf });
        m.up.resize(stage_side.size());
        for (size_t k = 0; k < stage_side.size(); ++k) {
            const int64_t sd = stage_side[k], Pk = sd * sd;
            RAD_ARCH_TRY(conv(b, m, m.up[k], nm.f("dat.upsample.%lld", (long long)(2 * k)), nf,
                              r * r * nf, 3, sd, "none", m.b_up[k], m.b_upc));
            m.b_up.push_back(decl_b(b, nm.f("u%lld", (long long)(k + 1)), RAD_BF16,
                                    { Pk * r * r, nf }));
            rad_op op = RAD_OP(b, "pixel_shuffle",
                               RAD_PARAMS(RAD_RANGE("M", 1, Pk), RAD_INT("C", nf), RAD_INT("r", r),
                                          RAD_STR("dtype", "bf16")),
                               RAD_NOWEIGHTS);
            if (!op) return RAD_E_INVAL;
            rw(b, op, { m.b_upc }, { m.b_up[k + 1] });
            m.shuffle.push_back(op);
        }
        RAD_ARCH_TRY(conv(b, m, m.last, "dat.conv_last", nf, 3, 3, So, "none", m.b_up.back(),
                          m.b_rgb));
    }
    m.op_cast = RAD_OP(b, "cast",
                       RAD_PARAMS(RAD_RANGE("M", 1, Po), RAD_INT("n", 3), RAD_STR("from", "bf16"),
                                  RAD_STR("to", "f32")),
                       RAD_NOWEIGHTS);
    if (!m.op_cast) return RAD_E_INVAL;
    rw(b, m.op_cast, { m.b_rgb }, { m.b_out });

    RadImageFilterDecl d{};
    const char* nmeta = rad_meta_gets(meta, "general.name", "");
    d.name = *nmeta ? nmeta : "dat";
    d.scale = (int32_t)s;
    d.tile = kTile;
    d.halo = kHalo;
    d.max_pixels = 0;
    d.image_out = m.b_out;
    RAD_ARCH_TRY(rad_declare_image_filter(b, &d));
    int64_t blocks = 0;
    for (int64_t dd : m.depth) blocks += dd;
    rad_note(b, "DAT x%lld: %lld groups, %lld blocks of %lld features (%lld heads of %lld), %lldx%lld "
                "windows, FFN %lld, %s, %s; tiles of %d pixels (halo %d)", (long long)s,
             (long long)layers, (long long)blocks, (long long)C, (long long)m.heads,
             (long long)m.hd, (long long)m.sh, (long long)m.sw, (long long)m.ffn,
             m.three ? "3conv" : "1conv", m.direct ? "one-step upsampler" : "pixel shuffle",
             (int)kTile, (int)kHalo);
    return RAD_OK;
}

/* ================================================================== the pass */
static RadOperand img(RadCtx* c, rad_buf h, int64_t side, int64_t ch) {
    return RAD_P_T2(rad_buf_ptr(c, h), RAD_BF16, side, side * ch);
}

/* The column buffer's first P x K elements as [P, K]. */
static RadOperand cols(RadCtx* c, const Model& m, int64_t P, int64_t K) {
    return RAD_P_T2(rad_buf_ptr(c, m.b_col), RAD_BF16, P, K);
}

static void conv_issue(RadCtx* c, const Model& m, const Conv& v, RadOperand x, RadOperand y,
                       RadOperand res = RAD_NONE) {
    const int64_t P = v.side * v.side, K = v.cin * v.k * v.k;
    if (v.k > 1) {
        RAD_ISSUE_N(c, v.col, P, x, cols(c, m, P, K));
        RAD_ISSUE_N(c, v.gemm, P, cols(c, m, P, K), RAD_W(v.w), RAD_W(v.b), res, y);
    } else {
        RAD_ISSUE_N(c, v.gemm, P, x, RAD_W(v.w), RAD_W(v.b), res, y);
    }
}

static void lin_issue(RadCtx* c, const Lin& l, int64_t rows, RadOperand x, RadOperand y,
                      RadOperand res = RAD_NONE) {
    RAD_ISSUE_N(c, l.op, rows, x, RAD_W(l.w), RAD_W(l.b), res, y);
}

static void norm_issue(RadCtx* c, const Norm& n, int64_t rows, RadOperand x, RadOperand y) {
    RAD_ISSUE_N(c, n.op, rows, x, RAD_W(n.w), RAD_W(n.b), y);
}

static void group_conv_issue(RadCtx* c, const Model& m, const Conv& c1, const Conv& c2,
                             const Conv& c3, rad_buf x, rad_buf y, rad_buf res) {
    const int64_t P = m.P, C = m.C;
    if (!m.three) {
        conv_issue(c, m, c1, img(c, x, kTile, C), brows(y, P), brows(res, P));
        return;
    }
    conv_issue(c, m, c1, img(c, x, kTile, C), brows(m.b_r1, P));
    conv_issue(c, m, c2, brows(m.b_r1, P), brows(m.b_r2, P));
    conv_issue(c, m, c3, img(c, m.b_r2, kTile, C / 4), brows(y, P), brows(res, P));
}

static void block_issue(RadCtx* c, const Model& m, const Block& B) {
    const int64_t P = m.P, C = m.C, half = m.ffn / 2, hc = C / 2;
    norm_issue(c, B.n1, P, brows(m.b_x, P), brows(m.b_n, P));
    lin_issue(c, B.qkv, P, brows(m.b_n, P), brows(m.b_qkv, P));
    if (B.spatial) {
        RAD_ISSUE_N(c, B.op_sw0, P, bcol(m.b_qkv, 0, hc, P), bcol(m.b_qkv, C, hc, P),
                    bcol(m.b_qkv, 2 * C, hc, P), RAD_W(B.rpb0), bcol(m.b_att, 0, hc, P));
        RAD_ISSUE_N(c, B.op_sw1, P, bcol(m.b_qkv, hc, hc, P), bcol(m.b_qkv, C + hc, hc, P),
                    bcol(m.b_qkv, 2 * C + hc, hc, P), RAD_W(B.rpb1), bcol(m.b_att, hc, hc, P));
    } else {
        RAD_ISSUE_N(c, B.op_xmap, P, bcol(m.b_qkv, 0, C, P), bcol(m.b_qkv, C, C, P), RAD_W(B.temp),
                    RAD_P_T2(rad_buf_ptr(c, m.b_A), RAD_F32, C, m.hd));
        RAD_ISSUE_N(c, B.op_xapply, P, RAD_P_T2(rad_buf_ptr(c, m.b_A), RAD_F32, C, m.hd),
                    bcol(m.b_qkv, 2 * C, C, P), brows(m.b_att, P));
    }
    RAD_ISSUE_N(c, B.op_dw, P, bcol(m.b_qkv, 2 * C, C, P), RAD_W(B.dw_w), RAD_W(B.dw_b), RAD_NONE,
                brows(m.b_cv, P));
    const rad_buf pooled = B.spatial ? m.b_cv : m.b_att, tokens = B.spatial ? m.b_att : m.b_cv;
    RAD_ISSUE_N(c, B.op_pool, P, brows(pooled, P), brows(m.b_mean, 1));
    lin_issue(c, B.ci1, 1, brows(m.b_mean, 1), brows(m.b_cg1, 1));
    lin_issue(c, B.ci2, 1, brows(m.b_cg1, 1), brows(m.b_cg, 1));
    lin_issue(c, B.si1, P, brows(tokens, P), brows(m.b_sg1, P));
    lin_issue(c, B.si2, P, brows(m.b_sg1, P), brows(m.b_tg, P));
    RAD_ISSUE_N(c, B.op_mix, P, brows(tokens, P), brows(m.b_cg, 1), brows(pooled, P),
                brows(m.b_tg, P), brows(m.b_mix, P));
    lin_issue(c, B.proj, P, brows(m.b_mix, P), brows(m.b_x, P), brows(m.b_x, P));
    norm_issue(c, B.n2, P, brows(m.b_x, P), brows(m.b_n, P));
    lin_issue(c, B.fc1, P, brows(m.b_n, P), brows(m.b_h, P));
    norm_issue(c, B.sgn, P, bcol(m.b_h, half, half, P), brows(m.b_ln, P));
    RAD_ISSUE_N(c, B.op_sg, P, brows(m.b_ln, P), RAD_W(B.sg_w), RAD_W(B.sg_b),
                bcol(m.b_h, 0, half, P), brows(m.b_sg, P));
    lin_issue(c, B.fc2, P, brows(m.b_sg, P), brows(m.b_x, P), brows(m.b_x, P));
}

static void step(RadCtx* c, const RadBatch* batch) {
    const Model& m = g_model[rad_slot(c)];
    const RadFilterBatch* F = batch->filt_b;
    if (batch->gen != RAD_GEN_PASS_FILTER || !F) {
        rad_step_fail(c, "dat is an image filter and runs filter passes only");
        return;
    }
    if (F->tile != kTile || F->scale != m.scale) {
        rad_step_fail(c, "dat: a filter pass of another tile or scale than declared");
        return;
    }
    const int64_t P = m.P, C = m.C, s = m.scale, nf = m.feat;
    const RadOperand pix = RAD_P_T2(F->pixels, RAD_F32, kTile, kTile * 3);
    conv_issue(c, m, m.first, pix, brows(m.b_f, P));
    norm_issue(c, m.pre, P, brows(m.b_f, P), brows(m.b_x, P));
    for (const Group& G : m.grp) {
        RAD_ISSUE_N(c, G.op_save, P, brows(m.b_x, P), brows(m.b_rg, P));
        for (const Block& B : G.blk) block_issue(c, m, B);
        group_conv_issue(c, m, G.c1, G.c2, G.c3, m.b_x, m.b_x, m.b_rg);
    }
    norm_issue(c, m.post, P, brows(m.b_x, P), brows(m.b_n, P));
    group_conv_issue(c, m, m.after1, m.after2, m.after3, m.b_n, m.b_x, m.b_f);
    const int64_t So = kTile * s, Po = So * So;
    if (m.direct) {
        conv_issue(c, m, m.up[0], img(c, m.b_x, kTile, C), brows(m.b_upc, P));
        RAD_ISSUE_N(c, m.shuffle[0], P, img(c, m.b_upc, kTile, 3 * s * s), RAD_NONE,
                    img(c, m.b_rgb, So, 3));
    } else {
        const int64_t r = s == 3 ? 3 : 2;
        conv_issue(c, m, m.before, img(c, m.b_x, kTile, C), brows(m.b_up[0], P));
        for (size_t k = 0; k < m.up.size(); ++k) {
            const int64_t sd = m.up[k].side, Pk = sd * sd;
            conv_issue(c, m, m.up[k], img(c, m.b_up[k], sd, nf), brows(m.b_upc, Pk));
            RAD_ISSUE_N(c, m.shuffle[k], Pk, img(c, m.b_upc, sd, r * r * nf), RAD_NONE,
                        img(c, m.b_up[k + 1], sd * r, nf));
        }
        conv_issue(c, m, m.last, img(c, m.b_up.back(), So, nf), brows(m.b_rgb, Po));
    }
    RAD_ISSUE_N(c, m.op_cast, Po, brows(m.b_rgb, Po), brows(m.b_out, Po));
}

/* ================================================================== the probe */
static int probe(const RadModelMeta* meta, RadArchProbe* out) {
    if (!meta || !out) return RAD_E_INVAL;
    out->gen_rows = (int64_t)kTile * kTile;
    out->gen_filter = 1;
    return RAD_OK;
}

}  /* namespace dat */

RAD_ARCH_PROBE(dat)
RAD_ARCH_MULTI_INSTANCE()
RAD_ARCH_PLUGIN(dat, "dat", "", "0.1.0",
                "DAT, the Dual Aggregation Transformer (4xFaceUpSharpDAT, 4xRealWebPhoto_v4_dat2, "
                "4xNomos2_hq_dat2, ...): a picture upscaled in overlapping tiles; bf16")
