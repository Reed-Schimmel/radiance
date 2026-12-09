/* rad_block_vit_qwen25.h -- the Qwen2.5-VL windowed vision transformer block.
 *
 * Models HF `Qwen2_5_VisionTransformerPretrainedModel` (comfy/text_encoders/qwen_vl.py:166-488)
 * with checkpoint names matching Qwen2.5-VL-7B (`visual.*`, 390 BF16 weights, or `model.visual.*`
 * via prefix/alt mapping). All ViT weights, norms, and biases are tagged RAD_ACCESS_PER_REQUEST
 * (RAD_SHARD_NONE) because the vision tower runs per request on encoder passes.
 *
 * Geometry (Qwen2.5-VL-7B defaults; overridable from vision_config.* metadata):
 *   in_channels = 3, temporal_patch_size = 2, patch_size = 14 (patch_dim = 1176, bias-free Conv3d)
 *   hidden_size = 1280, num_heads = 16 (head_dim = 80), depth = 32
 *   intermediate_size = 3420 -> padded to 3424 along the 3420 axis via RAD_MAP_PAD (divisible by 8)
 *   spatial_merge_size = 2 (mm = 4), window_size = 112 (4x4 merge-block windows = 64 patches max)
 *   fullatt_block_indexes = {7, 15, 23, 31}, out_hidden_size = 3584, rms_norm_eps = 1e-6
 *   rope: 2-D axial (row, col), theta = 10000.0, head_dim = 80, rotary_dim = 80, sections = "20 20"
 */
#pragma once

#include <arch/rad_arch.h>
#include <arch/rad_dit_common.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace rad {
namespace arch {

struct VisionTowerQwen25 {
    bool active = false;

    /* Architecture dimensions */
    int64_t depth          = 32;
    int64_t width          = 1280;
    int64_t n_head         = 16;
    int64_t head_dim       = 80;
    int64_t n_ff           = 3420;
    int64_t n_ff_pad       = 3424;
    int64_t out_width      = 3584;
    int64_t patch_size     = 14;
    int64_t temporal_patch = 2;
    int64_t in_channels    = 3;
    int64_t patch_dim      = 1176;
    int64_t merge          = 2;
    int64_t window_size    = 112;
    int64_t win_merge      = 4;     /* window_size / (merge * patch_size) */
    int64_t P              = 0;     /* max_enc_patches */
    int64_t R              = 0;     /* P / (merge * merge) */
    double  rms_eps        = 1e-6;
    double  rope_theta     = 10000.0;

    /* Stem & Merger weights */
    rad_weight patch_w = 0;
    rad_weight mn_w = 0, mfc1_w = 0, mfc1_b = 0, mfc2_w = 0, mfc2_b = 0;

    struct Block {
        bool full_att = false;
        rad_weight norm1_w = 0, qkv_w = 0, qkv_b = 0, proj_w = 0, proj_b = 0;
        rad_weight norm2_w = 0, gate_w = 0, gate_b = 0, up_w = 0, up_b = 0, down_w = 0, down_b = 0;
        rad_op op_ln1 = 0, op_qkv = 0, op_rope = 0, op_att = 0, op_o = 0;
        rad_op op_ln2 = 0, op_g = 0, op_u = 0, op_act = 0, op_d = 0;
    };
    std::vector<Block> blocks;

    /* Activations (transients + output + PERSIST i32 staging) */
    rad_buf b_x0 = 0, b_x = 0, b_h = 0, b_qkv = 0, b_att = 0;
    rad_buf b_g = 0, b_u = 0, b_ff = 0, b_mf = 0, b_mout = 0, b_out = 0;
    rad_buf b_perm = 0, b_inv = 0, b_pos = 0, b_cuw = 0;

    /* Non-block ops */
    rad_op op_patch = 0, op_gather = 0;
    rad_op op_mln = 0, op_mfc1 = 0, op_mfc2 = 0, op_scatter = 0;

    static int64_t meta_i(const RadModelMeta* m, const char* k1, const char* k2, int64_t dflt) {
        if (!m) return dflt;
        if (const long long v1 = rad_meta_geti(m, k1, -1); v1 > 0) return v1;
        if (k2) { if (const long long v2 = rad_meta_geti(m, k2, -1); v2 > 0) return v2; }
        return dflt;
    }

    static double meta_f(const RadModelMeta* m, const char* k1, const char* k2, double dflt) {
        if (!m) return dflt;
        if (const double v1 = rad_meta_getf(m, k1, -1.0); v1 > 0.0) return v1;
        if (k2) { if (const double v2 = rad_meta_getf(m, k2, -1.0); v2 > 0.0) return v2; }
        return dflt;
    }

    static bool is_fullatt_layer(const RadModelMeta* m, int64_t layer) {
        if (m) {
            const char* s = rad_meta_gets(m, "vision_config.fullatt_block_indexes", nullptr);
            if (!s) s = rad_meta_gets(m, "fullatt_block_indexes", nullptr);
            if (s && *s) {
                for (const char* p = s; *p; ) {
                    while (*p && !std::isdigit((unsigned char)*p) && *p != '-') ++p;
                    if (!*p) break;
                    char* end = nullptr;
                    const long v = std::strtol(p, &end, 10);
                    if (end == p) break;
                    if (v == layer) return true;
                    p = end;
                }
                return false;
            }
        }
        return (layer % 8) == 7;
    }

    static int map_copy_prefixed(RadBuilder* b, Names& nm, const char* decl,
                                 const char* prefix, const char* rel) {
        if (std::strncmp(prefix, "model.", 6) == 0)
            return map_copy(b, decl, nm.ckpt("%s.%s", prefix, rel));
        return map_copy_alt(b, decl, nm.ckpt("%s.%s", prefix, rel),
                            nm.ckpt("model.%s.%s", prefix, rel));
    }

    static int map_pad_prefixed(RadBuilder* b, Names& nm, const char* decl,
                                const char* prefix, const char* rel, int dim, int64_t target) {
        if (std::strncmp(prefix, "model.", 6) == 0)
            return map_pad(b, decl, nm.ckpt("%s.%s", prefix, rel), dim, target);
        return map_pad_alt(b, decl, nm.ckpt("%s.%s", prefix, rel),
                           nm.ckpt("model.%s.%s", prefix, rel), dim, target);
    }

    int declare(RadBuilder* b, const RadModelMeta* m, const RadBuildCtx* ctx, Names& nm,
                bool gate_weights = false, const char* prefix = "visual") {
        active = false;
        if (!b || !ctx || ctx->max_enc_patches <= 0) return RAD_OK;

        depth          = meta_i(m, "vision_config.depth", "vit.depth", 32);
        width          = meta_i(m, "vision_config.hidden_size", "vit.hidden_size", 1280);
        n_head         = meta_i(m, "vision_config.num_heads", "vit.num_heads", 16);
        head_dim       = width / n_head;
        n_ff           = meta_i(m, "vision_config.intermediate_size", "vit.intermediate_size", 3420);
        n_ff_pad       = ((n_ff + 7) / 8) * 8;
        out_width      = meta_i(m, "vision_config.out_hidden_size", "vit.out_hidden_size", 3584);
        patch_size     = meta_i(m, "vision_config.patch_size", "vit.patch_size", 14);
        temporal_patch = meta_i(m, "vision_config.temporal_patch_size", "vit.temporal_patch_size", 2);
        in_channels    = meta_i(m, "vision_config.in_chans", "vision_config.in_channels", 3);
        patch_dim      = in_channels * temporal_patch * patch_size * patch_size;
        merge          = meta_i(m, "vision_config.spatial_merge_size", "vit.spatial_merge_size", 2);
        window_size    = meta_i(m, "vision_config.window_size", "vit.window_size", 112);

        const int64_t mm = merge * merge;
        if (depth <= 0 || width <= 0 || n_head <= 0 || (width % n_head) != 0 ||
            head_dim <= 0 || (head_dim % 4) != 0 || n_ff <= 0 || out_width <= 0 ||
            patch_size <= 0 || temporal_patch <= 0 || in_channels <= 0 || merge <= 0 ||
            window_size < merge * patch_size)
            return RAD_E_INVAL;
        win_merge = window_size / (merge * patch_size);
        if (win_merge <= 0) return RAD_E_INVAL;

        P = ctx->max_enc_patches;
        if (P < mm || (P % mm) != 0) return RAD_E_INVAL;
        R = P / mm;

        rms_eps    = meta_f(m, "vision_config.rms_norm_eps", "vit.rms_norm_eps", 1e-6);
        rope_theta = meta_f(m, "vision_config.rope_theta", "vit.rope_theta", 10000.0);

        const char* pfx = (prefix && *prefix) ? prefix : "visual";
        const char* patch_decl = nm.f("vit.patch_embed.proj.weight");
        RAD_ARCH_TRY(map_copy_prefixed(b, nm, patch_decl, pfx, "patch_embed.proj.weight"));
        if (gate_weights) {
            RadEncoding enc{};
            if (rad_weight_encoding(b, patch_decl, &enc, nullptr, nullptr) != RAD_OK) return RAD_OK;
        }

        const int acc = RAD_ACCESS_PER_REQUEST, shd = RAD_SHARD_NONE;
        const RadWeightGroup grp = grp_model();

        /* 1. Stem: patch_embed.proj.weight ([1280, 1176] bf16, bias=False) */
        patch_w = decl_w(b, patch_decl, RAD_BF16, { width, patch_dim }, acc, shd, grp);

        /* 2. Blocks */
        blocks.assign((size_t)depth, Block{});
        for (int64_t l = 0; l < depth; ++l) {
            Block& B = blocks[(size_t)l];
            B.full_att = is_fullatt_layer(m, l);
            int map_err = RAD_OK;
            auto map_w = [&](const char* suffix, int dim = -1, int64_t target = 0, int64_t orig = 0) {
                const char* d = nm.f("vit.blocks.%lld.%s", (long long)l, suffix);
                char rel[160];
                std::snprintf(rel, sizeof rel, "blocks.%lld.%s", (long long)l, suffix);
                if (map_err == RAD_OK) {
                    map_err = (dim >= 0 && target != orig)
                        ? map_pad_prefixed(b, nm, d, pfx, rel, dim, target)
                        : map_copy_prefixed(b, nm, d, pfx, rel);
                }
                return d;
            };
            B.norm1_w = decl_w(b, map_w("norm1.weight"),     RAD_BF16, { width },            acc, shd, grp);
            B.qkv_w   = decl_w(b, map_w("attn.qkv.weight"),  RAD_BF16, { 3 * width, width }, acc, shd, grp);
            B.qkv_b   = decl_w(b, map_w("attn.qkv.bias"),    RAD_BF16, { 3 * width },        acc, shd, grp);
            B.proj_w  = decl_w(b, map_w("attn.proj.weight"), RAD_BF16, { width, width },     acc, shd, grp);
            B.proj_b  = decl_w(b, map_w("attn.proj.bias"),   RAD_BF16, { width },            acc, shd, grp);
            B.norm2_w = decl_w(b, map_w("norm2.weight"),     RAD_BF16, { width },            acc, shd, grp);
            B.gate_w  = decl_w(b, map_w("mlp.gate_proj.weight", 0, n_ff_pad, n_ff), RAD_BF16, { n_ff_pad, width }, acc, shd, grp);
            B.gate_b  = decl_w(b, map_w("mlp.gate_proj.bias",   0, n_ff_pad, n_ff), RAD_BF16, { n_ff_pad },        acc, shd, grp);
            B.up_w    = decl_w(b, map_w("mlp.up_proj.weight",   0, n_ff_pad, n_ff), RAD_BF16, { n_ff_pad, width }, acc, shd, grp);
            B.up_b    = decl_w(b, map_w("mlp.up_proj.bias",     0, n_ff_pad, n_ff), RAD_BF16, { n_ff_pad },        acc, shd, grp);
            B.down_w  = decl_w(b, map_w("mlp.down_proj.weight", 1, n_ff_pad, n_ff), RAD_BF16, { width, n_ff_pad }, acc, shd, grp);
            B.down_b  = decl_w(b, map_w("mlp.down_proj.bias"),                      RAD_BF16, { width },           acc, shd, grp);
            RAD_ARCH_TRY(map_err);
        }

        /* 3. PatchMerger */
        int merger_err = RAD_OK;
        auto map_m = [&](const char* suffix) {
            const char* d = nm.f("vit.merger.%s", suffix);
            char rel[160];
            std::snprintf(rel, sizeof rel, "merger.%s", suffix);
            if (merger_err == RAD_OK) merger_err = map_copy_prefixed(b, nm, d, pfx, rel);
            return d;
        };
        const int64_t m_width = mm * width;
        mn_w   = decl_w(b, map_m("ln_q.weight"),  RAD_BF16, { width },              acc, shd, grp);
        mfc1_w = decl_w(b, map_m("mlp.0.weight"), RAD_BF16, { m_width, m_width },   acc, shd, grp);
        mfc1_b = decl_w(b, map_m("mlp.0.bias"),   RAD_BF16, { m_width },            acc, shd, grp);
        mfc2_w = decl_w(b, map_m("mlp.2.weight"), RAD_BF16, { out_width, m_width }, acc, shd, grp);
        mfc2_b = decl_w(b, map_m("mlp.2.bias"),   RAD_BF16, { out_width },          acc, shd, grp);
        RAD_ARCH_TRY(merger_err);

        /* 4. Buffers */
        b_x0   = decl_b(b, nm.f("v.x0"),   RAD_BF16, { P, width },     RAD_BUF_TRANSIENT);
        b_x    = decl_b(b, nm.f("v.x"),    RAD_BF16, { P, width },     RAD_BUF_TRANSIENT);
        b_h    = decl_b(b, nm.f("v.h"),    RAD_BF16, { P, width },     RAD_BUF_TRANSIENT);
        b_qkv  = decl_b(b, nm.f("v.qkv"),  RAD_BF16, { P, 3 * width }, RAD_BUF_TRANSIENT);
        b_att  = decl_b(b, nm.f("v.att"),  RAD_BF16, { P, width },     RAD_BUF_TRANSIENT);
        b_g    = decl_b(b, nm.f("v.g"),    RAD_BF16, { P, n_ff_pad },  RAD_BUF_TRANSIENT);
        b_u    = decl_b(b, nm.f("v.u"),    RAD_BF16, { P, n_ff_pad },  RAD_BUF_TRANSIENT);
        b_ff   = decl_b(b, nm.f("v.ff"),   RAD_BF16, { P, n_ff_pad },  RAD_BUF_TRANSIENT);
        b_mf   = decl_b(b, nm.f("v.mf"),   RAD_BF16, { R, m_width },   RAD_BUF_TRANSIENT);
        b_mout = decl_b(b, nm.f("v.mout"), RAD_BF16, { R, out_width }, RAD_BUF_TRANSIENT);
        const char* v_out_name = nm.f("v.out");
        b_out  = decl_b(b, v_out_name, RAD_BF16, { R, out_width },
                        probe_buf_wants(v_out_name) ? RAD_BUF_PERSIST : RAD_BUF_TRANSIENT);

        /* Host-staged index/position tables (must be PERSIST: uploaded before op_patch and read
         * through block 31 / final op_scatter). */
        b_perm = decl_b(b, nm.f("v.perm"), RAD_I32, { P },     RAD_BUF_PERSIST);
        b_inv  = decl_b(b, nm.f("v.inv"),  RAD_I32, { R },     RAD_BUF_PERSIST);
        b_pos  = decl_b(b, nm.f("v.pos"),  RAD_I32, { 2, P },  RAD_BUF_PERSIST);
        b_cuw  = decl_b(b, nm.f("v.cuw"),  RAD_I32, { R + 1 }, RAD_BUF_PERSIST);

        /* 5. Ops */
        auto gb = [&](int64_t rows, int64_t N, int64_t K, rad_weight w, rad_weight bias,
                      std::initializer_list<rad_buf> rds, rad_buf out, const char* act = "none") {
            return rw(b, RAD_OP(b, "gemm_nt_bias",
                                RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("N", N), RAD_INT("K", K),
                                           RAD_STR("dtype", "bf16"), RAD_STR("act", act)),
                                RAD_WEIGHTS(w, bias)),
                      rds, { out });
        };
        op_patch = rw(b, RAD_OP(b, "gemm_nt",
                                RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("N", width),
                                           RAD_INT("K", patch_dim), RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(patch_w)),
                      {}, { b_x0 });
        op_gather = rw(b, RAD_OP(b, "gather_rows",
                                 RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", width),
                                            RAD_STR("dtype", "bf16")),
                                 RAD_NOWEIGHTS),
                       { b_x0, b_perm }, { b_x });

        const int64_t half_hd = head_dim / 2, sec0 = half_hd / 2, sec1 = half_hd - sec0;
        const char* sections = nm.ckpt("%lld %lld", (long long)sec0, (long long)sec1);
        const int64_t win_max_seq = std::min(P, (win_merge * merge) * (win_merge * merge));

        for (int64_t l = 0; l < depth; ++l) {
            Block& B = blocks[(size_t)l];
            B.op_ln1  = dit_rmsnorm(b, P, width, rms_eps, B.norm1_w, b_x, b_h);
            B.op_qkv  = gb(P, 3 * width, width, B.qkv_w, B.qkv_b, { b_h }, b_qkv);
            B.op_rope = rw(b, RAD_OP(b, "rope",
                                     RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("head_dim", head_dim),
                                                RAD_INT("n_head", n_head), RAD_INT("n_head_kv", n_head),
                                                RAD_F64("theta", rope_theta), RAD_F64("scale", 1.0),
                                                RAD_STR("mode", "axial"), RAD_INT("rotary_dim", head_dim),
                                                RAD_STR("sections", sections)),
                                     RAD_NOWEIGHTS),
                           { b_qkv, b_pos }, { b_qkv });
            B.op_att  = B.full_att
                ? dit_attn_dense(b, "attn_dense", P, head_dim, 1, 0, { b_qkv }, b_att, P)
                : dit_attn_dense(b, "attn_dense", P, head_dim, 1, 0, { b_qkv, b_cuw }, b_att, win_max_seq);
            B.op_o    = gb(P, width, width, B.proj_w, B.proj_b, { b_att, b_x }, b_x);
            B.op_ln2  = dit_rmsnorm(b, P, width, rms_eps, B.norm2_w, b_x, b_h);
            B.op_g    = gb(P, n_ff_pad, width, B.gate_w, B.gate_b, { b_h }, b_g);
            B.op_u    = gb(P, n_ff_pad, width, B.up_w, B.up_b, { b_h }, b_u);
            B.op_act  = rw(b, RAD_OP(b, "act_mul",
                                     RAD_PARAMS(RAD_RANGE("M", 1, P), RAD_INT("n", n_ff_pad),
                                                RAD_STR("act", "silu"), RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           { b_g, b_u }, { b_ff });
            B.op_d    = gb(P, width, n_ff_pad, B.down_w, B.down_b, { b_ff, b_x }, b_x);
        }

        op_mln     = dit_rmsnorm(b, P, width, rms_eps, mn_w, b_x, b_h);
        op_mfc1    = gb(R, m_width, m_width, mfc1_w, mfc1_b, { b_h }, b_mf, "gelu");
        op_mfc2    = gb(R, out_width, m_width, mfc2_w, mfc2_b, { b_mf }, b_mout);
        op_scatter = rw(b, RAD_OP(b, "scatter_rows",
                                  RAD_PARAMS(RAD_RANGE("M", 1, R), RAD_INT("n", out_width),
                                             RAD_STR("dtype", "bf16")),
                                  RAD_NOWEIGHTS),
                        { b_mout, b_inv }, { b_out });

        if (!ctx->shape_probe) {
            RadEncoderDecl e{};
            e.name        = "vision";
            e.modalities  = RAD_MM_IMAGE | RAD_MM_VIDEO;
            e.patch_dim   = patch_dim;
            e.merge       = mm;
            e.max_patches = P;
            e.n_embd      = out_width;
            e.out         = b_out;
            RAD_ARCH_TRY(rad_declare_encoder(b, &e));
        }
        active = true;
        return RAD_OK;
    }

    void step(RadCtx* c, const RadBatch* batch) const {
        const int64_t mm = merge * merge;
        if (!active || !batch) {
            rad_step_fail(c, "qwen25 vit: encoder not active");
            return;
        }
        const int64_t Pn = batch->enc_n_patch, S = batch->enc_n_seg;
        if (Pn <= 0 || Pn > P || (Pn % mm) != 0 || S <= 0 ||
            !batch->enc_pixels || !batch->enc_cu || !batch->enc_seg_h || !batch->enc_seg_w) {
            rad_step_fail(c, "qwen25 vit: invalid encoder batch or missing enc_seg_h/enc_seg_w");
            return;
        }
        const int64_t Rn = Pn / mm;

        int64_t hw_sum = 0;
        for (int64_t s = 0; s < S; ++s) {
            const int32_t H = batch->enc_seg_h[s], W = batch->enc_seg_w[s];
            if (H <= 0 || W <= 0 || (H % merge) != 0 || (W % merge) != 0) {
                rad_step_fail(c, "qwen25 vit: segment grid must be positive and divisible by merge");
                return;
            }
            hw_sum += (int64_t)H * (int64_t)W;
        }

        std::vector<int32_t> host_cu((size_t)(S + 1), 0);
        if (hw_sum == Pn) {
            for (int64_t s = 0; s < S; ++s)
                host_cu[(size_t)(s + 1)] = host_cu[(size_t)s] +
                    (int32_t)((int64_t)batch->enc_seg_h[s] * (int64_t)batch->enc_seg_w[s]);
        } else if (S == 1 && (Pn % hw_sum) == 0) {
            host_cu[1] = (int32_t)Pn;
        } else {
            if (rad_memcpy_async(host_cu.data(), batch->enc_cu, (S + 1) * (int64_t)sizeof(int32_t),
                                 rad_stream(c)) < 0) {
                rad_step_fail(c, "qwen25 vit: failed to copy enc_cu");
                return;
            }
            rad_stream_sync(rad_stream(c));
        }

        std::vector<int32_t> perm_patch, win_mg_order, row_pos, col_pos, win_cu;
        perm_patch.reserve((size_t)Pn);
        win_mg_order.reserve((size_t)Rn);
        row_pos.reserve((size_t)Pn);
        col_pos.reserve((size_t)Pn);
        win_cu.push_back(0);

        int64_t cur_patch_off = 0, total_mg = 0;
        if (host_cu[0] != 0 || host_cu[(size_t)S] != Pn) {
            rad_step_fail(c, "qwen25 vit: enc_cu endpoints do not cover [0, Pn]");
            return;
        }
        for (int64_t s = 0; s < S; ++s) {
            const int64_t H = batch->enc_seg_h[s], W = batch->enc_seg_w[s];
            const int64_t H_m = H / merge, W_m = W / merge;
            const int64_t seg0 = host_cu[(size_t)s], seg1 = host_cu[(size_t)(s + 1)];
            const int64_t seg_p = seg1 - seg0;
            if (seg0 != cur_patch_off || seg1 > Pn || seg_p <= 0 || (seg_p % (H * W)) != 0) {
                rad_step_fail(c, "qwen25 vit: segment patch count mismatch with grid");
                return;
            }
            const int64_t t_grid = seg_p / (H * W);
            const int64_t n_wh = (H_m + win_merge - 1) / win_merge;
            const int64_t n_ww = (W_m + win_merge - 1) / win_merge;

            for (int64_t t = 0; t < t_grid; ++t) {
                const int64_t patch_t_base = seg0 + t * (H * W), mg_base = total_mg;
                for (int64_t wh = 0; wh < n_wh; ++wh) {
                    const int64_t bh0 = wh * win_merge, bh1 = std::min(bh0 + win_merge, H_m);
                    for (int64_t ww = 0; ww < n_ww; ++ww) {
                        const int64_t bw0 = ww * win_merge, bw1 = std::min(bw0 + win_merge, W_m);
                        const int64_t w_patches = (bh1 - bh0) * (bw1 - bw0) * mm;
                        if (w_patches <= 0) continue;
                        cur_patch_off += w_patches;
                        win_cu.push_back((int32_t)cur_patch_off);
                        for (int64_t bh = bh0; bh < bh1; ++bh) {
                            for (int64_t bw = bw0; bw < bw1; ++bw) {
                                win_mg_order.push_back((int32_t)(mg_base + bh * W_m + bw));
                                for (int64_t ih = 0; ih < merge; ++ih) {
                                    for (int64_t iw = 0; iw < merge; ++iw) {
                                        perm_patch.push_back((int32_t)(patch_t_base + (bh * W_m + bw) * mm + (ih * merge + iw)));
                                        row_pos.push_back((int32_t)(bh * merge + ih));
                                        col_pos.push_back((int32_t)(bw * merge + iw));
                                    }
                                }
                            }
                        }
                    }
                }
                total_mg += H_m * W_m;
            }
        }
        if ((int64_t)perm_patch.size() != Pn || (int64_t)win_mg_order.size() != Rn ||
            (int64_t)win_cu.size() > R + 1) {
            rad_step_fail(c, "qwen25 vit: window index construction mismatch");
            return;
        }

        std::vector<int32_t> perm_rc;
        perm_rc.reserve((size_t)(2 * Pn));
        perm_rc.insert(perm_rc.end(), row_pos.begin(), row_pos.end());
        perm_rc.insert(perm_rc.end(), col_pos.begin(), col_pos.end());

        void* p_perm = rad_buf_ptr(c, b_perm);
        void* p_inv  = rad_buf_ptr(c, b_inv);
        void* p_pos  = rad_buf_ptr(c, b_pos);
        void* p_cuw  = rad_buf_ptr(c, b_cuw);
        if (!p_perm || !p_inv || !p_pos || !p_cuw) {
            rad_step_fail(c, "qwen25 vit: null staging buffer pointer");
            return;
        }
        RadStream s = rad_stream(c);
        if (rad_memcpy_async(p_perm, perm_patch.data(), Pn * (int64_t)sizeof(int32_t), s) < 0 ||
            rad_memcpy_async(p_inv, win_mg_order.data(), Rn * (int64_t)sizeof(int32_t), s) < 0 ||
            rad_memcpy_async(p_pos, perm_rc.data(), 2 * Pn * (int64_t)sizeof(int32_t), s) < 0 ||
            rad_memcpy_async(p_cuw, win_cu.data(), (int64_t)win_cu.size() * (int64_t)sizeof(int32_t), s) < 0) {
            (void)rad_stream_sync(s);
            rad_step_fail(c, "qwen25 vit: failed to upload windowing tables");
            return;
        }
        rad_stream_sync(s);

        const int64_t n_win = (int64_t)win_cu.size() - 1;
        const RadOperand pix   = praw2(batch->enc_pixels, RAD_BF16, Pn, patch_dim);
        const RadOperand cu    = praw(batch->enc_cu, RAD_I32, S + 1);
        const RadOperand cuw   = brows(b_cuw, n_win + 1);
        const RadOperand pos_t = praw2(p_pos, RAD_I32, 2, Pn);

        RAD_ISSUE_N(c, op_patch, Pn, pix, RAD_W(patch_w), brows(b_x0, Pn));
        RAD_ISSUE_N(c, op_gather, Pn, brows(b_x0, Pn), brows(b_perm, Pn), brows(b_x, Pn));

        for (const Block& B : blocks) {
            RAD_ISSUE_N(c, B.op_ln1, Pn, brows(b_x, Pn), RAD_W(B.norm1_w), brows(b_h, Pn));
            RAD_ISSUE_N(c, B.op_qkv, Pn, brows(b_h, Pn), RAD_W(B.qkv_w), RAD_W(B.qkv_b),
                        RAD_NONE, brows(b_qkv, Pn));
            RAD_ISSUE_N(c, B.op_rope, Pn, brows(b_qkv, Pn), pos_t);
            RAD_ISSUE_N(c, B.op_att, Pn,
                        bcol(b_qkv, 0, width, Pn), bcol(b_qkv, width, width, Pn),
                        bcol(b_qkv, 2 * width, width, Pn),
                        B.full_att ? cu : cuw, brows(b_att, Pn));
            RAD_ISSUE_N(c, B.op_o, Pn, brows(b_att, Pn), RAD_W(B.proj_w), RAD_W(B.proj_b),
                        brows(b_x, Pn), brows(b_x, Pn));
            RAD_ISSUE_N(c, B.op_ln2, Pn, brows(b_x, Pn), RAD_W(B.norm2_w), brows(b_h, Pn));
            RAD_ISSUE_N(c, B.op_g, Pn, brows(b_h, Pn), RAD_W(B.gate_w), RAD_W(B.gate_b),
                        RAD_NONE, brows(b_g, Pn));
            RAD_ISSUE_N(c, B.op_u, Pn, brows(b_h, Pn), RAD_W(B.up_w), RAD_W(B.up_b),
                        RAD_NONE, brows(b_u, Pn));
            RAD_ISSUE_N(c, B.op_act, Pn, brows(b_g, Pn), brows(b_u, Pn), brows(b_ff, Pn));
            RAD_ISSUE_N(c, B.op_d, Pn, brows(b_ff, Pn), RAD_W(B.down_w), RAD_W(B.down_b),
                        brows(b_x, Pn), brows(b_x, Pn));
        }

        const int64_t m_width = mm * width;
        void* p_h = rad_buf_ptr(c, b_h);
        if (!p_h) {
            rad_step_fail(c, "qwen25 vit: null merger activation pointer");
            return;
        }
        const RadOperand m_in = praw2(p_h, RAD_BF16, Rn, m_width);
        RAD_ISSUE_N(c, op_mln,  Pn, brows(b_x, Pn), RAD_W(mn_w), brows(b_h, Pn));
        RAD_ISSUE_N(c, op_mfc1, Rn, m_in, RAD_W(mfc1_w), RAD_W(mfc1_b), RAD_NONE, brows(b_mf, Rn));
        RAD_ISSUE_N(c, op_mfc2, Rn, brows(b_mf, Rn), RAD_W(mfc2_w), RAD_W(mfc2_b),
                    RAD_NONE, brows(b_mout, Rn));
        RAD_ISSUE_N(c, op_scatter, Rn, brows(b_mout, Rn), brows(b_inv, Rn), brows(b_out, Rn));
    }
};

} // namespace arch
} // namespace rad
