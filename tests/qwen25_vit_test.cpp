/* qwen25_vit_test.cpp -- declare, liveness/CHECK_LINT, windowing, and RAD_MAP_PAD tests
 * for VisionTowerQwen25 (arch/common/rad_block_vit_qwen25.h). */
#include "arch_fakes.h"
#include "../arch/qwenimageeditplus/rad_block_vit_qwen25.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace {

const RecParam* find_param(const RecOp& o, const char* k) {
    for (const auto& p : o.p) {
        if (p.key == k) return &p;
    }
    return nullptr;
}

std::vector<int32_t> unpack_i32(const std::vector<uint8_t>& bytes) {
    std::vector<int32_t> out(bytes.size() / sizeof(int32_t));
    if (!bytes.empty()) std::memcpy(out.data(), bytes.data(), bytes.size());
    return out;
}

RadBuildCtx make_ctx(int64_t max_enc_patches) {
    RadBuildCtx c{};
    c.rank = 0;
    c.world_size = 1;
    c.max_tok = 512;
    c.max_seqs = 8;
    c.max_ctx = 4096;
    c.max_enc_patches = max_enc_patches;
    c.scope = "";
    return c;
}

RadModelMeta make_meta() {
    RadModelMeta m{};
    m.arch_id = "qwen_image_edit";
    m.name = "qwen25_vl_vit";
    m.rms_eps = 1e-6f;
    return m;
}

} // namespace

TEST(qwen25_vit_declares_390_weights_pad_per_request_and_rope_axial) {
    RadBuilder b;
    RadModelMeta m = make_meta();
    RadBuildCtx ctx = make_ctx(2048);
    rad::arch::Names nm(ctx.scope);
    rad::arch::VisionTowerQwen25 vt;

    CHECK_EQ(vt.declare(&b, &m, &ctx, nm), RAD_OK);
    CHECK(vt.active);

    /* 1 patch_embed + 32 * 12 block weights + 5 merger weights = 390 */
    CHECK_EQ(b.weights.size(), (size_t)390);
    CHECK_EQ(b.maps.size(), (size_t)390);

    for (const RecWeight& w : b.weights) {
        CHECK_EQ(w.d.access, RAD_ACCESS_PER_REQUEST);
        CHECK_EQ(w.d.shard, RAD_SHARD_NONE);
        CHECK_EQ(w.d.dtype, RAD_BF16);
        CHECK(w.name.find("pos_embed") == std::string::npos);
        CHECK(w.name.find("patch_embed.proj.bias") == std::string::npos);
        CHECK(w.name.find("norm1.bias") == std::string::npos);
        CHECK(w.name.find("norm2.bias") == std::string::npos);
        CHECK(w.name.find("ln_q.bias") == std::string::npos);
    }

    int pad_dim0 = 0, pad_dim1 = 0, alt_maps = 0;
    for (const RecMap& mp : b.maps) {
        if (mp.mode == RAD_MAP_PAD) {
            CHECK_EQ(mp.src.size(), (size_t)2);
            CHECK(mp.src[0].rfind("visual.", 0) == 0);
            CHECK(mp.src[1].rfind("model.visual.", 0) == 0);
            CHECK_EQ(mp.src_rows[0], 3424);
            if (mp.concat_dim == 0) ++pad_dim0;
            else if (mp.concat_dim == 1) ++pad_dim1;
            else CHECK(false);
        } else {
            CHECK_EQ(mp.mode, RAD_MAP_COPY);
            CHECK_EQ(mp.src.size(), (size_t)2);
            CHECK(mp.src[0].rfind("visual.", 0) == 0);
            CHECK(mp.src[1].rfind("model.visual.", 0) == 0);
            ++alt_maps;
        }
    }
    /* Per block: gate_proj.{weight,bias}, up_proj.{weight,bias} pad dim 0 (4 * 32 = 128);
     * down_proj.weight pads dim 1 (1 * 32 = 32). */
    CHECK_EQ(pad_dim0, 128);
    CHECK_EQ(pad_dim1, 32);
    CHECK_EQ(alt_maps, 390 - 160);

    CHECK_EQ(b.encoder_name, std::string("vision"));
    CHECK_EQ(b.encoder.patch_dim, 1176);
    CHECK_EQ(b.encoder.merge, 4);
    CHECK_EQ(b.encoder.max_patches, 2048);
    CHECK_EQ(b.encoder.n_embd, 3584);

    /* Persistent i32 staging buffers */
    auto is_persist_i32 = [&](rad_buf h) {
        CHECK(h >= 1 && h <= b.bufs.size());
        CHECK_EQ(b.bufs[h - 1].d.kind, RAD_BUF_PERSIST);
        CHECK_EQ(b.bufs[h - 1].d.dtype, RAD_I32);
    };
    is_persist_i32(vt.b_perm);
    is_persist_i32(vt.b_inv);
    is_persist_i32(vt.b_pos);
    is_persist_i32(vt.b_cuw);

    /* Op counts: 2 stem + 32 * 10 blocks + 4 merger = 326 */
    CHECK_EQ(b.ops.size(), (size_t)326);
    CHECK_EQ(b.ops[0].op, std::string("gemm_nt"));
    CHECK_EQ(find_param(b.ops[0], "K")->ival, 1176);
    CHECK_EQ(find_param(b.ops[0], "N")->ival, 1280);
    CHECK_EQ(b.ops[1].op, std::string("gather_rows"));

    int n_rope = 0, n_att = 0;
    for (const RecOp& o : b.ops) {
        if (o.op == "rope") {
            ++n_rope;
            CHECK_EQ(find_param(o, "mode")->sval, std::string("axial"));
            CHECK_EQ(find_param(o, "head_dim")->ival, 80);
            CHECK_EQ(find_param(o, "rotary_dim")->ival, 80);
            CHECK_EQ(find_param(o, "n_head")->ival, 16);
            CHECK_EQ(find_param(o, "n_head_kv")->ival, 16);
            CHECK_EQ(find_param(o, "sections")->sval, std::string("20 20"));
        } else if (o.op == "attn_dense") {
            ++n_att;
            CHECK_EQ(find_param(o, "head_dim")->ival, 80);
            CHECK_EQ(find_param(o, "gqa")->ival, 1);
            CHECK_EQ(find_param(o, "causal")->ival, 0);
        }
    }
    CHECK_EQ(n_rope, 32);
    CHECK_EQ(n_att, 32);
    CHECK_EQ(b.ops.back().op, std::string("scatter_rows"));
}

TEST(qwen25_vit_gate_weights_skips_when_absent_and_step_fails_on_null_grids) {
    {
        RadBuilder b;
        RadModelMeta m = make_meta();
        RadBuildCtx ctx = make_ctx(1024);
        rad::arch::Names nm(ctx.scope);
        rad::arch::VisionTowerQwen25 vt;
        CHECK_EQ(vt.declare(&b, &m, &ctx, nm, true), RAD_OK);
        CHECK(!vt.active);
        CHECK_EQ(b.weights.size(), (size_t)0);
        CHECK(b.encoder_name.empty());
    }

    RadBuilder b;
    RadModelMeta m = make_meta();
    RadBuildCtx ctx = make_ctx(1024);
    rad::arch::Names nm(ctx.scope);
    rad::arch::VisionTowerQwen25 vt;
    CHECK_EQ(vt.declare(&b, &m, &ctx, nm), RAD_OK);

    std::vector<uint16_t> pix(64 * 1176, 0);
    std::vector<int32_t> cu = { 0, 64 };
    RadBatch batch{};
    batch.enc_n_patch = 64;
    batch.enc_n_seg = 1;
    batch.enc_pixels = pix.data();
    batch.enc_cu = cu.data();
    batch.enc_seg_h = nullptr;
    batch.enc_seg_w = nullptr;

    RadCtx c(&b, &batch);
    c.capture_copies = true;
    vt.step(&c, &batch);
    CHECK(!c.step_fail.empty());
    CHECK_EQ(c.issues.size(), (size_t)0);
}

TEST(qwen25_vit_multi_image_non_square_step_lint_and_windowing_payloads) {
    /* Image 0: 336x448 -> 24x32 patches (768 patches, 12x16 merge grid, 3x4=12 windows of 64).
     * Image 1: 280x392 -> 20x28 patches (560 patches, 10x14 merge grid, 3x4=12 non-empty windows
     *          with edge remainders: [4,4,2] x [4,4,4,2]). Total Pn=1328, S=2, Rn=332. */
    RadBuilder b;
    RadModelMeta m = make_meta();
    RadBuildCtx ctx = make_ctx(2048);
    rad::arch::Names nm(ctx.scope);
    rad::arch::VisionTowerQwen25 vt;
    CHECK_EQ(vt.declare(&b, &m, &ctx, nm), RAD_OK);

    std::vector<uint16_t> pix((size_t)1328 * 1176, 0);
    std::vector<int32_t> cu = { 0, 768, 1328 };
    std::vector<int32_t> seg_h = { 24, 20 };
    std::vector<int32_t> seg_w = { 32, 28 };

    RadBatch batch{};
    batch.enc_n_patch = 1328;
    batch.enc_n_seg = 2;
    batch.enc_pixels = pix.data();
    batch.enc_cu = cu.data();
    batch.enc_seg_h = seg_h.data();
    batch.enc_seg_w = seg_w.data();

    RadCtx c(&b, &batch);
    c.capture_copies = true;
    vt.step(&c, &batch);
    CHECK(c.step_fail.empty());
    CHECK_LINT(b, &c);

    CHECK_EQ(c.issues.size(), (size_t)326);

    /* Verify attn_dense cu_seqlens: blocks 7, 15, 23, 31 use raw enc_cu (S+1=3);
     * the other 28 window blocks use b_cuw (25 entries = 24 windows + 1). */
    int seen_full = 0, seen_win = 0;
    for (int l = 0; l < 32; ++l) {
        const rad_op att_op = vt.blocks[(size_t)l].op_att;
        const RecIssue* found = nullptr;
        for (const RecIssue& is : c.issues) {
            if (is.op == att_op) { found = &is; break; }
        }
        CHECK(found != nullptr);
        CHECK_EQ(found->opd.size(), (size_t)5);
        const RadOperand& cu_opd = found->opd[3];
        if (l == 7 || l == 15 || l == 23 || l == 31) {
            ++seen_full;
            CHECK_EQ(cu_opd.kind, (uint8_t)RAD_OPK_RAW);
            CHECK_EQ(cu_opd.handle, (uint32_t)0);
            CHECK_EQ(cu_opd.raw, (const void*)cu.data());
            CHECK_EQ(cu_opd.rows, 3);
        } else {
            ++seen_win;
            CHECK_EQ(cu_opd.kind, (uint8_t)RAD_OPK_BUF);
            CHECK_EQ(cu_opd.handle, vt.b_cuw);
            CHECK_EQ(cu_opd.rows, 25);
        }
    }
    CHECK_EQ(seen_full, 4);
    CHECK_EQ(seen_win, 28);

    /* Verify uploaded staging payloads */
    std::vector<int32_t> perm, inv, pos, cuw;
    for (const auto& cd : c.copy_data) {
        if (cd.buf == vt.b_perm) perm = unpack_i32(cd.data);
        else if (cd.buf == vt.b_inv) inv = unpack_i32(cd.data);
        else if (cd.buf == vt.b_pos) pos = unpack_i32(cd.data);
        else if (cd.buf == vt.b_cuw) cuw = unpack_i32(cd.data);
    }
    CHECK_EQ(perm.size(), (size_t)1328);
    CHECK_EQ(inv.size(), (size_t)332);
    CHECK_EQ(pos.size(), (size_t)2656);
    CHECK_EQ(cuw.size(), (size_t)25);

    const std::vector<int32_t> expected_cuw = {
        0, 64, 128, 192, 256, 320, 384, 448, 512, 576, 640, 704, 768,
        832, 896, 960, 992, 1056, 1120, 1184, 1216, 1248, 1280, 1312, 1328
    };
    CHECK(cuw == expected_cuw);

    /* perm is a bijection over 0..1327; inv is a bijection over 0..331 */
    {
        std::vector<int32_t> p_sorted = perm, i_sorted = inv;
        std::sort(p_sorted.begin(), p_sorted.end());
        std::sort(i_sorted.begin(), i_sorted.end());
        for (int32_t i = 0; i < 1328; ++i) CHECK_EQ(p_sorted[(size_t)i], i);
        for (int32_t i = 0; i < 332; ++i) CHECK_EQ(i_sorted[(size_t)i], i);
    }

    /* Spot-check window 0 (img 0 bh=0..3, bw=0..3) and window 1 (img 0 bh=0..3, bw=4..7):
     * Image 0 W_m = 16, so merge block (bh=0, bw=4) has orig_mg = 4 and patch0 = 16.
     * Window 0 has 16 merge blocks = 64 patches, so window 1 starts at win_mg=16, win_patch=64.
     * At win_patch=64 (bh=0, bw=4, ih=0, iw=0): row = 0, col = 8. */
    CHECK_EQ(inv[0], 0);
    CHECK_EQ(perm[0], 0);
    CHECK_EQ(pos[0], 0);
    CHECK_EQ(pos[1328], 0);

    CHECK_EQ(inv[16], 4);
    CHECK_EQ(perm[64], 16);
    CHECK_EQ(pos[64], 0);
    CHECK_EQ(pos[1328 + 64], 8);

    /* Image 1 starts at win_mg=192, win_patch=768. First merge block is (bh=0, bw=0) of img 1:
     * orig_mg = 192, orig_patch = 768, row = 0, col = 0. */
    CHECK_EQ(inv[192], 192);
    CHECK_EQ(perm[768], 768);
    CHECK_EQ(pos[768], 0);
    CHECK_EQ(pos[1328 + 768], 0);

    /* Last window of img 1 (bh=8..9, bw=12..13, 2x2 merge blocks = 16 patches, starting at
     * win_patch=1312): img 1 W_m=14, last merge block (bh=9, bw=13) has orig_mg = 192 + 9*14 + 13 = 331,
     * and its bottom-right patch (ih=1, iw=1) is at row=19, col=27, orig_patch=1327. */
    CHECK_EQ(inv[331], 331);
    CHECK_EQ(perm[1327], 1327);
    CHECK_EQ(pos[1327], 19);
    CHECK_EQ(pos[1328 + 1327], 27);
}

TEST(qwen25_vit_model_prefix_padded_weights_map_cleanly) {
    /* Default prefix ("visual"): every padded MLP weight carries both visual.blocks.* and
     * model.visual.blocks.* fallback sources. */
    {
        RadBuilder b;
        RadModelMeta m = make_meta();
        RadBuildCtx ctx = make_ctx(256);
        rad::arch::Names nm(ctx.scope);
        rad::arch::VisionTowerQwen25 vt;
        CHECK_EQ(vt.declare(&b, &m, &ctx, nm, false, "visual"), RAD_OK);
        int pad_count = 0;
        for (const RecMap& mp : b.maps) {
            if (mp.mode != RAD_MAP_PAD) continue;
            ++pad_count;
            REQUIRE_EQ(mp.src.size(), (size_t)2);
            CHECK(mp.src[0].rfind("visual.blocks.", 0) == 0);
            CHECK(mp.src[1].rfind("model.visual.blocks.", 0) == 0);
            CHECK_EQ(mp.src[1], std::string("model.") + mp.src[0]);
            CHECK_EQ(mp.src_rows[0], 3424);
        }
        CHECK_EQ(pad_count, 32 * 5);
    }

    /* Explicit "model.visual" prefix: single direct model.visual.blocks.* source, no double prefix. */
    {
        RadBuilder b;
        RadModelMeta m = make_meta();
        RadBuildCtx ctx = make_ctx(256);
        rad::arch::Names nm(ctx.scope);
        rad::arch::VisionTowerQwen25 vt;
        CHECK_EQ(vt.declare(&b, &m, &ctx, nm, false, "model.visual"), RAD_OK);
        int pad_count = 0;
        for (const RecMap& mp : b.maps) {
            if (mp.mode != RAD_MAP_PAD) continue;
            ++pad_count;
            REQUIRE_EQ(mp.src.size(), (size_t)1);
            CHECK(mp.src[0].rfind("model.visual.blocks.", 0) == 0);
            CHECK(mp.src[0].find("model.model.") == std::string::npos);
            CHECK_EQ(mp.src_rows[0], 3424);
        }
        CHECK_EQ(pad_count, 32 * 5);
    }
}

RAD_TEST_MAIN()
