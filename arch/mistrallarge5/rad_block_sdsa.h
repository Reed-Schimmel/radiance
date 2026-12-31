/* rad_block_sdsa.h -- NemoChonk-Nano's sparse attention mixer (the `*` sublayers 5, 12, 21, 30, 39,
 * 48, 57, 64): a DSA lightning indexer that picks 2048 tokens per query row, and multi-query
 * attention over them with distinct K and V and no positions.
 *
 *   in (attention_norm output, bf16 plane + the trunk's codes)
 *     -> q|k|v LinearQ [16 x 256 | 256 | 256]          -> kv_store | kv_store_fp8ds (core cache)
 *     -> layernorm (q_input_norm, eps 1e-6) -> quant -> wq_b LinearQ [4 x 128]
 *        -> dsa_quant (per token, head)                                      indexer query
 *     -> wk|weights_proj bf16 LinearQ [128 | 4]
 *        -> dsa_index_store (fused k_norm eps 1e-6, pow2 FP8 quant, scatter, optional f32 gate)
 *     -> dsa_token_score (heads 4, window 0) -> dsa_token_select (top 2048, window 0)
 *     -> mqa_attn_sparse (16 q heads, one K/V head of 256, scale 1/16) -> quant -> wo LinearQ
 *     -> [all_reduce]
 *
 * The math is the MistralLarge5 architecture specification (§ numbers below). Every reference choice this block
 * depends on:
 *
 *   - No RoPE anywhere: the core and the indexer are NoPE (§3; radiance_map gap 7). Position
 *     reaches the layer only through causality, which the selection carries: a row scores keys
 *     0..pos inclusive (dsa_token_score at window 0) and takes the top 2048 (dsa_token_select at
 *     window 0), so below 2049 keys every causal key is selected and the layer is dense causal
 *     attention (§4.4).
 *   - The indexer (§4.1): q from LayerNorm(x; q_input_norm) through wq_b; k and the 4 head weights
 *     from x itself (NOT the normed q input) through the merged [wk; weights_proj], both bf16
 *     (no qscale), k then LayerNorm(k_norm) in f32 rounded to bf16. The head weights are the
 *     bf16 GEMM output cast to f32 (§4.1 "w is BF16-rounded before use").
 *   - FP8 q and k at power-of-two scales with a zero amax floor (§4.2): dsa_quant, not dsa_query
 *     (which applies a Hadamard and floors at 1e-4).
 *   - The score Σ_h w_h q_scale / sqrt(4 * 128) relu(q_fp8 · k_fp8 k_scale) is dsa_token_score's
 *     at heads 4: its built-in 1/sqrt(heads * n) is exactly the reference's 128^-0.5 * 4^-0.5
 *     (§4.2-4.3).
 *   - Every `*` layer runs its own indexer (`sharing` full on exactly these layers; §1). Nothing is
 *     shared between layers except the scratch buffers of the Wire.
 *   - The core cache is written before the attention reads it, the row's own token included
 *     (§3); likewise the indexer key before scoring (§6).
 *   - KV cache: bf16 [K | V] rows (kv_store at one KV head, 1 KiB a token), or the reference's
 *     528-byte FP8 row (§5.1; Config::fp8_kv), which is what the model is served with in vLLM:
 *     an fp8 cache attends to K and V rounded to E4M3 at a power-of-two scale per 128.
 *
 * Tensor parallel: the 16 query heads split over the ranks (16 % world == 0); the one K/V head and
 * the whole indexer are replicated on every rank, as the reference does (§3, §8), with both caches
 * replicated groups by default. Nano can instead store logical index token 4j+r on rank r.
 * Each rank returns its exact top 2048, then a second selection restores global token order.
 * wo is column-sharded and its output all-reduced unless the caller takes the
 * reduction (Config::reduce_out). Attention-zero ranks (Geom::attn_world < world) are refused.
 *
 * Not reproduced (UNRESOLVED or owned elsewhere):
 *   - The reference's MXFP8 trunk numerics (`qscale_weight`: wq/wk/wv/wo/wq_b re-quantised per
 *     1x32 at load, §2.1): these LinearQs read whatever the container stores. The checkpoint's
 *     weights are bf16 beside the scales (radiance_map §3.3), so a container that keeps them bf16
 *     runs the bf16 weights the scales were computed from.
 *   - The Triton kernel's 64-key online-softmax tiles: mqa_attn_sparse rounds p to bf16 against
 *     the row's global maximum (§7's stated reference form).
 *   - Top-k ties (§9): dsa_token_select keeps the lower token at an exact tie.
 */
#ifndef RAD_BLOCK_NEMOCHONK_SDSA_H
#define RAD_BLOCK_NEMOCHONK_SDSA_H

#include <arch/rad_arch.h>
#include <arch/rad_linear.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace rad {
namespace arch {

struct Sdsa {
    static constexpr int64_t kEmbd     = 3072;
    static constexpr int64_t kHeads    = 16;
    static constexpr int64_t kHeadDim  = 256;              /* q, k and v (v_head_dim == head_dim) */
    static constexpr int64_t kQDim     = kHeads * kHeadDim; /* 4096 */
    static constexpr int64_t kIdxHeads = 4;
    /* Flash 422B geometry (tests/mistrallarge5_test.cpp: n_embd 5632, n_head 32,
     * dsa.n_heads 8). The distributed guards accept Nano or Flash (see
     * distributed_default); the striped index shard remains Nano-only. */
    static constexpr int64_t kEmbdFlash     = 5632;
    static constexpr int64_t kHeadsFlash    = 32;
    static constexpr int64_t kIdxHeadsFlash = 8;
    static constexpr int64_t kIdxDim   = 128;
    static constexpr int64_t kIdxKW    = kIdxDim + kIdxHeads; /* merged [wk; weights_proj] rows */
    static constexpr int64_t kTopk     = 2048;
    /* Both caches page at 16 tokens on the resident path. The selection is token-granular and the
     * attention reads slots, so the page only sizes the block tables. On the streamed BF16/FP8-DS
     * path the core pages at ONE token instead (kCoreBlockStream): a selected token's block IS its
     * slot, so the token-granular dsa_token_select output matches the block-granular kv_resolve's
     * ids (the same reason ERNIE pages its latent at 1, rad_block_ernie_dsa.h). The dense-read
     * indexer keeps 16-token pages and stays resident either way. */
    static constexpr int64_t kKvBlock  = 16;
    static constexpr int64_t kCoreBlockStream = 1;
    static constexpr int64_t kIdxBytes = kIdxDim + 4;      /* 128 E4M3 + one f32 scale (§5.2) */
    static constexpr int64_t kFp8Row   = 2 * kHeadDim + 4 * (2 * kHeadDim / 128); /* 528 (§5.1) */
    static constexpr double  kScale    = 0.0625;           /* head_dim ** -0.5 (§3) */
    static constexpr double  kIdxEps   = 1e-6;             /* indexer_norm_eps, both LayerNorms */
    /* The score plane's budget: 256 MiB gives 64 rows at 1M context. Runtime slices are capped at
     * kScoreL3Bytes (aligned to kScoreSliceAlign rows) so the active score buffer and FP8 index K
     * cache stay resident in L3 between scoring and selection while keeping prefill above the
     * split-select threshold M <= 32. */
    static constexpr int64_t kScoreMaxBytes   = 256LL << 20;
    static constexpr int64_t kScoreL3Bytes    = 64LL << 20;
    static constexpr int64_t kScoreSliceAlign = 64;

    struct Config {
        /* The 528-byte FP8 core row (§5.1) instead of bf16 [K | V]. */
        bool fp8_kv = false;
        /* Rotated low-bit core KV row (abi/rad_kv_i4r.h): 6 for RAD_I6R (388 B), 4 for RAD_I4R
         * (260 B), 0 for bf16 or fp8_kv. Mutually exclusive with fp8_kv. */
        int kv_bits = 0;
        /* Issue the all-reduce of wo's output here (world > 1). Off when the caller folds the
         * reduction into its residual update. */
        bool reduce_out = true;
        /* Declare multi-sequence history pruning ops (iota, sub_i32, gather_rows) so a history
         * pass with one proposal row per sequence runs scoring, selection, attention and wo on S
         * rows instead of T. Used by the MTP head's SDSA layer when max_seqs > 1. */
        bool prune_history = false;
        /* Indexer head count (dsa.n_heads: 4 on Nano, 8 on Flash). */
        int64_t idx_heads = kIdxHeads;
        /* Allow KV streaming on this group when g.kv_resident > 0; false keeps an unstreamed
         * BF16 MTP sibling on 16-token pages while a compressed trunk group streams at 1-token
         * pages. */
        bool stream_ok = true;
    };

    /* TP4 row-sharded DSA score+select (opt-out: RADIANCE_DSA_ROW_SHARD=0; threshold tunable
     * via RADIANCE_DSA_ROW_SHARD_MIN, default 8). Below the threshold the all_gather latency
     * exceeds the saved scoring work, so T == 1..7 stays unsharded. Runs are multiples of 4 rows
     * so i32/f32 gathers of [R, kTopk] and [R] are 16B-aligned. */
    static constexpr int64_t kRowShardMin = 8;
    static bool row_shard_enabled() {
        const char* e = std::getenv("RADIANCE_DSA_ROW_SHARD");
        return !e || std::strcmp(e, "0") != 0;
    }
    static int64_t row_shard_min() {
        const char* e = std::getenv("RADIANCE_DSA_ROW_SHARD_MIN");
        if (e) {
            char* end = nullptr;
            const long v = std::strtol(e, &end, 10);
            if (end != e && v >= 1) return (int64_t)v;
        }
        return kRowShardMin;
    }
    static int64_t shard_run_rows(int64_t rows) { return 4 * ((rows + 15) / 16); }

    /* Scratch shared by the eight layers (declare_wire once, then each layer's declare). */
    struct Wire {
        // Opt-in TP4 scratch. Keep each rank's pages, slots and heat maps independent.
        bool striped = false, shared = false, distributed = false;
        rad_buf row_slots = 0, row_lengths = 0, row_cu = 0;
        rad_buf local_map = 0, local_len = 0, logical_bt = 0, pairs = 0, gathered = 0;
        rad_buf marker = 0, publication = 0;
        ActQ    in{};        /* [T, 3072]  attention_norm output; the caller declares and writes
                                it, and must write its bf16 plane (the indexer reads it) */
        rad_buf out = 0;     /* [T, 3072]  wo output (reduced when Config::reduce_out) */
        rad_buf qkv = 0;     /* [T, local_q + 512] */
        ActQ    qin{};       /* [T, 3072]  q_input_norm output */
        rad_buf iq = 0;      /* [T, 512]   indexer query, bf16 */
        rad_buf iqq = 0, iqs = 0;   /* [T * 4, 128] E4M3, [T * 4, 1] f32 */
        rad_buf kw = 0;      /* [T, 132]   [indexer key | head weights], bf16 */
        rad_buf gate = 0;    /* [T, 4]     head weights, f32 */
        rad_buf scores = 0;  /* [score_rows, score_cols] f32 */
        rad_buf slots = 0;   /* [pad_T, 2048]  selected core-cache slots, -1 padded */
        rad_buf length = 0;  /* [pad_T] */
        rad_buf slots_part = 0, len_part = 0; /* TP4 row-shard per-rank slices before all_gather */
        rad_buf cu_step = 0, cu_part = 0, row_iota = 0; /* sliced/sharded scoring's shifted cu_seqlens */
        ActQ    attn{};      /* [T, local_q] attention output */
    };

    struct Caches {
        rad_kvgroup core = 0, index = 0;
    };

    Geom    g{};
    Wire    w{};
    Caches  caches{};
    Config  cfg{};
    int     layer = 0;
    int64_t local_q = kQDim;
    int64_t idx_heads = kIdxHeads;
    int64_t score_cols = 0, score_rows = 0;
    bool    multi_chunk = false;
    bool    fuse_attn_q = false;

    LinearQ    qkv{}, idx_wq_b{}, idx_wkw{}, wo{};
    QuantAct   qin_quant{}, attn_quant{};
    rad_weight w_qn_w = 0, w_qn_b = 0, w_kn_w = 0, w_kn_b = 0;
    rad_op op_kv_store = 0, op_qnorm = 0, op_iqq = 0, op_idx_store = 0;
    rad_op op_gate = 0, op_score = 0, op_select = 0, op_attn = 0, op_ar = 0;
    rad_op op_gather_slots = 0, op_gather_len = 0;
    rad_op op_pad_slots = 0, op_pad_len = 0; /* fill unowned slots_part/len_part rows [rn, R) */
    rad_op op_cu_fill = 0, op_cu_add0 = 0, op_cu_add = 0, op_row_iota = 0, op_cu_sub = 0;
    /* The streamed core path: the store into the host mirror and the ring, and the resolve that
     * turns the selection's block ids into ring slots. Both are zero when no ring is asked for
     * (kvstream_op_gated), and the step then runs the resident path unchanged. */
    rad_op op_kv_store_stream = 0, op_resolve = 0;
    rad_op op_marker = 0, op_before = 0, op_after = 0;
    rad_op op_candidates = 0, op_gather = 0, op_merge = 0;
    rad_op op_row_score = 0, op_row_select = 0, op_row_ids = 0, op_row_len = 0;
    static constexpr int64_t kDecodeRows = 16;
    static constexpr int64_t kPrefillRows = 256;
    /* The core group's page size: kKvBlock resident, kCoreBlockStream streamed. The indexer is
     * always kKvBlock. */
    int64_t core_bs = kKvBlock;
    rad_buf pos_pruned = 0, q_pruned = 0, kw_pruned = 0;
    rad_op op_cu_iota = 0, op_pos_sub = 0, op_sel_in = 0, op_sel_kw = 0, op_sel_q = 0;
    /* Fused-gate pruned path (env RADIANCE_SDSA_PRUNE_FUSED_GATE, default off; declare-changing,
     * so gated): idx_store writes the f32 gate for all T rows (as step() does) and one f32
     * gather_rows picks the S proposal rows, replacing the bf16 sel_kw gather + cast. */
    bool prune_fused_gate = false;
    rad_buf gate_pruned = 0;
    rad_op op_sel_gate = 0;

    /* Default-on TP4 distributed sharding: world 4, FP8 KV, resident (unstreamed) KV, on
     * Nano (kEmbd/kHeads/kIdxHeads) at 262144 context. Flash 422B stays on row_shard +
     * the 64 MiB score arena by default (reclaiming 192 MiB/card = 768 MiB VRAM and
     * keeping 4-way TP sharding at <64K decode and 2K..64K prefill), while
     * RAD_NEMO_DISTRIBUTED=1 opts Flash 422B into distributed key_select (>=64K decode)
     * without inflating the score arena or disabling row_shard. */
    static bool is_flash_geom(const Geom& g) {
        const int64_t heads_all = g.n_head_all > 0 ? g.n_head_all : kHeads;
        return g.n_embd == kEmbdFlash && heads_all == kHeadsFlash;
    }
    static bool distributed_default(const Geom& g) {
        const int64_t heads_all = g.n_head_all > 0 ? g.n_head_all : kHeads;
        const bool nano = g.n_embd == kEmbd && heads_all == kHeads;
        return g.world == 4 && g.rank >= 0 && g.rank < 4 && g.wire_exact &&
               g.kv_resident <= 0 && nano &&
               g.max_ctx == 262144 && g.max_tok >= kPrefillRows && compressed_kv_default(g);
    }
    static int64_t plane_rows(const Geom& g) {
        const int64_t c = ((g.max_ctx + kKvBlock - 1) / kKvBlock) * kKvBlock;
        const int64_t row_bytes = std::max<int64_t>(1, c * (int64_t)sizeof(float));
        /* step() always slices scoring to at most kScoreL3Bytes (64 MiB, aligned to
         * kScoreSliceAlign rows). Capping the arena plane to max(64 MiB, 64 rows) reclaims
         * 192 MiB/card at <=256K context while keeping the full 256 MiB plane at 1M context.
         * Flash 422B keeps the 64 MiB cap even under RAD_NEMO_DISTRIBUTED=1 because it only
         * uses distributed split_keys (<= 4 MiB) and row_shard (<= 64 MiB), never split_rows. */
        const char* dist = std::getenv("RAD_NEMO_DISTRIBUTED");
        if (!is_flash_geom(g) &&
            ((dist && !std::strcmp(dist, "1")) || ((!dist || !*dist) && distributed_default(g))))
            return std::max<int64_t>(1, kScoreMaxBytes / row_bytes);
        const int64_t cap = std::max<int64_t>(kScoreL3Bytes, kScoreSliceAlign * row_bytes);
        const int64_t budget = std::min<int64_t>(kScoreMaxBytes, cap);
        return std::max<int64_t>(1, budget / row_bytes);
    }
    static void score_bounds(const Geom& g, int64_t* cols, int64_t* rows) {
        *cols = ((g.max_ctx + kKvBlock - 1) / kKvBlock) * kKvBlock;
        *rows = std::min<int64_t>(g.max_tok, plane_rows(g));
    }
    static bool fp8_kv_default(const Geom& g) {
        return g.kv_dtype && (!std::strcmp(g.kv_dtype, "fp8_e4m3") || !std::strcmp(g.kv_dtype, "fp8_ds"));
    }
    static int rot_kv_bits_default(const Geom& g) {
        if (!g.kv_dtype) return 0;
        if (!std::strcmp(g.kv_dtype, "i6r")) return 6;
        if (!std::strcmp(g.kv_dtype, "i4r")) return 4;
        return 0;
    }
    static bool compressed_kv_default(const Geom& g) {
        return fp8_kv_default(g) || rot_kv_bits_default(g) != 0;
    }
    static bool same_core_fmt(const Config& a, const Config& b) {
        return a.fp8_kv == b.fp8_kv && a.kv_bits == b.kv_bits;
    }
    /* Prefer canonical single-scoped `nm.f("%s.weight", stem)` (v2.11.0+ containers and
     * rad-convert). Fall back to the v2.10.1 doubled-scope name (`mtp.mtp.blk.*`) when only that
     * encoding exists in the container so existing Nano 95B / Flash 422B .rad files keep loading. */
    static const char* resolve_stem(RadBuilder* b, Names& nm, const char* stem) {
        RadEncoding e{};
        if (weight_enc(b, nm.f("%s.weight", stem), &e)) return stem;
        const char* legacy = nm.f("%s", stem);
        if (std::strcmp(legacy, stem) != 0 && weight_enc(b, nm.f("%s.weight", legacy), &e))
            return legacy;
        return stem;
    }

    /* An activation the trunk's linears read: its bf16 plane, and the trunk's codes unless the
     * linears are bf16 (ActQ::declare_trunk: an IQ8R trunk's rotated int8 pair, or a block-FP8
     * one's ue8m0 E4M3 pair). */
    static int declare_act(RadBuilder* b, Names& nm, const Geom& g, ActQ* a, const char* name,
                           int64_t n) {
        a->x = decl_b(b, nm.f("%s", name), RAD_BF16, { g.max_tok, n });
        if (!a->x) return RAD_E_INVAL;
        return g.w_bf16 ? RAD_OK : a->declare_trunk(b, nm, g, name, n);
    }

    /* The shared scratch. `w->in` and `w->out` are the caller's and must be set first. */
    static int declare_wire(RadBuilder* b, Names& nm, const Geom& g, Wire* w,
                            int64_t idx_heads = kIdxHeads) {
        const int64_t heads_all = g.n_head_all > 0 ? g.n_head_all : kHeads;
        const int64_t hdim = g.head_dim > 0 ? g.head_dim : kHeadDim;
        if (!b || !w || g.n_embd < 1 || g.n_embd % RAD_MX_GROUP || hdim != kHeadDim ||
            heads_all < 1 || idx_heads < 1 || idx_heads > 64 || g.max_tok < 1 || g.max_ctx < 1 ||
            g.max_seqs < 1 || g.world < 1 || heads_all % g.world)
            return RAD_E_INVAL;
        if (!w->in.x || !w->out) return RAD_E_INVAL;
        const int64_t T = g.max_tok, q_dim = heads_all * kHeadDim, lq = q_dim / g.world;
        const int64_t idx_kw = kIdxDim + idx_heads;
        const bool row_shard = g.world == 4 && T >= row_shard_min() && row_shard_enabled() &&
                               rad_op_declared(b, "all_gather");
        const int64_t shard_part = row_shard ? shard_run_rows(T) : 0;
        const int64_t pad_T = row_shard ? 4 * shard_part : T;
        int64_t sc_cols = 0, sc_rows = 0;
        score_bounds(g, &sc_cols, &sc_rows);
        const auto enabled = [](const char* name) {
            const char* value = std::getenv(name);
            return value && !std::strcmp(value, "1");
        };
        w->striped = enabled("RAD_NEMO_INDEX_SHARD");
        w->shared = enabled("RAD_NEMO_SHARED_MIRROR");
        {
            const char* dist = std::getenv("RAD_NEMO_DISTRIBUTED");
            w->distributed = dist ? !std::strcmp(dist, "1")
                                  : distributed_default(g) && !w->striped && !w->shared;
        }
        const bool nano_geo = g.n_embd == kEmbd && heads_all == kHeads && idx_heads == kIdxHeads;
        const bool flash_geo = g.n_embd == kEmbdFlash && heads_all == kHeadsFlash &&
                               idx_heads == kIdxHeadsFlash;
        if (w->distributed &&
            (w->striped || w->shared || g.kv_resident > 0 ||
             (flash_geo ? g.max_tok < kPrefillRows : sc_rows != kPrefillRows))) {
            std::fprintf(stderr, "mistrallarge5: RAD_NEMO_DISTRIBUTED needs resident KV, a replicated "
                                 "index, and at least 256 batched tokens\n");
            return RAD_E_UNSUPPORTED;
        }
        if ((w->striped && !nano_geo) || (w->distributed && !nano_geo && !flash_geo) ||
            ((w->striped || w->distributed) &&
             (g.world != 4 || g.rank < 0 || g.rank >= 4 || g.max_ctx != 262144 ||
              !g.wire_exact))) {
            std::fprintf(stderr, "mistrallarge5: TP4 index shard requires Nano (n_embd %lld, "
                                 "%lld heads, %lld idx heads); distributed requires Nano or "
                                 "Flash 422B (%lld/%lld/%lld), exact TP4, and 262144-token "
                                 "context\n",
                         (long long)kEmbd, (long long)kHeads, (long long)kIdxHeads,
                         (long long)kEmbdFlash, (long long)kHeadsFlash,
                         (long long)kIdxHeadsFlash);
            return RAD_E_UNSUPPORTED;
        }
        if (w->shared &&
            (g.world != 4 || g.rank < 0 || g.rank >= 4 || !g.wire_exact || g.kv_resident <= 0)) {
            std::fprintf(stderr, "mistrallarge5: RAD_NEMO_SHARED_MIRROR requires exact TP4 and "
                                 "--kv-streaming\n");
            return RAD_E_UNSUPPORTED;
        }
        if (w->distributed) {
            if (!rad_op_declared(b, "nemo_tp4_key_candidates") ||
                !rad_op_declared(b, "nemo_tp4_key_merge")) return RAD_E_UNSUPPORTED;
            if (!flash_geo) {
                w->row_slots = decl_b(b, nm.f("sdsa.row_slots"), RAD_I32, { kPrefillRows / 4, kTopk });
                w->row_lengths = decl_b(b, nm.f("sdsa.row_lengths"), RAD_I32, { kPrefillRows / 4 });
                w->row_cu = decl_b(b, nm.f("sdsa.row_cu"), RAD_I32, { g.max_seqs + 1 });
                if (!w->row_slots || !w->row_lengths || !w->row_cu) return RAD_E_INVAL;
            }
        } else if (w->striped) {
            if (!rad_op_declared(b, "nemo_tp4_index_store") ||
                !rad_op_declared(b, "nemo_tp4_candidates") ||
                !rad_op_declared(b, "nemo_tp4_merge_plane")) return RAD_E_UNSUPPORTED;
        }
        if (w->striped || w->distributed) {
            const int64_t rows = w->striped ? sc_rows : kDecodeRows;
            const int64_t pages = sc_cols / kKvBlock / (w->striped ? 1 : 4);
            w->local_map = decl_b(b, nm.f("sdsa.local_map"), RAD_I32, { w->striped ? T : rows });
            w->local_len = decl_b(b, nm.f("sdsa.local_len"), RAD_I32, { rows });
            w->logical_bt = decl_b(b, nm.f("sdsa.logical_bt"), RAD_I32, { g.max_seqs, pages });
            w->pairs = decl_b(b, nm.f("sdsa.pairs"), RAD_F32, { rows, 2 * kTopk });
            w->gathered = decl_b(b, nm.f("sdsa.gathered"), RAD_F32, { 4 * rows, 2 * kTopk });
            if (!w->local_map || !w->local_len || !w->logical_bt || !w->pairs || !w->gathered)
                return RAD_E_INVAL;
        }
        if (w->shared) {
            w->marker = decl_b(b, nm.f("sdsa.marker"), RAD_F32, { 1, 4 });
            w->publication = decl_b(b, nm.f("sdsa.publication"), RAD_F32, { 4, 4 });
            if (!w->marker || !w->publication) return RAD_E_INVAL;
        }
        w->qkv    = decl_b(b, nm.f("sdsa.qkv"), RAD_BF16, { T, lq + 2 * kHeadDim });
        RAD_ARCH_TRY(declare_act(b, nm, g, &w->qin, "sdsa.qin", g.n_embd));
        w->iq     = decl_b(b, nm.f("sdsa.iq"), RAD_BF16, { T, idx_heads * kIdxDim });
        w->iqq    = decl_b(b, nm.f("sdsa.iqq"), RAD_F8E4M3, { T * idx_heads, kIdxDim });
        w->iqs    = decl_b(b, nm.f("sdsa.iqs"), RAD_F32, { T * idx_heads, 1 });
        w->kw     = decl_b(b, nm.f("sdsa.kw"), RAD_BF16, { T, idx_kw });
        w->gate   = decl_b(b, nm.f("sdsa.gate"), RAD_F32, { T, idx_heads });
        w->scores = decl_b(b, nm.f("sdsa.scores"), RAD_F32, { sc_rows * sc_cols });
        w->slots  = decl_b(b, nm.f("sdsa.slots"), RAD_I32, { pad_T, kTopk });
        w->length = decl_b(b, nm.f("sdsa.length"), RAD_I32, { pad_T });
        if (row_shard) {
            w->slots_part = decl_b(b, nm.f("sdsa.slots_part"), RAD_I32, { shard_part, kTopk });
            w->len_part   = decl_b(b, nm.f("sdsa.len_part"),   RAD_I32, { shard_part });
            if (!w->slots_part || !w->len_part) return RAD_E_INVAL;
        }
        /* Declared at every max_tok when there are several sequences, so the graph does not depend
         * on the arena level; only a step taller than the score plane issues them (step). */
        if (g.max_seqs > 1) {
            w->cu_step = decl_b(b, nm.f("sdsa.cu_step"), RAD_I32, { 1 });
            w->cu_part = decl_b(b, nm.f("sdsa.cu_part"), RAD_I32, { g.max_seqs + 1 });
            if (!w->cu_step || !w->cu_part) return RAD_E_INVAL;
            if (row_shard && rad_op_declared(b, "iota") && rad_op_declared(b, "sub_i32")) {
                w->row_iota = decl_b(b, nm.f("sdsa.row_iota"), RAD_I32, { T });
                if (!w->row_iota) return RAD_E_INVAL;
            }
        }
        RAD_ARCH_TRY(declare_act(b, nm, g, &w->attn, "sdsa.attn", lq));
        if (!w->qkv || !w->iq || !w->iqq || !w->iqs || !w->kw ||
            !w->gate || !w->scores || !w->slots || !w->length)
            return RAD_E_INVAL;
        return RAD_OK;
    }

    /* One `*` layer. `l` names the declared weights (blk.<l>.*), binds the caches and groups the
     * weights; `ckpt` is the checkpoint's prefix for this sublayer ("layers.5.attention"). The
     * caches are shared by every `*` layer: pass the same Caches to each, empty before the first. */
    int declare(RadBuilder* b, Names& nm, const Geom& geom, int l, const Wire& wire,
                const char* ckpt, Caches* out_caches, const Config& config) {
        g = geom;
        w = wire;
        layer = l;
        cfg = config;
        /* The wire's distributed flag comes from the trunk's KV dtype; a BF16 sibling
         * (e.g. Nano's MTP under mtp_kv_bf16) must not enter distributed even when
         * the trunk's compressed wire did. Distributed scoring only reads the FP8 indexer
         * cache, so it works with fp8_kv as well as rotated i6r / i4r core caches. */
        if (!cfg.fp8_kv && !cfg.kv_bits) w.distributed = false;
        if ((cfg.fp8_kv && cfg.kv_bits) ||
            (cfg.kv_bits != 0 && cfg.kv_bits != 4 && cfg.kv_bits != 6))
            return RAD_E_INVAL;
        const char* core_kv_dtype = cfg.kv_bits == 6 ? "i6r"
                                  : cfg.kv_bits == 4 ? "i4r"
                                  : cfg.fp8_kv       ? "fp8_ds"
                                                     : "bf16";
        idx_heads = cfg.idx_heads;
        const int64_t heads_all = g.n_head_all > 0 ? g.n_head_all : kHeads;
        const int64_t hdim = g.head_dim > 0 ? g.head_dim : kHeadDim;
        if (!b || !ckpt || !out_caches || g.n_embd < 1 || g.n_embd % RAD_MX_GROUP ||
            hdim != kHeadDim || heads_all < 1 || idx_heads < 1 || idx_heads > 64 ||
            g.max_tok < 1 || g.max_ctx < 1 || g.max_seqs < 1)
            return RAD_E_INVAL;
        if (heads_all % g.world || g.attn_world != g.world || g.attn_zero) {
            fprintf(stderr, "radiance: mistrallarge5's sparse attention splits its %lld query heads "
                            "evenly and replicates its one K/V head; world_size %d (attention "
                            "world %d) does not divide %lld\n",
                    (long long)heads_all, g.world, g.attn_world, (long long)heads_all);
            return RAD_E_UNSUPPORTED;
        }
        if (!w.in.x || !w.out || !w.qkv || !w.qin.x || !w.iq || !w.iqq || !w.iqs || !w.kw ||
            !w.gate || !w.scores || !w.slots || !w.length || !w.attn.x)
            return RAD_E_INVAL;
        const int64_t T = g.max_tok, embd = g.n_embd, q_dim = heads_all * kHeadDim;
        const int64_t idx_kw = kIdxDim + idx_heads;
        const auto wg = grp_layer(l);
        local_q = q_dim / g.world;
        score_bounds(g, &score_cols, &score_rows);
        multi_chunk = g.max_seqs > 1;
        if (multi_chunk && (!w.cu_step || !w.cu_part)) return RAD_E_INVAL;
        const bool rep = g.world > 1;
        const bool prune = cfg.prune_history && multi_chunk;
        pos_pruned = q_pruned = kw_pruned = gate_pruned = 0;
        op_cu_iota = op_pos_sub = op_sel_in = op_sel_kw = op_sel_q = op_sel_gate = 0;
        prune_fused_gate = false;
        if (prune) {
            pos_pruned = decl_b(b, nm.f("blk.%d.sdsa.pos_pruned", l), RAD_I32, { g.max_seqs });
            q_pruned   = decl_b(b, nm.f("blk.%d.sdsa.q_pruned", l), RAD_BF16,
                                { g.max_seqs, local_q });
            kw_pruned  = decl_b(b, nm.f("blk.%d.sdsa.kw_pruned", l), RAD_BF16,
                                { g.max_seqs, idx_heads });
            if (!pos_pruned || !q_pruned || !kw_pruned) return RAD_E_INVAL;
            const char* fg = std::getenv("RADIANCE_SDSA_PRUNE_FUSED_GATE");
            if (fg && std::strcmp(fg, "0") != 0) {
                gate_pruned = decl_b(b, nm.f("blk.%d.sdsa.gate_pruned", l), RAD_F32,
                                     { g.max_seqs, idx_heads });
                if (!gate_pruned) return RAD_E_INVAL;
                prune_fused_gate = true;
            }
        }

        /* 1. q | k | v. A rank owns its query heads and the whole K and V head: a span per row part
         * (AttnQ's replicated-KV form). */
        char qkv_buf[64], wqb_buf[64], wkw_buf[64], wo_buf[64];
        std::snprintf(qkv_buf, sizeof qkv_buf, "blk.%d.attn_qkv", l);
        std::snprintf(wqb_buf, sizeof wqb_buf, "blk.%d.attn_idx_wq_b", l);
        std::snprintf(wkw_buf, sizeof wkw_buf, "blk.%d.attn_idx_wkw", l);
        std::snprintf(wo_buf,  sizeof wo_buf,  "blk.%d.attn_output", l);
        const char* qkv_stem = resolve_stem(b, nm, qkv_buf);
        const char* wqb_stem = resolve_stem(b, nm, wqb_buf);
        const char* wkw_stem = resolve_stem(b, nm, wkw_buf);
        const char* wo_stem  = resolve_stem(b, nm, wo_buf);
        RAD_ARCH_TRY(qkv.declare(b, nm, g, qkv_stem, local_q + 2 * kHeadDim,
                                 embd, RAD_SHARD_ROW, wg,
                                 { nm.ckpt("%s.wq.weight", ckpt), nm.ckpt("%s.wk.weight", ckpt),
                                   nm.ckpt("%s.wv.weight", ckpt) },
                                 w.in, w.qkv, 0, { local_q, kHeadDim, kHeadDim }));
        if (g.world > 1) {
            const int64_t lo[3] = { (int64_t)g.rank * local_q, 0, 0 };
            const int64_t hi[3] = { lo[0] + local_q, kHeadDim, kHeadDim };
            const int64_t tot[3] = { q_dim, kHeadDim, kHeadDim };
            RAD_ARCH_TRY(qkv.span_parts(b, lo, hi, tot, 3));
        }

        /* 2. The core cache: declared by the first layer, the store declared right after it so it
         * is the group's block-size consumer (rad_builder.h). */
        const bool fresh_core = !out_caches->core;
        if (fresh_core) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_FULL;
            d.n_head_kv = 1;
            if (cfg.kv_bits) {
                d.dtype = cfg.kv_bits == 6 ? RAD_I6R : RAD_I4R;
                d.head_dim = kHeadDim;         /* rotated int4/int6 [K | V], 260 B / 388 B row */
            } else if (cfg.fp8_kv) {
                d.dtype = RAD_U8;
                d.head_dim = kFp8Row / 2;      /* 528 B row = 2 * 264 U8 */
            } else {
                d.dtype = RAD_BF16;
                d.head_dim = kHeadDim;         /* [K | V], 2 * 256 bf16 */
            }
            out_caches->core = rad_decl_kv_group(b, nm.f("kv_sdsa_core"), &d);
            if (!out_caches->core) return RAD_E_INVAL;
            if (rep) RAD_ARCH_TRY(rad_kv_group_replicated(b, out_caches->core));
        }
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->core));
        /* The streamed core path exists only when a ring was asked for (Geom::kv_resident, which
         * kvstream_op_gated turns into the streamed rows' declaration) and the row resolved, so a
         * resident build declares neither and stays byte-identical. Both core formats page at one
         * token when streamed so the token-granular dsa_token_select output matches the
         * block-granular kv_resolve's ids. */
        const bool stream_core =
            cfg.stream_ok && g.kv_resident > 0 && rad_op_declared(b, "kv_store_streamed") != 0;
        const bool nano_geo = g.n_embd == kEmbd && heads_all == kHeads && idx_heads == kIdxHeads;
        const bool flash_geo = g.n_embd == kEmbdFlash && heads_all == kHeadsFlash &&
                               idx_heads == kIdxHeadsFlash;
        if ((w.striped && !nano_geo) || (w.distributed && !nano_geo && !flash_geo)) {
            std::fprintf(stderr, "mistrallarge5: TP4 index shard requires four index heads on "
                                 "every layer (including MTP); distributed requires Nano's four "
                                 "or Flash's eight\n");
            return RAD_E_UNSUPPORTED;
        }
        const bool shared_core_ok = cfg.fp8_kv || cfg.kv_bits == 4 || cfg.kv_bits == 6;
        if (w.shared && (!stream_core || !shared_core_ok)) {
            std::fprintf(stderr, "mistrallarge5: shared mirrors require a streamed FP8-DS, i6r, "
                                 "or i4r core on all layers, including MTP\n");
            return RAD_E_UNSUPPORTED;
        }
        core_bs = stream_core ? kCoreBlockStream : kKvBlock;
        op_kv_store = cfg.fp8_kv
            ? rw(b, RAD_OP(b, "kv_store_fp8ds",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHeadDim),
                                      RAD_INT("block_size", core_bs)),
                           RAD_NOWEIGHTS),
                 { w.qkv }, {})
            : rw(b, RAD_OP(b, "kv_store",
                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHeadDim),
                                      RAD_INT("n_head_kv", 1), RAD_INT("block_size", core_bs),
                                      RAD_STR("kv_dtype", core_kv_dtype)),
                           RAD_NOWEIGHTS),
                 { w.qkv }, {});
        if (!op_kv_store || rad_kv_block_size(b, out_caches->core) != core_bs) return RAD_E_INVAL;
        /* The streamed store and the resolve (rad_block_ernie_dsa.h is the precedent). The
         * store's row format follows the cache: BF16 writes [K | V], FP8-DS writes the 528-byte
         * row consumed by mqa_attn_sparse_h256_fp8ds, and i4r/i6r write the rotated 260/388-byte
         * row consumed by mqa_attn_sparse_h256_i4r / _i6r. The resolve's sel_pitch is the
         * selection row pitch kTopk: with one-token pages a selected token's block IS its slot, so
         * the resolve rewrites each entry as `ring_slot * 1 + 0`. */
        if (stream_core) {
            if (w.shared) {
                op_marker = rw(b, RAD_OP(b, "fill",
                    RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", 4), RAD_STR("dtype", "f32"),
                               RAD_F64("value", 0.0)), RAD_NOWEIGHTS), {}, { w.marker });
                auto barrier = [&]() {
                    return rw(b, RAD_OP(b, "all_gather", RAD_PARAMS(RAD_INT("world_size", 4),
                              RAD_INT("numel", 4), RAD_STR("dtype", "f32")), RAD_NOWEIGHTS),
                              { w.marker }, { w.publication });
                };
                op_before = barrier();
                op_kv_store_stream = rw(b, RAD_OP(b, "kv_store_streamed",
                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("head_dim", kHeadDim),
                               RAD_INT("n_head_kv", 1), RAD_INT("block_size", core_bs),
                               RAD_STR("kv_dtype", core_kv_dtype), RAD_INT("mirror_rank", g.rank)),
                    RAD_NOWEIGHTS), { w.qkv }, {});
                op_after = barrier();
                if (!op_marker || !op_before || !op_after) return RAD_E_INVAL;
            } else op_kv_store_stream = rw(b, RAD_OP(b, "kv_store_streamed",
                                              RAD_PARAMS(RAD_RANGE("M", 1, T),
                                                         RAD_INT("head_dim", kHeadDim),
                                                         RAD_INT("n_head_kv", 1),
                                                         RAD_INT("block_size", core_bs),
                                                         RAD_STR("kv_dtype", core_kv_dtype)),
                                              RAD_NOWEIGHTS),
                                    { w.qkv }, {});
            if (!op_kv_store_stream) return RAD_E_INVAL;
            op_resolve = kv_resolve_declare(b, g, out_caches->core, w.slots, w.length, kTopk);
            if (!op_resolve) return RAD_E_INVAL;
        }

        /* 3. Indexer query: LayerNorm(x; q_input_norm) -> wq_b -> FP8 per (token, head). */
        const char* qnw = nm.f("blk.%d.attn_idx_qnorm.weight", l);
        const char* qnb = nm.f("blk.%d.attn_idx_qnorm.bias", l);
        RAD_ARCH_TRY(map_copy(b, qnw, nm.ckpt("%s.indexer.q_input_norm.weight", ckpt)));
        RAD_ARCH_TRY(map_copy(b, qnb, nm.ckpt("%s.indexer.q_input_norm.bias", ckpt)));
        w_qn_w = decl_w(b, qnw, RAD_F32, { embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        w_qn_b = decl_w(b, qnb, RAD_F32, { embd }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        if (!w_qn_w || !w_qn_b) return RAD_E_INVAL;
        if (prune) {
            op_sel_in = rw(b, RAD_OP(b, "gather_rows",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("n", embd),
                                                RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           { w.in.x }, { w.out });
            if (!op_sel_in) return RAD_E_INVAL;
        }
        op_qnorm = rw(b, RAD_OP(b, "layernorm",
                                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", embd),
                                           RAD_F64("eps", kIdxEps), RAD_STR("dtype", "bf16")),
                                RAD_WEIGHTS(w_qn_w, w_qn_b)),
                      { w.in.x }, { w.qin.x });
        if (!op_qnorm) return RAD_E_INVAL;
        if (prune) RAD_ARCH_TRY(rad_op_reads(b, op_qnorm, RAD_BUFS(w.out)));
        if (w.qin.cq()) RAD_ARCH_TRY(qin_quant.declare(b, g, w.qin, embd));
        RAD_ARCH_TRY(idx_wq_b.declare(b, nm, g, wqb_stem,
                                      idx_heads * kIdxDim, embd, RAD_SHARD_NONE, wg,
                                      { nm.ckpt("%s.indexer.wq_b.weight", ckpt) }, w.qin, w.iq));
        op_iqq = rw(b, RAD_OP(b, "dsa_quant",
                              RAD_PARAMS(RAD_RANGE("M", 1, T * idx_heads), RAD_INT("n", kIdxDim),
                                         RAD_STR("dtype", "bf16")),
                              RAD_NOWEIGHTS),
                    { w.iq }, { w.iqq, w.iqs });
        if (!op_iqq) return RAD_E_INVAL;

        /* 4. Indexer key and head weights: one bf16 GEMM of x by [wk; weights_proj] (no qscale
         * in the checkpoint; §2), k_norm, FP8 per token, into the index cache. */
        Geom bg = g;
        bg.w_bf16 = true;
        RAD_ARCH_TRY(idx_wkw.declare(b, nm, bg, wkw_stem, idx_kw, embd,
                                     RAD_SHARD_NONE, wg,
                                     { nm.ckpt("%s.indexer.wk.weight", ckpt),
                                       nm.ckpt("%s.indexer.weights_proj.weight", ckpt) },
                                     w.in, w.kw, 0, { kIdxDim, idx_heads }));
        const char* knw = nm.f("blk.%d.attn_idx_knorm.weight", l);
        const char* knb = nm.f("blk.%d.attn_idx_knorm.bias", l);
        RAD_ARCH_TRY(map_copy(b, knw, nm.ckpt("%s.indexer.k_norm.weight", ckpt)));
        RAD_ARCH_TRY(map_copy(b, knb, nm.ckpt("%s.indexer.k_norm.bias", ckpt)));
        w_kn_w = decl_w(b, knw, RAD_F32, { kIdxDim }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        w_kn_b = decl_w(b, knb, RAD_F32, { kIdxDim }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE, wg);
        if (!w_kn_w || !w_kn_b) return RAD_E_INVAL;

        if (!out_caches->index) {
            RadKVGroupDecl d{};
            d.kind = RAD_KV_FULL;
            d.dtype = RAD_U8;
            d.n_head_kv = 1;
            d.head_dim = kIdxBytes / 2;        /* 132 B row = 2 * 66 U8 */
            // A logical 16-token page contains four 132-byte FP8 keys per rank.
            if (w.striped) d.state_dim[0] = kIdxBytes / 4;
            out_caches->index = rad_decl_kv_group(b, nm.f("kv_sdsa_index"), &d);
            if (!out_caches->index) return RAD_E_INVAL;
            RAD_ARCH_TRY(rad_kv_group_dense_read(b, out_caches->index));
            if (rep && !w.striped) RAD_ARCH_TRY(rad_kv_group_replicated(b, out_caches->index));
        }
        RAD_ARCH_TRY(rad_bind_layer_kv(b, l, out_caches->index));
        if (w.striped) {
            op_idx_store = rw(b, RAD_OP(b, "nemo_tp4_index_store",
                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim), RAD_INT("block_size", kKvBlock),
                           RAD_F64("eps", kIdxEps), RAD_INT("stripe", g.rank)),
                RAD_WEIGHTS(w_kn_w, w_kn_b)), { w.kw }, { w.gate, w.local_map });
        } else op_idx_store = rw(b, RAD_OP(b, "dsa_index_store",
                                    RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                                               RAD_INT("block_size", kKvBlock),
                                               RAD_F64("eps", kIdxEps)),
                                    RAD_WEIGHTS(w_kn_w, w_kn_b)),
                          { w.kw }, { w.gate });
        if (!op_idx_store || rad_kv_block_size(b, out_caches->index) != kKvBlock)
            return RAD_E_INVAL;
        if (prune) {
            op_sel_kw = rw(b, RAD_OP(b, "gather_rows",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                                RAD_INT("n", idx_heads), RAD_STR("dtype", "bf16")),
                                     RAD_NOWEIGHTS),
                           { w.kw }, { kw_pruned });
            if (!op_sel_kw) return RAD_E_INVAL;
            if (prune_fused_gate) {
                op_sel_gate = rw(b, RAD_OP(b, "gather_rows",
                                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs),
                                                      RAD_INT("n", idx_heads),
                                                      RAD_STR("dtype", "f32")),
                                           RAD_NOWEIGHTS),
                                 { w.gate }, { gate_pruned });
                if (!op_sel_gate) return RAD_E_INVAL;
            }
        }
        op_gate = cast_op(b, T, idx_heads, "bf16", "f32", w.kw, w.gate);
        if (!op_gate) return RAD_E_INVAL;
        if (prune) RAD_ARCH_TRY(rad_op_reads(b, op_gate, RAD_BUFS(kw_pruned)));

        /* 5. Score and select (§4.3-4.4): window 0 makes the scored range keys 0..pos and the
         * selection the plain causal top 2048. */
        if (multi_chunk) {
            const int64_t p_rows = plane_rows(g);
            op_cu_fill = rw(b, RAD_OP(b, "fill",
                                      RAD_PARAMS(RAD_RANGE("M", 1, 1), RAD_INT("n", 1),
                                                 RAD_STR("dtype", "i32"),
                                                 RAD_F64("value", -(double)p_rows)),
                                      RAD_NOWEIGHTS),
                            {}, { w.cu_step });
            op_cu_add0 = rw(b, RAD_OP(b, "add",
                                      RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1), RAD_INT("n", 1),
                                                 RAD_STR("dtype", "i32")),
                                      RAD_NOWEIGHTS),
                            { w.cu_step }, { w.cu_part });
            op_cu_add = rw(b, RAD_OP(b, "add",
                                     RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1), RAD_INT("n", 1),
                                                RAD_STR("dtype", "i32")),
                                     RAD_NOWEIGHTS),
                           { w.cu_part, w.cu_step }, { w.cu_part });
            if (!op_cu_fill || !op_cu_add0 || !op_cu_add) return RAD_E_INVAL;
            op_row_iota = op_cu_sub = 0;
            if (w.row_iota && rad_op_declared(b, "iota") && rad_op_declared(b, "sub_i32")) {
                op_row_iota = rw(b, RAD_OP(b, "iota",
                                           RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("start", 0),
                                                      RAD_INT("step", 1)),
                                           RAD_NOWEIGHTS),
                                 {}, { w.row_iota });
                op_cu_sub = rw(b, RAD_OP(b, "sub_i32",
                                         RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1)),
                                         RAD_NOWEIGHTS),
                               { w.row_iota }, { w.cu_part });
                if (!op_row_iota || !op_cu_sub) return RAD_E_INVAL;
            }
            if (prune) {
                op_cu_iota = rw(b, RAD_OP(b, "iota",
                                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs + 1),
                                                     RAD_INT("start", 0), RAD_INT("step", 1)),
                                          RAD_NOWEIGHTS),
                                {}, { w.cu_part });
                op_pos_sub = rw(b, RAD_OP(b, "sub_i32",
                                          RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs)),
                                          RAD_NOWEIGHTS),
                                { w.cu_part }, { pos_pruned });
                if (!op_cu_iota || !op_pos_sub) return RAD_E_INVAL;
            }
        }
        if (w.distributed && !is_flash_geom(g)) {
            // A complete slice splits into 64 query rows per rank. row_part rebases
            // cu_seqlens for the local selector, even inside a multi-sequence chunk.
            constexpr int64_t R = kPrefillRows / 4;
            op_row_score = rw(b, RAD_OP(b, "dsa_token_score",
                RAD_PARAMS(RAD_INT("M", R), RAD_INT("n", kIdxDim), RAD_INT("heads", idx_heads),
                           RAD_INT("window", 0), RAD_INT("block_size", kKvBlock), RAD_INT("seqs", g.max_seqs),
                           RAD_STR("dtype", "fp8_e4m3"), RAD_INT("row_part", g.rank)), RAD_NOWEIGHTS),
                { w.iqq, w.iqs, w.gate }, { w.scores, w.row_cu });
            op_row_select = rw(b, RAD_OP(b, "dsa_token_select",
                RAD_PARAMS(RAD_INT("M", R), RAD_INT("topk", kTopk), RAD_INT("window", 0),
                           RAD_INT("block_size", core_bs), RAD_INT("seqs", g.max_seqs)), RAD_NOWEIGHTS),
                { w.scores, w.row_cu }, { w.row_slots, w.row_lengths });
            // As in the GLM indexer, f32 is a raw four-byte all-gather, without conversion.
            op_row_ids = rw(b, RAD_OP(b, "all_gather",
                RAD_PARAMS(RAD_INT("world_size", 4), RAD_INT("numel", R*kTopk), RAD_STR("dtype", "f32")),
                RAD_NOWEIGHTS), { w.row_slots }, { w.slots });
            op_row_len = rw(b, RAD_OP(b, "all_gather",
                RAD_PARAMS(RAD_INT("world_size", 4), RAD_INT("numel", R), RAD_STR("dtype", "f32")),
                RAD_NOWEIGHTS), { w.row_lengths }, { w.length });
            if (!op_row_score || !op_row_select || !op_row_ids || !op_row_len) return RAD_E_INVAL;
            if (multi_chunk) RAD_ARCH_TRY(rad_op_reads(b, op_row_score, RAD_BUFS(w.cu_part)));
        }
        if (w.striped || w.distributed) {
            const int64_t rows = w.striped ? score_rows : kDecodeRows;
            op_candidates = rw(b, RAD_OP(b, w.striped ? "nemo_tp4_candidates" : "nemo_tp4_key_candidates",
                RAD_PARAMS(RAD_RANGE("M", 1, rows), RAD_INT("stripe", g.rank),
                           RAD_INT("heads", idx_heads)), RAD_NOWEIGHTS),
                { w.iqq, w.iqs, w.gate }, { w.scores, w.pairs, w.local_map, w.local_len, w.logical_bt });
            op_gather = rw(b, RAD_OP(b, "all_gather",
                RAD_PARAMS(RAD_INT("world_size", 4), RAD_RANGE("numel", 2*kTopk, rows*2*kTopk),
                           RAD_STR("dtype", "f32")), RAD_NOWEIGHTS), { w.pairs }, { w.gathered });
            if (w.striped) {
                op_merge = rw(b, RAD_OP(b, "nemo_tp4_merge_plane",
                    RAD_PARAMS(RAD_RANGE("M", 1, rows)), RAD_NOWEIGHTS), { w.gathered }, { w.scores });
            } else {
                op_merge = rw(b, RAD_OP(b, "nemo_tp4_key_merge",
                    RAD_PARAMS(RAD_RANGE("M", 1, rows)), RAD_NOWEIGHTS), { w.gathered }, { w.slots, w.length });
            }
            if (!op_candidates || !op_gather || !op_merge) return RAD_E_INVAL;
            if (multi_chunk) {
                RAD_ARCH_TRY(rad_op_reads(b, op_candidates, RAD_BUFS(w.cu_part)));
                if (w.distributed) RAD_ARCH_TRY(rad_op_reads(b, op_merge, RAD_BUFS(w.cu_part)));
            }
            if (prune) {
                RAD_ARCH_TRY(rad_op_reads(b, op_candidates, RAD_BUFS(pos_pruned)));
                if (w.distributed) RAD_ARCH_TRY(rad_op_reads(b, op_merge, RAD_BUFS(pos_pruned)));
            }
        }
        if (!w.striped) {
            op_score = rw(b, RAD_OP(b, "dsa_token_score",
                RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("n", kIdxDim),
                           RAD_INT("heads", idx_heads), RAD_INT("window", 0),
                           RAD_INT("block_size", kKvBlock), RAD_INT("seqs", g.max_seqs),
                           RAD_STR("dtype", "fp8_e4m3")), RAD_NOWEIGHTS),
                { w.iqq, w.iqs, w.gate }, { w.scores });
        }
        op_select = rw(b, RAD_OP(b, "dsa_token_select",
                                 RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("topk", kTopk),
                                            RAD_INT("window", 0), RAD_INT("block_size", core_bs),
                                            RAD_INT("seqs", g.max_seqs)),
                                 RAD_NOWEIGHTS),
                       { w.scores }, { w.slots, w.length });
        if ((!w.striped && !op_score) || !op_select) return RAD_E_INVAL;
        // A later slice writes scratch while earlier rows of slots and length
        // are still live. The arena only sees one pass in declaration order.
        if (w.striped)
            RAD_ARCH_TRY(rad_op_reads(b, op_select, RAD_BUFS(w.local_map, w.logical_bt,
                w.local_len, w.pairs, w.gathered)));
        if (w.distributed && w.row_cu && w.row_slots && w.row_lengths)
            RAD_ARCH_TRY(rad_op_reads(b, op_select, RAD_BUFS(w.row_cu, w.row_slots, w.row_lengths)));
        if (multi_chunk) {
            if (op_score) RAD_ARCH_TRY(rad_op_reads(b, op_score, RAD_BUFS(w.cu_part)));
            RAD_ARCH_TRY(rad_op_reads(b, op_select, RAD_BUFS(w.cu_part)));
        }
        if (prune) {
            if (op_score) RAD_ARCH_TRY(rad_op_reads(b, op_score, RAD_BUFS(pos_pruned)));
            RAD_ARCH_TRY(rad_op_reads(b, op_select, RAD_BUFS(pos_pruned)));
            if (prune_fused_gate)
                RAD_ARCH_TRY(rad_op_reads(b, op_score, RAD_BUFS(gate_pruned)));
        }
        op_gather_slots = op_gather_len = 0;
        if (g.world == 4 && T >= row_shard_min() && row_shard_enabled() &&
            w.slots_part && w.len_part && rad_op_declared(b, "all_gather")) {
            const int64_t part = shard_run_rows(T);
            /* all_gather moves raw 32-bit words; f32 matches i32 element width and cArGather4. */
            const rad_op gs = rad_decl_op_optional(
                b, "all_gather",
                RAD_PARAMS(RAD_INT("world_size", g.world),
                           RAD_RANGE("numel", 4 * kTopk, part * kTopk),
                           RAD_STR("dtype", "f32")),
                nullptr, 0);
            const rad_op gl = rad_decl_op_optional(
                b, "all_gather",
                RAD_PARAMS(RAD_INT("world_size", g.world),
                           RAD_RANGE("numel", 4, part),
                           RAD_STR("dtype", "f32")),
                nullptr, 0);
            if (gs && gl) {
                /* Ranks with rn < R (rn == 0 or a partial tail) never select into
                 * slots_part/len_part rows [rn, R); fill them this step (-1 / 0) so the
                 * all_gathers below never read unwritten rows. */
                op_pad_slots = rw(b, RAD_OP(b, "fill",
                                            RAD_PARAMS(RAD_RANGE("M", 1, part), RAD_INT("n", kTopk),
                                                       RAD_STR("dtype", "i32"),
                                                       RAD_F64("value", -1.0)),
                                            RAD_NOWEIGHTS),
                                  {}, { w.slots_part });
                op_pad_len = rw(b, RAD_OP(b, "fill",
                                          RAD_PARAMS(RAD_RANGE("M", 1, part), RAD_INT("n", 1),
                                                     RAD_STR("dtype", "i32"),
                                                     RAD_F64("value", 0.0)),
                                          RAD_NOWEIGHTS),
                                {}, { w.len_part });
                if (op_pad_slots && op_pad_len) {
                    op_gather_slots = rw(b, gs, { w.slots_part }, { w.slots });
                    op_gather_len   = rw(b, gl, { w.len_part }, { w.length });
                    RAD_ARCH_TRY(rad_op_writes(b, op_select, RAD_BUFS(w.slots_part, w.len_part)));
                }
            }
        }

        /* 6. The attention over the selected slots (§3), then wo. The query heads are this rank's
         * columns of qkv, read in place. */
        if (prune) {
            op_sel_q = rw(b, RAD_OP(b, "gather_rows",
                                    RAD_PARAMS(RAD_RANGE("M", 1, g.max_seqs), RAD_INT("n", local_q),
                                               RAD_STR("dtype", "bf16")),
                                    RAD_NOWEIGHTS),
                          { w.qkv }, { q_pruned });
            if (!op_sel_q) return RAD_E_INVAL;
        }
        fuse_attn_q = !g.w_bf16 && w.attn.q8_fed && w.attn.q8_rot &&
                      w.attn.cq() && w.attn.cs() &&
                      (w.attn.cg() == RAD_SCALE_GROUP || w.attn.cg() == RAD_I8_GROUP_WIDE);
        op_attn = rw(b, RAD_OP(b, "mqa_attn_sparse",
                               RAD_PARAMS(RAD_RANGE("M", 1, T), RAD_INT("heads", heads_all / g.world),
                                          RAD_INT("head_dim", kHeadDim),
                                          RAD_INT("block_size", core_bs), RAD_F64("scale", kScale),
                                          RAD_STR("dtype", "bf16"),
                                          RAD_STR("kv_dtype", core_kv_dtype)),
                               RAD_NOWEIGHTS),
                     { w.qkv, w.slots, w.length }, { w.attn.x });
        if (!op_attn) return RAD_E_INVAL;
        if (fuse_attn_q) RAD_ARCH_TRY(rad_op_writes(b, op_attn, RAD_BUFS(w.attn.cq(), w.attn.cs())));
        if (prune) RAD_ARCH_TRY(rad_op_reads(b, op_attn, RAD_BUFS(q_pruned)));
        /* The sliced scoring loop reuses the plane; keep the query codes and weights live to it. */
        RAD_ARCH_TRY(rad_op_reads(b, op_attn, RAD_BUFS(w.iqq, w.iqs, w.gate)));
        if (multi_chunk) RAD_ARCH_TRY(rad_op_reads(b, op_attn, RAD_BUFS(w.cu_step, w.cu_part)));
        if (w.row_iota) RAD_ARCH_TRY(rad_op_reads(b, op_attn, RAD_BUFS(w.row_iota)));
        if (!fuse_attn_q && w.attn.cq()) RAD_ARCH_TRY(attn_quant.declare(b, g, w.attn, local_q));
        RAD_ARCH_TRY(wo.declare(b, nm, g, wo_stem, embd, local_q,
                                RAD_SHARD_COL, wg, { nm.ckpt("%s.wo.weight", ckpt) }, w.attn,
                                w.out));
        if (g.world > 1 && cfg.reduce_out) {
            op_ar = decl_all_reduce(b, g, w.out);
            if (!op_ar) return RAD_E_INVAL;
        }
        caches = *out_caches;
        return RAD_OK;
    }

    /* The core store under the streaming ordering (core/kvstream/stage.h; the precedent is
     * AttnGatedQ::store_cache / ::store_kv and rad_block_ernie_dsa.h). A streamed group writes its
     * host mirror always and the ring slot only where the residency map names one; the stage wait
     * goes immediately before the store, and a staged pass also stores at block-id identity, which
     * is how the stage view is read. A cache-only pass (no attention) on a staged pass must not
     * touch VRAM at all, so it writes the new chunk into the host mirror only. */
    bool store_core(RadCtx* ctx, const RadKVGroupBatch* cb, int64_t T, bool cache_only) const {
        if (!cb->stream) {
            RAD_ISSUE_N(ctx, op_kv_store, T, bcol(w.qkv, local_q, kHeadDim, T),
                        bcol(w.qkv, local_q + kHeadDim, kHeadDim, T),
                        praw(cb->slot_mapping, RAD_I32, T), kv_cache(caches.core, layer));
            return true;
        }
        const KVStreamLayer L = kv_stream_layer(ctx, caches.core, layer, cb);
        if (!op_kv_store_stream || !L.host || L.blocks <= 0) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: the core KV group streams but this build "
                               "declared no kv_store_streamed row to write its host mirror with");
            return false;
        }
        const bool mirror_only = cache_only && rad_kv_stage_layer(ctx, caches.core, cb, -1) != 0;
        const bool staged = !mirror_only && kv_stage_wait(ctx, caches.core, cb, layer);
        // Wait for every rank's stage copy before rank zero updates a shared page. Publish
        // after the writer's system fence, including the no-attention MTP history pass.
        if (w.shared) {
            RAD_ISSUE_N(ctx, op_marker, 1, brows(w.marker, 1));
            RAD_ISSUE_N(ctx, op_before, 4, brows(w.marker, 1), brows(w.publication, 4));
        }
        if (mirror_only) {
            RAD_ISSUE_N(ctx, op_kv_store_stream, T,
                        bcol(w.qkv, local_q, kHeadDim, T),
                        bcol(w.qkv, local_q + kHeadDim, kHeadDim, T),
                        praw(cb->slot_mapping, RAD_I32, T), kv_cache(caches.core, layer),
                        praw(L.res, RAD_I32, L.blocks),
                        praw2(L.host, RAD_U8, L.blocks, L.bbytes), RAD_NONE);
            if (w.shared) RAD_ISSUE_N(ctx, op_after, 4, brows(w.marker, 1), brows(w.publication, 4));
            return true;
        }
        RAD_ISSUE_N(ctx, op_kv_store_stream, T,
                    bcol(w.qkv, local_q, kHeadDim, T),
                    bcol(w.qkv, local_q + kHeadDim, kHeadDim, T),
                    praw(cb->slot_mapping, RAD_I32, T), kv_cache(caches.core, layer),
                    praw(L.res, RAD_I32, L.blocks),
                    praw2(L.host, RAD_U8, L.blocks, L.bbytes),
                    staged ? RAD_NONE : praw(L.slot_block, RAD_I32, L.slots));
        if (w.shared) RAD_ISSUE_N(ctx, op_after, 4, brows(w.marker, 1), brows(w.publication, 4));
        if (staged)
            RAD_ISSUE_N(ctx, op_kv_store, T, bcol(w.qkv, local_q, kHeadDim, T),
                        bcol(w.qkv, local_q + kHeadDim, kHeadDim, T),
                        praw(cb->slot_mapping, RAD_I32, T), kv_cache(caches.core, layer));
        return true;
    }

    /* The resolve between this layer's select and its attention, for ring passes only: a staged
     * pass reads block ids directly and never resolves, and a covered pass's ids ARE its slots.
     * `rows` is the selection's row count, which the pruned and tail variants narrow. */
    bool resolve_core(RadCtx* ctx, const RadKVGroupBatch* cb, int64_t rows) const {
        if (!cb->stream || rows <= 0 || cb->stream->covered) return true;
        if (kv_stage_layer(ctx, caches.core, cb, layer)) return true;
        const KVStreamLayer L = kv_stream_layer(ctx, caches.core, layer, cb);
        if (!op_resolve || !L.host || L.blocks <= 0 || L.slots <= 0) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: the core KV group streams but this build "
                               "declared no kv_resolve for its selection");
            return false;
        }
        kv_resolve_issue(ctx, op_resolve, L, brow_slice(w.slots, 0, rows, kTopk),
                         brow_slice(w.length, 0, rows, 1), caches.core, layer, rows);
        return true;
    }

    void store_index(RadCtx* ctx, const RadKVGroupBatch* ib, int64_t T, bool gate) const {
        const auto in = gate ? bcol(w.kw, kIdxDim, idx_heads, T) : RAD_NONE;
        const auto out = gate ? brows(w.gate, T) : RAD_NONE;
        if (w.striped) {
            RAD_ISSUE_N(ctx, op_idx_store, T, bcol(w.kw, 0, kIdxDim, T), RAD_NONE,
                        praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer),
                        RAD_W(w_kn_w), RAD_W(w_kn_b), in, out, brows(w.local_map, T));
        } else {
            RAD_ISSUE_N(ctx, op_idx_store, T, bcol(w.kw, 0, kIdxDim, T), RAD_NONE,
                        praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer),
                        RAD_W(w_kn_w), RAD_W(w_kn_b), in, out);
        }
    }

    bool split_keys(int64_t rows, int64_t cols) const {
        return w.distributed && rows <= kDecodeRows && cols >= 65536 && cols % 64 == 0;
    }
    bool split_rows(int64_t rows, int64_t cols) const {
        return w.distributed && !is_flash_geom(g) && rows == kPrefillRows && cols >= 16384;
    }

    // Only the best K candidates from each rank can be in the global top K.
    // Contiguous quarters can be merged directly in rank order. Cyclic stripes
    // must first restore logical order for the stock selector's tie breaking.
    void key_select(RadCtx* ctx, const RadKVGroupBatch* cb, const RadKVGroupBatch* ib,
                    int64_t first, int64_t rows, int64_t seqs, RadOperand pos, RadOperand cu,
                    RadOperand gate) const {
        const int64_t pages = ib->block_table_pitch;
        const int64_t cols = pages * kKvBlock;
        RAD_ISSUE_N(ctx, op_candidates, rows,
                    brow_slice(w.iqq, first * idx_heads, rows * idx_heads, kIdxDim),
                    brow_slice(w.iqs, first * idx_heads, rows * idx_heads, 1),
                    gate, kv_cache(caches.index, layer),
                    praw2(ib->block_table, RAD_I32, seqs, pages), pos, cu,
                    brows(w.scores, rows * (cols / 4)), brows(w.pairs, rows),
                    brows(w.local_map, rows), brows(w.local_len, rows),
                    bcol(w.logical_bt, 0, w.striped ? pages : pages / 4, seqs));
        RAD_ISSUE_N(ctx, op_gather, rows * 2 * kTopk, brows(w.pairs, rows), brows(w.gathered, 4 * rows));
        if (w.distributed) {
            RAD_ISSUE_N(ctx, op_merge, rows, brows(w.gathered, 4 * rows),
                        praw2(cb->block_table, RAD_I32, seqs, cb->block_table_pitch), pos, cu,
                        brow_slice(w.slots, first, rows, kTopk), brow_slice(w.length, first, rows, 1));
            return;
        }
        RAD_ISSUE_N(ctx, op_merge, rows, brows(w.gathered, 4 * rows), brows(w.scores, rows * cols));
        RAD_ISSUE_N(ctx, op_select, rows, brows(w.scores, rows * cols),
                    praw2(cb->block_table, RAD_I32, seqs, cb->block_table_pitch), pos, cu,
                    brow_slice(w.slots, first, rows, kTopk), brow_slice(w.length, first, rows, 1));
    }

    void key_select(RadCtx* ctx, const RadKVGroupBatch* cb, const RadKVGroupBatch* ib,
                    int64_t first, int64_t rows, int64_t seqs, RadOperand pos, RadOperand cu) const {
        key_select(ctx, cb, ib, first, rows, seqs, pos, cu,
                   brow_slice(w.gate, first, rows, idx_heads));
    }

    void row_select(RadCtx* ctx, const RadKVGroupBatch* cb, const RadKVGroupBatch* ib,
                    int64_t first, int64_t seqs, const int32_t* positions, RadOperand cu) const {
        constexpr int64_t T = kPrefillRows, R = T / 4;
        const int64_t pages = ib->block_table_pitch;
        const auto scores = brows(w.scores, R * pages * kKvBlock);
        RAD_ISSUE_N(ctx, op_row_score, R,
                    brow_slice(w.iqq, first * idx_heads, T * idx_heads, kIdxDim),
                    brow_slice(w.iqs, first * idx_heads, T * idx_heads, 1),
                    brow_slice(w.gate, first, T, idx_heads), kv_cache(caches.index, layer),
                    praw2(ib->block_table, RAD_I32, seqs, pages), praw(positions, RAD_I32, T), cu,
                    scores, brows(w.row_cu, seqs + 1));
        RAD_ISSUE_N(ctx, op_row_select, R, scores,
                    praw2(cb->block_table, RAD_I32, seqs, cb->block_table_pitch),
                    praw(positions + g.rank * R, RAD_I32, R), brows(w.row_cu, seqs + 1),
                    brows(w.row_slots, R), brows(w.row_lengths, R));
        RAD_ISSUE_N(ctx, op_row_ids, R*kTopk, brows(w.row_slots, R), brow_slice(w.slots, first, T, kTopk));
        RAD_ISSUE_N(ctx, op_row_len, R, brows(w.row_lengths, R), brow_slice(w.length, first, T, 1));
    }

    void step(RadCtx* ctx, const RadBatch* batch) const {
        if (!ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok, S = batch->n_seq;
        const RadKVGroupBatch* cb = kv_batch(batch, caches.core);
        const RadKVGroupBatch* ib = kv_batch(batch, caches.index);
        if (!cb || !ib || !cb->slot_mapping || !ib->slot_mapping || !cb->block_table ||
            !ib->block_table || cb->block_table_pitch < 1 || ib->block_table_pitch < 1 ||
            !batch->positions || !batch->cu_seqlens) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: missing core/index KV batch or sequence bounds");
            return;
        }
        /* The indexer group is dense_read and stays resident; only the core group streams. */
        if (ib->stream) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: the indexer KV group does not stream");
            return;
        }
        if (T > score_rows && S > 1 && (!op_cu_fill || !op_cu_add0 || !op_cu_add || S > g.max_seqs)) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: multi-sequence chunking exceeds declared max_seqs");
            return;
        }

        /* Both block tables span the same token range in their own page units: the indexer at
         * kKvBlock, the core at core_bs (one token on the streamed path). */
        const int64_t live_cols = ib->block_table_pitch * kKvBlock;
        if (live_cols != cb->block_table_pitch * core_bs || live_cols > score_cols) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: block table pitch mismatch or exceeds max_ctx");
            return;
        }
        const bool take_all = (live_cols <= kTopk);
        const bool use_split_keys = split_keys(T, live_cols);
        const bool row_shard = !w.striped &&
                               (!w.distributed || (is_flash_geom(g) && !use_split_keys)) &&
                               op_gather_slots && op_gather_len &&
                               !take_all && T >= row_shard_min() &&
                               (S == 1 || (op_row_iota && op_cu_sub && S <= g.max_seqs));

        /* 1-2. q | k | v, and K, V into the core cache before anything reads it. */
        qkv.step(ctx, w.in, w.qkv, T);
        if (!store_core(ctx, cb, T, false)) return;

        if (row_shard) {
            const int64_t R  = shard_run_rows(T);
            const int64_t r0 = (int64_t)g.rank * R;
            /* rn == 0 (r0 >= T) is possible once the threshold is 4: this rank owns no rows.
             * Skip only the per-rank q-norm/iq/gate/score/select work; the replicated indexer
             * key store stays full-T and BOTH all_gathers below are still issued in lockstep so
             * TP4 never deadlocks. Stale slots_part/len_part words gather into slots[>= T],
             * which the attention (T rows) never reads. */
            const int64_t rn = std::max<int64_t>(0, std::min(R, T - r0));
            if (rn > 0) {
                /* 3. Indexer query for this rank's rows [r0, r0 + rn) only. */
                RAD_ISSUE_N(ctx, op_qnorm, rn, brow_slice(w.in.x, r0, rn, g.n_embd),
                            RAD_W(w_qn_w), RAD_W(w_qn_b), brows(w.qin.x, rn));
                qin_quant.step(ctx, rn);
                idx_wq_b.step(ctx, w.qin, w.iq, rn);
                RAD_ISSUE_N(ctx, op_iqq, rn * idx_heads, brows(w.iq, rn),
                            brows(w.iqq, rn * idx_heads), brows(w.iqs, rn * idx_heads));
            }
            /* 4. Indexer key cache stays full T on every rank; gate only this rank's rows. */
            idx_wkw.step(ctx, w.in, w.kw, T);
            RAD_ISSUE_N(ctx, op_idx_store, T, bcol(w.kw, 0, kIdxDim, T), RAD_NONE,
                        praw(ib->slot_mapping, RAD_I32, T), kv_cache(caches.index, layer),
                        RAD_W(w_kn_w), RAD_W(w_kn_b), RAD_NONE, RAD_NONE);
            if (rn > 0) {
                RAD_ISSUE_N(ctx, op_gate, rn,
                            bcol_at(w.kw, r0, kIdxDim + idx_heads, kIdxDim, idx_heads, rn),
                            brows(w.gate, rn));
                /* 5. Score & select this rank's rows (with L3 slicing), then all_gather below. */
                const int64_t score_floats = score_rows * score_cols;
                const int64_t cap_rows = std::max<int64_t>(score_rows, score_floats / live_cols);
                const int64_t l3_floats = kScoreL3Bytes / (int64_t)sizeof(float);
                const int64_t l3_rows = std::max<int64_t>(
                    kScoreSliceAlign, (l3_floats / live_cols) & ~(kScoreSliceAlign - 1));
                const int64_t pack_rows =
                    std::min<int64_t>(rn, std::min<int64_t>(cap_rows, l3_rows));
                if (S > 1 && (r0 > 0 || pack_rows < rn))
                    RAD_ISSUE_N(ctx, op_row_iota, r0 + rn, brows(w.row_iota, r0 + rn));
                for (int64_t s0 = 0; s0 < rn; s0 += pack_rows) {
                    const int64_t sn = std::min(pack_rows, rn - s0);
                    const int64_t off = r0 + s0;
                    if (S > 1 && off > 0)
                        RAD_ISSUE_N(ctx, op_cu_sub, S + 1, praw(batch->cu_seqlens, RAD_I32, S + 1),
                                    brow_slice(w.row_iota, off, 1, 1), brows(w.cu_part, S + 1));
                    const RadOperand cu_opd = (S > 1 && off > 0)
                        ? brows(w.cu_part, S + 1)
                        : praw(batch->cu_seqlens, RAD_I32, S + 1);
                    const RadOperand sc = brows(w.scores, sn * live_cols);
                    RAD_ISSUE_N(ctx, op_score, sn,
                                brow_slice(w.iqq, s0 * idx_heads, sn * idx_heads, kIdxDim),
                                brow_slice(w.iqs, s0 * idx_heads, sn * idx_heads, 1),
                                brow_slice(w.gate, s0, sn, idx_heads), kv_cache(caches.index, layer),
                                praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                praw(batch->positions + off, RAD_I32, sn), cu_opd, sc, RAD_NONE);
                    RAD_ISSUE_N(ctx, op_select, sn, sc,
                                praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                                praw(batch->positions + off, RAD_I32, sn), cu_opd,
                                brow_slice(w.slots_part, s0, sn, kTopk),
                                brow_slice(w.len_part, s0, sn, 1));
                }
            }
            /* Fill unowned rows [rn, R) before gathering (covers rn == 0 and partial rn < R),
             * then issue both collectives unconditionally: every rank must arrive here in
             * lockstep or TP4 deadlocks. */
            if (rn < R) {
                RAD_ISSUE_N(ctx, op_pad_slots, R - rn, brow_slice(w.slots_part, rn, R - rn, kTopk));
                RAD_ISSUE_N(ctx, op_pad_len, R - rn, brow_slice(w.len_part, rn, R - rn, 1));
            }
            RAD_ISSUE_N(ctx, op_gather_slots, R * kTopk, brows(w.slots_part, R),
                        brows(w.slots, 4 * R));
            RAD_ISSUE_N(ctx, op_gather_len, R, brows(w.len_part, R), brows(w.length, 4 * R));
        } else {
            /* 3. Indexer query (skipped when live_cols <= kTopk: every causal key fits in top-k). */
            if (!take_all) {
                RAD_ISSUE_N(ctx, op_qnorm, T, brows(w.in.x, T), RAD_W(w_qn_w), RAD_W(w_qn_b),
                            brows(w.qin.x, T));
                qin_quant.step(ctx, T);
                idx_wq_b.step(ctx, w.qin, w.iq, T);
                RAD_ISSUE_N(ctx, op_iqq, T * idx_heads, brows(w.iq, T), brows(w.iqq, T * idx_heads),
                            brows(w.iqs, T * idx_heads));
            }

            /* 4. Indexer key into its cache (always populated for future longer steps), and gate. */
            idx_wkw.step(ctx, w.in, w.kw, T);
            store_index(ctx, ib, T, !take_all);

            /* 5. Score and select: when live_cols <= kTopk, select emits all causal slots directly
             * without scoring. Otherwise pack rows tightly into the flat 1D score buffer using
             * live_cols, capped to kScoreL3Bytes so scores stay L3-resident between score and select. */
            if (take_all) {
                RAD_ISSUE_N(ctx, op_select, T, RAD_NONE,
                            praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                            praw(batch->positions, RAD_I32, T),
                            praw(batch->cu_seqlens, RAD_I32, S + 1), brows(w.slots, T),
                            brows(w.length, T));
            } else {
                const int64_t score_floats = score_rows * score_cols;
                const int64_t cap_rows = std::max<int64_t>(score_rows, score_floats / live_cols);
                const int64_t l3_floats = kScoreL3Bytes / (int64_t)sizeof(float);
                const int64_t l3_rows = std::max<int64_t>(
                    kScoreSliceAlign, (l3_floats / live_cols) & ~(kScoreSliceAlign - 1));
                const int64_t pack_rows = std::min<int64_t>(T, std::min<int64_t>(cap_rows, l3_rows));
                const int64_t single_lim = S > 1 ? std::max<int64_t>(score_rows, pack_rows) : pack_rows;
                const bool split_prefill = w.distributed && !is_flash_geom(g) &&
                                           T >= kPrefillRows && live_cols >= 16384;
                if ((w.striped && T <= score_rows) || split_keys(T, live_cols)) {
                    key_select(ctx, cb, ib, 0, T, S, praw(batch->positions, RAD_I32, T),
                               praw(batch->cu_seqlens, RAD_I32, S + 1));
                } else if (split_rows(T, live_cols)) {
                    row_select(ctx, cb, ib, 0, S, batch->positions,
                               praw(batch->cu_seqlens, RAD_I32, S + 1));
                } else if (!w.striped && !split_prefill && T <= single_lim) {
                    const RadOperand sc = brows(w.scores, T * live_cols);
                    RAD_ISSUE_N(ctx, op_score, T, brows(w.iqq, T * idx_heads), brows(w.iqs, T * idx_heads),
                                brows(w.gate, T), kv_cache(caches.index, layer),
                                praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                praw(batch->positions, RAD_I32, T),
                                praw(batch->cu_seqlens, RAD_I32, S + 1), sc, RAD_NONE);
                    RAD_ISSUE_N(ctx, op_select, T, sc,
                                praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                                praw(batch->positions, RAD_I32, T),
                                praw(batch->cu_seqlens, RAD_I32, S + 1), brows(w.slots, T),
                                brows(w.length, T));
                } else {
                    const int64_t step_rows = S > 1 || w.striped || split_prefill ? score_rows : pack_rows;
                    if (S > 1) RAD_ISSUE_N(ctx, op_cu_fill, 1, brows(w.cu_step, 1));
                    for (int64_t r0 = 0; r0 < T; r0 += step_rows) {
                        const int64_t rn = std::min(step_rows, T - r0);
                        if (S > 1 && r0 > 0) {
                            const bool first_shift = (r0 == step_rows);
                            const RadOperand cu_src = first_shift ? praw(batch->cu_seqlens, RAD_I32, S + 1)
                                                                  : brows(w.cu_part, S + 1);
                            RAD_ISSUE_N(ctx, first_shift ? op_cu_add0 : op_cu_add, S + 1, cu_src,
                                        brows(w.cu_step, 1), brows(w.cu_part, S + 1));
                        }
                        const RadOperand cu_opd = (S > 1 && r0 > 0)
                            ? brows(w.cu_part, S + 1)
                            : praw(batch->cu_seqlens, RAD_I32, S + 1);
                        if (split_rows(rn, live_cols)) {
                            row_select(ctx, cb, ib, r0, S, batch->positions + r0, cu_opd);
                            continue;
                        }
                        if (w.striped) {
                            key_select(ctx, cb, ib, r0, rn, S, praw(batch->positions + r0, RAD_I32, rn),
                                       cu_opd);
                            continue;
                        }
                        const RadOperand sc = brows(w.scores, rn * live_cols);
                        RAD_ISSUE_N(ctx, op_score, rn,
                                    brow_slice(w.iqq, r0 * idx_heads, rn * idx_heads, kIdxDim),
                                    brow_slice(w.iqs, r0 * idx_heads, rn * idx_heads, 1),
                                    brow_slice(w.gate, r0, rn, idx_heads), kv_cache(caches.index, layer),
                                    praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                                    praw(batch->positions + r0, RAD_I32, rn), cu_opd, sc, RAD_NONE);
                        RAD_ISSUE_N(ctx, op_select, rn, sc,
                                    praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                                    praw(batch->positions + r0, RAD_I32, rn), cu_opd,
                                    brow_slice(w.slots, r0, rn, kTopk), brow_slice(w.length, r0, rn, 1));
                    }
                }
            }
        }

        /* 5b. Ring passes resolve the selection's block ids to ring slots between select and
         * attention; a staged pass reads block ids directly and a covered pass's ids are slots. */
        if (!resolve_core(ctx, cb, T)) return;

        /* 6. Attention, wo, and the reduction. */
        if (fuse_attn_q) {
            RAD_ISSUE_N(ctx, op_attn, T, bcol(w.qkv, 0, local_q, T), kv_cache(caches.core, layer),
                        brows(w.slots, T), brows(w.length, T), brows(w.attn.x, T),
                        brows(w.attn.cq(), T), brows(w.attn.cs(), T));
        } else {
            RAD_ISSUE_N(ctx, op_attn, T, bcol(w.qkv, 0, local_q, T), kv_cache(caches.core, layer),
                        brows(w.slots, T), brows(w.length, T), brows(w.attn.x, T));
            attn_quant.step(ctx, T);
        }
        if (cb->stream) kv_stage_next(ctx, caches.core, layer);
        wo.step(ctx, w.attn, w.out, T);
        if (op_ar) RAD_ISSUE_N(ctx, op_ar, T * g.n_embd, brows(w.out, T), RAD_NONE);
    }

    /* Cache-only pass for MTP history chunks with no proposal rows (n_draft_out == 0): populates
     * both core K/V and indexer K caches for all T tokens and skips Q-indexer, score, select,
     * attention, wo, and the output all-reduce. */
    void step_kv_only(RadCtx* ctx, const RadBatch* batch) const {
        if (!ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok;
        const RadKVGroupBatch* cb = kv_batch(batch, caches.core);
        const RadKVGroupBatch* ib = kv_batch(batch, caches.index);
        if (!cb || !ib || !cb->slot_mapping || !ib->slot_mapping) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: missing core/index KV batch");
            return;
        }
        if (ib->stream) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: the indexer KV group does not stream");
            return;
        }
        qkv.step(ctx, w.in, w.qkv, T);
        /* No attention launch on this pass, so no resolve and no stage-next: on a staged pass
         * store_core writes the new chunk into the host mirror only. */
        if (!store_core(ctx, cb, T, true)) return;
        idx_wkw.step(ctx, w.in, w.kw, T);
        store_index(ctx, ib, T, false);
    }

    /* Single-sequence MTP history pass with one proposal row at T - 1 (final prefill chunk or C1
     * verify): populates KV and index caches for all T rows, then runs scoring, selection, sparse
     * attention, wo, and AR for row T - 1 alone, writing its branch output to w.out[0]. */
    void step_history_tail1(RadCtx* ctx, const RadBatch* batch) const {
        if (!ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok;
        const RadKVGroupBatch* cb = kv_batch(batch, caches.core);
        const RadKVGroupBatch* ib = kv_batch(batch, caches.index);
        if (!cb || !ib || !cb->slot_mapping || !ib->slot_mapping || !cb->block_table ||
            !ib->block_table || cb->block_table_pitch < 1 || ib->block_table_pitch < 1 ||
            !batch->positions || !batch->cu_seqlens) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: missing core/index KV batch or sequence bounds");
            return;
        }
        const int64_t live_cols = ib->block_table_pitch * kKvBlock;
        if (live_cols != cb->block_table_pitch * core_bs || live_cols > score_cols) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: block table pitch mismatch or exceeds max_ctx");
            return;
        }
        if (ib->stream) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: the indexer KV group does not stream");
            return;
        }
        const bool take_all = (live_cols <= kTopk);
        const int64_t last = T - 1;
        /* Follow declaration order (qkv -> q-indexer -> kw/index-store -> gate -> score/select ->
         * attn) so transient scratch buffers (qin, iq, kw) never violate arena liveness. */
        qkv.step(ctx, w.in, w.qkv, T);
        if (!store_core(ctx, cb, T, false)) return;
        if (!take_all) {
            RAD_ISSUE_N(ctx, op_qnorm, 1, brow_slice(w.in.x, last, 1, g.n_embd), RAD_W(w_qn_w),
                        RAD_W(w_qn_b), brows(w.qin.x, 1));
            qin_quant.step(ctx, 1);
            idx_wq_b.step(ctx, w.qin, w.iq, 1);
            RAD_ISSUE_N(ctx, op_iqq, idx_heads, brows(w.iq, 1), brows(w.iqq, idx_heads),
                        brows(w.iqs, idx_heads));
        }
        idx_wkw.step(ctx, w.in, w.kw, T);
        store_index(ctx, ib, T, false);
        const RadOperand pos1 = praw(batch->positions + last, RAD_I32, 1);
        const RadOperand cu1  = praw(batch->cu_seqlens, RAD_I32, 2);
        if (take_all) {
            RAD_ISSUE_N(ctx, op_select, 1, RAD_NONE,
                        praw2(cb->block_table, RAD_I32, 1, cb->block_table_pitch),
                        pos1, cu1, brows(w.slots, 1), brows(w.length, 1));
        } else {
            RAD_ISSUE_N(ctx, op_gate, 1, bcol_at(w.kw, last, kIdxDim + idx_heads, kIdxDim, idx_heads, 1),
                        brows(w.gate, 1));
            if (w.striped || split_keys(1, live_cols)) {
                key_select(ctx, cb, ib, 0, 1, 1, pos1, cu1);
            } else {
                const RadOperand sc = brows(w.scores, live_cols);
                RAD_ISSUE_N(ctx, op_score, 1, brows(w.iqq, idx_heads), brows(w.iqs, idx_heads),
                            brows(w.gate, 1), kv_cache(caches.index, layer),
                            praw2(ib->block_table, RAD_I32, 1, ib->block_table_pitch),
                            pos1, cu1, sc, RAD_NONE);
                RAD_ISSUE_N(ctx, op_select, 1, sc,
                            praw2(cb->block_table, RAD_I32, 1, cb->block_table_pitch),
                            pos1, cu1, brows(w.slots, 1), brows(w.length, 1));
            }
        }
        if (!resolve_core(ctx, cb, 1)) return;
        if (fuse_attn_q) {
            RAD_ISSUE_N(ctx, op_attn, 1,
                        bcol_at(w.qkv, last, local_q + 2 * kHeadDim, 0, local_q, 1),
                        kv_cache(caches.core, layer), brows(w.slots, 1), brows(w.length, 1),
                        brows(w.attn.x, 1), brows(w.attn.cq(), 1), brows(w.attn.cs(), 1));
        } else {
            RAD_ISSUE_N(ctx, op_attn, 1,
                        bcol_at(w.qkv, last, local_q + 2 * kHeadDim, 0, local_q, 1),
                        kv_cache(caches.core, layer), brows(w.slots, 1), brows(w.length, 1),
                        brows(w.attn.x, 1));
            attn_quant.step(ctx, 1);
        }
        if (cb->stream) kv_stage_next(ctx, caches.core, layer);
        wo.step(ctx, w.attn, w.out, 1);
        if (op_ar) RAD_ISSUE_N(ctx, op_ar, g.n_embd, brows(w.out, 1), RAD_NONE);
    }

    /* Whether a multi-sequence history pass can prune scoring, selection, attention and wo from T
     * rows down to S rows: one proposal row per sequence in sequence order (n_draft_out == n_seq,
     * where draft_out_ids[s] is sequence s's last row at position seqused[s] - 1) and all S rows
     * fit in one score plane slice when indexing is active. */
    bool can_prune_history(const RadBatch* batch) const {
        if (!batch || !op_cu_iota || !op_pos_sub || !op_sel_in || !op_sel_kw || !op_sel_q)
            return false;
        if (prune_fused_gate && (!op_sel_gate || !gate_pruned)) return false;
        if (batch->draft_pass >= 0 || batch->n_seq <= 1 || batch->n_draft_out != batch->n_seq ||
            batch->n_tok <= batch->n_seq || batch->n_seq > g.max_seqs || !batch->draft_out_ids)
            return false;
        const RadKVGroupBatch* cb = kv_batch(batch, caches.core);
        const RadKVGroupBatch* ib = kv_batch(batch, caches.index);
        if (!cb || !ib || !cb->seqused || !cb->block_table || !ib->block_table ||
            cb->block_table_pitch < 1 || ib->block_table_pitch < 1)
            return false;
        const int64_t live_cols = ib->block_table_pitch * kKvBlock;
        if (live_cols != cb->block_table_pitch * core_bs || live_cols > score_cols) return false;
        if (live_cols > kTopk) {
            const int64_t score_floats = score_rows * score_cols;
            const int64_t pack_rows = std::min<int64_t>(
                batch->n_tok, std::max<int64_t>(score_rows, score_floats / live_cols));
            if (batch->n_seq > pack_rows || (w.striped && batch->n_seq > score_rows)) return false;
        }
        return true;
    }

    /* Multi-sequence MTP history pass with one proposal row per sequence (n_draft_out == n_seq,
     * S > 1, T > S): populates KV and index caches for all T rows, then runs scoring, selection,
     * sparse attention, wo, and optional AR for the S proposal rows alone into w.out[0..S-1]. */
    void step_history_pruned(RadCtx* ctx, const RadBatch* batch) const {
        if (!ctx || !batch || batch->n_tok < 1) return;
        const int64_t T = batch->n_tok, S = batch->n_seq;
        const RadKVGroupBatch* cb = kv_batch(batch, caches.core);
        const RadKVGroupBatch* ib = kv_batch(batch, caches.index);
        if (!cb || !ib || !cb->slot_mapping || !ib->slot_mapping || !cb->block_table ||
            !ib->block_table || !cb->seqused || cb->block_table_pitch < 1 ||
            ib->block_table_pitch < 1 || !batch->draft_out_ids) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: missing core/index KV batch or proposal rows");
            return;
        }
        const int64_t live_cols = ib->block_table_pitch * kKvBlock;
        if (live_cols != cb->block_table_pitch * core_bs || live_cols > score_cols) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: block table pitch mismatch or exceeds max_ctx");
            return;
        }
        if (ib->stream) {
            rad_step_fail(ctx, "mistrallarge5 sdsa: the indexer KV group does not stream");
            return;
        }
        const bool take_all = (live_cols <= kTopk);
        const RadOperand ids = praw(batch->draft_out_ids, RAD_I32, S);
        /* Follow declaration order (qkv -> q-indexer -> kw/index-store -> gate -> cu/pos ->
         * score/select -> attn) so every transient buffer stays within its planned live range. */
        qkv.step(ctx, w.in, w.qkv, T);
        if (!store_core(ctx, cb, T, false)) return;
        if (!take_all) {
            RAD_ISSUE_N(ctx, op_sel_in, S, brows(w.in.x, T), ids, brows(w.out, S));
            RAD_ISSUE_N(ctx, op_qnorm, S, brows(w.out, S), RAD_W(w_qn_w), RAD_W(w_qn_b),
                        brows(w.qin.x, S));
            qin_quant.step(ctx, S);
            idx_wq_b.step(ctx, w.qin, w.iq, S);
            RAD_ISSUE_N(ctx, op_iqq, S * idx_heads, brows(w.iq, S), brows(w.iqq, S * idx_heads),
                        brows(w.iqs, S * idx_heads));
        }
        idx_wkw.step(ctx, w.in, w.kw, T);
        /* Fused-gate path: store_index casts the head weights to f32 for all T rows (as step()
         * does) and the S proposal rows are gathered out of w.gate below, replacing the
         * bf16 sel_kw gather + cast pair with one f32 gather. */
        store_index(ctx, ib, T, prune_fused_gate && !take_all);
        RadOperand gate_s = brows(w.gate, S);
        if (!take_all) {
            if (prune_fused_gate) {
                RAD_ISSUE_N(ctx, op_sel_gate, S, brows(w.gate, T), ids, brows(gate_pruned, S));
                gate_s = brows(gate_pruned, S);
            } else {
                RAD_ISSUE_N(ctx, op_sel_kw, S, bcol(w.kw, kIdxDim, idx_heads, T), ids,
                            brows(kw_pruned, S));
                RAD_ISSUE_N(ctx, op_gate, S, brows(kw_pruned, S), brows(w.gate, S));
            }
        }
        /* Pruned cu_seqlens is [0, 1, ..., S] (one row per sequence), and each sequence's last
         * row sits at position seqused[s] - 1 (core cache is full, non-windowed). */
        RAD_ISSUE_N(ctx, op_cu_iota, S + 1, brows(w.cu_part, S + 1));
        RAD_ISSUE_N(ctx, op_pos_sub, S, praw(cb->seqused, RAD_I32, S),
                    brow_slice(w.cu_part, 1, 1, 1), brows(pos_pruned, S));
        const RadOperand pos_s = brows(pos_pruned, S);
        const RadOperand cu_s  = brows(w.cu_part, S + 1);
        if (take_all) {
            RAD_ISSUE_N(ctx, op_select, S, RAD_NONE,
                        praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                        pos_s, cu_s, brows(w.slots, S), brows(w.length, S));
        } else if (w.striped || split_keys(S, live_cols)) {
            key_select(ctx, cb, ib, 0, S, S, pos_s, cu_s, gate_s);
        } else {
            const RadOperand sc = brows(w.scores, S * live_cols);
            RAD_ISSUE_N(ctx, op_score, S, brows(w.iqq, S * idx_heads), brows(w.iqs, S * idx_heads),
                        gate_s, kv_cache(caches.index, layer),
                        praw2(ib->block_table, RAD_I32, S, ib->block_table_pitch),
                        pos_s, cu_s, sc, RAD_NONE);
            RAD_ISSUE_N(ctx, op_select, S, sc,
                        praw2(cb->block_table, RAD_I32, S, cb->block_table_pitch),
                        pos_s, cu_s, brows(w.slots, S), brows(w.length, S));
        }
        if (!resolve_core(ctx, cb, S)) return;
        RAD_ISSUE_N(ctx, op_sel_q, S, bcol(w.qkv, 0, local_q, T), ids, brows(q_pruned, S));
        if (fuse_attn_q) {
            RAD_ISSUE_N(ctx, op_attn, S, brows(q_pruned, S), kv_cache(caches.core, layer),
                        brows(w.slots, S), brows(w.length, S), brows(w.attn.x, S),
                        brows(w.attn.cq(), S), brows(w.attn.cs(), S));
        } else {
            RAD_ISSUE_N(ctx, op_attn, S, brows(q_pruned, S), kv_cache(caches.core, layer),
                        brows(w.slots, S), brows(w.length, S), brows(w.attn.x, S));
            attn_quant.step(ctx, S);
        }
        if (cb->stream) kv_stage_next(ctx, caches.core, layer);
        wo.step(ctx, w.attn, w.out, S);
        if (op_ar) RAD_ISSUE_N(ctx, op_ar, S * g.n_embd, brows(w.out, S), RAD_NONE);
    }
};

} // namespace arch
} // namespace rad
#endif
