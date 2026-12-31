/* bringup.cpp -- see bringup.h. */
#include "kvstream/bringup.h"

#include "device/device.h"
#include "engine_hostmem.h"
#include "kvstream/plan.h"

#include <algorithm>
#include <cstring>

namespace rad {

/* The ops whose only job is the host mirror or the ring. `kv_store` and the fused
 * `qk_norm_rope_gate_kv_store` serve resident groups too. */
static const char* const kStreamOnlyOps[] = {
    "kv_store_streamed",
    "qk_norm_rope_gate_kv_store_streamed",
    "kv_resolve",
};

bool kvstream_op_gated(const RadBuildCtx& ctx, const char* op) {
    if (!op) return false;
    if (ctx.kv_stream_ok != 0 && ctx.kv_resident_blocks > 0) return false; /* a ring is carved */
    for (const char* s : kStreamOnlyOps)
        if (std::strcmp(s, op) == 0) return true;
    return false;
}

int kvstream_configure(const Config& cfg, int64_t ctx, const std::vector<KVGroupInfo>& groups,
                       const Program& prog, KVStreamSetup* out) {
    *out = KVStreamSetup{};
    if (cfg.kv_resident <= 0) {
        /* The budget sizes a mirror, and with no ring there is none: every group stays a resident
         * pool sized by the card. */
        if (cfg.kv_host_tokens > 0)
            RAD_WARN("--kv-host-tokens %lld ignored: --kv-resident is off, so no KV group streams "
                     "and there is no host mirror to size",
                     (long long)cfg.kv_host_tokens);
        return RAD_OK;
    }
    /* On Flash-Next the group is `kv_attn`. The indexer's `kv_qsa_bkey` is full too, but qsa_score
     * reads it over the whole history every step, so it is dense-read and stays resident
     * (docs/KV-STREAMING.md §2). A model with only windowed groups has nothing to stream. */
    int32_t g = kv_stream_group(groups, &prog);
    /* With no streamed path anywhere, the widest full group is still chosen, so the warning below
     * can name it and the op it lacks. */
    if (g < 0) g = kv_stream_group(groups);
    if (g < 0) return RAD_OK;
    const KVGroupInfo& gi = groups[(size_t)g];
    const int64_t bs = gi.block_size > 0 ? gi.block_size : 1;
    /* A ring that covers the context is not a refusal: the group stays a resident pool. */
    RAD_TRY(kvstream_host_tokens_check(cfg, ctx));
    const KVStreamRing shape = kvstream_ring_shape(cfg, ctx, bs);
    out->asked_tokens   = cfg.kv_resident;
    out->context_tokens = ctx * cfg.max_seqs;
    out->group_name     = gi.name;
    out->ring_blocks    = shape.ring_blocks;
    out->ring_tokens    = shape.ring_blocks * bs;
    out->block_size     = bs;
    out->ctx_blocks     = shape.ctx_blocks;
    out->host_tokens    = shape.ctx_blocks * bs < out->context_tokens ? shape.ctx_blocks * bs : 0;
    if (!shape.streams()) {
        /* A ring that covers the budget but not the context: the group stays a resident pool sized
         * by the card, and the budget has nothing to size. */
        if (out->host_tokens > 0)
            RAD_WARN("--kv-host-tokens %lld ignored: the ring (--kv-resident %lld) covers it, so "
                     "group '%s' does not stream and stays a resident pool sized by the card; a "
                     "budget above the ring streams",
                     (long long)cfg.kv_host_tokens, (long long)cfg.kv_resident, gi.name.c_str());
        return RAD_OK;
    }
    /* Before anything is allocated: the group needs the ops its streamed path issues (KVStreamOps).
     * The gated attention (rad_block_attn_gated_q.h) and GLM-5.3's MLA block
     * (rad_block_glm_mla.h) declare both. Without them the flag is ignored and the configuration is
     * exactly the one without it. */
    const KVStreamOps ops = kvstream_ops(prog, &gi);
    if (!ops.streams()) {
        RAD_WARN("--kv-resident %lld ignored: architecture '%s' declares no %s for group '%s', "
                 "so the group stays resident",
                 (long long)cfg.kv_resident,
                 prog.meta.arch_id && *prog.meta.arch_id ? prog.meta.arch_id : "(unnamed)",
                 ops.missing(), gi.name.c_str());
        *out = KVStreamSetup{};
        return RAD_OK;
    }
    /* The streamed store has int8, rotated int4 / int6, bf16, E4M3 and validated FP8-DS rows;
     * this refuses a core dtype no architecture ships a full group in (f32, f16). U8 is admitted
     * only by the geometry check in kvstream_ops, not by a global opaque-row whitelist. */
    if (!(gi.decl.dtype == RAD_U8 && ops.fp8_ds) &&
        gi.decl.dtype != RAD_I8 && gi.decl.dtype != RAD_I4R && gi.decl.dtype != RAD_I6R &&
        gi.decl.dtype != RAD_BF16 && gi.decl.dtype != RAD_F8E4M3) {
        RAD_ERR("--kv-resident %lld: group '%s' has a %s cache, and the streamed store has int8, "
                "rotated int4 / int6, bf16, E4M3 and validated FP8-DS rows only; leave "
                "--kv-resident off",
                (long long)cfg.kv_resident, out->group_name.c_str(),
                rad_dtype_name(gi.decl.dtype));
        return RAD_E_INVAL;
    }
    KVStreamRing ring;
    kvstream_ring(cfg, ctx, bs, ops.sel_pitch, &ring, (int64_t)gi.layers.size(), ops.slots);
    if (ring.raised_blocks > 0) {
        /* The line names the floor that bound: one decode step's selection (a correctness bound) or
         * kStreamFloorTokens (a cost bound). */
        const int64_t asked_blocks = (out->asked_tokens + bs - 1) / bs;
        const int64_t step = kvstream_ceiling_blocks(cfg, ops.sel_pitch);
        if (ring.by_union && step > asked_blocks) {
            RAD_WARN("--kv-resident %lld raised to %lld tokens: one decode step can select %lld "
                     "blocks of %lld tokens (--max-num-seqs %lld x %lld rows x %lld), and the ring "
                     "must hold them",
                     (long long)out->asked_tokens, (long long)(ring.raised_blocks * bs),
                     (long long)step, (long long)bs,
                     (long long)(cfg.max_seqs > 0 ? cfg.max_seqs : 1),
                     (long long)(1 + (cfg.n_spec > 0 ? cfg.n_spec : 0)),
                     (long long)ops.sel_pitch);
        } else {
            RAD_WARN("--kv-resident %lld raised to %lld tokens: a ring under %lld tokens (%lld "
                     "blocks of %lld) misses more than it saves",
                     (long long)out->asked_tokens, (long long)(ring.raised_blocks * bs),
                     (long long)kStreamFloorTokens, (long long)ring.raised_blocks, (long long)bs);
        }
    }
    if (ring.free_blocks > 0)
        RAD_INFO("--kv-streaming: ring of group '%s' raised to %lld tokens (%lld blocks), the depth "
                 "its one-layer prefill stage (%lld blocks over %lld layers) already reserves in "
                 "vram_kv (no extra VRAM)",
                 gi.name.c_str(), (long long)(ring.free_blocks * bs), (long long)ring.free_blocks,
                 (long long)ring.ctx_blocks, (long long)gi.layers.size());
    /* The raised ring may cover the whole id space, which does not stream. */
    if (!ring.streams() && out->host_tokens > 0)
        RAD_WARN("--kv-host-tokens %lld ignored: the ring raised to %lld tokens covers it, so group "
                 "'%s' does not stream and stays a resident pool sized by the card",
                 (long long)cfg.kv_host_tokens, (long long)(ring.ring_blocks * bs),
                 gi.name.c_str());
    out->ring_blocks   = ring.ring_blocks;
    out->ring_tokens   = ring.ring_blocks * bs;
    out->raised_tokens = ring.raised_blocks > 0 ? ring.raised_blocks * bs : 0;
    out->raised_by_union = ring.raised_blocks > 0 && ring.by_union;
    out->group         = ring.streams() ? g : -1;
    /* Prefill takes the stage and never resolves: above `qsa_exact_to` a launch selects a chunk's
     * union, which no ring could hold. The stage is the group's id space one layer deep, addressed
     * by block id (kvstream/bind.h says which passes take it). */
    out->stage_blocks = ring.streams() ? ring.ctx_blocks : 0;
    return RAD_OK;
}

int kvstream_replica_owners(const std::vector<const Program*>& ranks, int32_t group,
                            bool exact, std::vector<int>* owners) {
    owners->clear();
    if (group < 0) return RAD_OK;  // A covering ring has no mirror.
    bool requested = false;
    for (const auto* p : ranks) {
        for (const auto& op : p->ops) {
            long long marker = -1;
            if (op.op == "kv_store_streamed" && op.base.get_i("mirror_rank", &marker) &&
                marker >= 0) requested = true;
        }
    }
    if (!requested) return RAD_OK;
    if (!exact || ranks.size() != 4 || (size_t)group >= ranks.front()->kv_groups.size()) {
        RAD_ERR("kv streaming: shared mirrors require four ranks and exact TP transfers");
        return RAD_E_INVAL;
    }
    const auto& base = ranks.front()->kv_groups[(size_t)group];
    const bool sdsa = base.name == "kv_sdsa_core";
    const bool qsa  = base.name == "kv_attn";
    if ((!sdsa && !qsa) || base.layers.empty()) return RAD_E_INVAL;
    const bool sdsa_i6r = sdsa && base.decl.dtype == RAD_I6R;
    const bool sdsa_i4r = sdsa && base.decl.dtype == RAD_I4R;
    const int64_t sdsa_row = sdsa_i6r ? 388 : sdsa_i4r ? 260 : 528;
    const char* const sdsa_kvd = sdsa_i6r ? "i6r" : sdsa_i4r ? "i4r" : "fp8_ds";
    const int64_t sdsa_hd = (sdsa_i4r || sdsa_i6r) ? 256 : 264;
    const uint32_t sdsa_dt = sdsa_i6r ? RAD_I6R : sdsa_i4r ? RAD_I4R : RAD_U8;
    for (int r = 0; r < 4; ++r) {
        const auto& p = *ranks[(size_t)r];
        if ((size_t)group >= p.kv_groups.size()) return RAD_E_INVAL;
        const auto& g = p.kv_groups[(size_t)group];
        // Equal byte counts alone say nothing about whether two shards encode the same heads.
        if (g.zero || g.name != base.name || g.layers != base.layers || g.dense_read ||
            g.decl.kind != RAD_KV_FULL || g.decl.n_head_kv != 1 ||
            g.bytes_per_block != (int64_t)g.layers.size() * (sdsa ? sdsa_row : 2064) ||
            (sdsa && (!g.replicated || g.block_size != 1 || g.decl.dtype != sdsa_dt ||
                      g.decl.head_dim != sdsa_hd)) ||
            (qsa && (g.n_head_all != 2 || g.head_off != r / 2 || g.block_size != 4 ||
                     g.decl.dtype != RAD_I8 || g.decl.head_dim != 256))) {
            RAD_ERR("kv streaming: rank %d has an incompatible shared mirror layout", r);
            return RAD_E_INVAL;
        }
        bool store = false;
        for (const auto& op : p.ops) {
            if (op.op == "qk_norm_rope_gate_kv_store_streamed") return RAD_E_INVAL;
            if (op.op != "kv_store_streamed") continue;
            long long marker = -1, heads = 0, dim = 0, bs = 0;
            const char* dtype = op.base.get_s("kv_dtype");
            if (!op.base.get_i("mirror_rank", &marker) || marker != r || op.bands.empty() ||
                !op.base.get_i("head_dim", &dim) || dim != 256 ||
                !op.base.get_i("n_head_kv", &heads) || heads != 1 ||
                !op.base.get_i("block_size", &bs) || bs != g.block_size ||
                !dtype || std::strcmp(dtype, sdsa ? sdsa_kvd : "i8") != 0) {
                RAD_ERR("kv streaming: inconsistent shared mirror declarations on rank %d", r);
                return RAD_E_INVAL;
            }
            for (const auto& band : op.bands) {
                const auto* row = band.dom[RAD_DOMAIN_DEVICE].row;
                if (!row || !row->info || !(row->info->capabilities & RAD_KERNEL_CAP_SHARED_KV_WRITER)) {
                    RAD_ERR("kv streaming: rank %d has no shared-mirror device writer", r);
                    return RAD_E_UNSUPPORTED;
                }
            }
            store = true;
        }
        if (!store) return RAD_E_INVAL;
    }
    *owners = sdsa ? std::vector<int>{0,0,0,0} : std::vector<int>{0,0,2,2};
    return RAD_OK;
}

void kvstream_host_add(KVStreamHostUse* use, const KVManager& kv) {
    const KVStreamCost c = kv.stream_cost();
    use->sum.groups     += c.groups;
    use->sum.host_bytes += c.host_bytes;
    use->sum.map_bytes  += c.map_bytes;
    use->max_rank_bytes = std::max(use->max_rank_bytes, c.host_bytes);
}

int kvstream_host_gate(const KVStreamHostUse& use, int n_ranks, int64_t still, int64_t headroom) {
    if (use.sum.host_bytes <= 0) return RAD_OK;
    std::string why;
    if (lockable_room(use.sum.host_bytes, still, headroom, false, &why)) return RAD_OK;
    RAD_ERR("kv streaming: the host mirror for %lld streamed KV group(s) needs up to %s of "
            "pinned host memory a rank (%s over %d ranks), and %s. It holds one full context a "
            "sequence, or --kv-host-tokens in all: set or lower --kv-host-tokens, lower "
            "--max-model-len or --max-num-seqs, or set --kv-resident 0 (--host-pool-mib sizes "
            "the experts' tier, not this one)",
            (long long)use.sum.groups, humanb(use.max_rank_bytes).c_str(),
            humanb(use.sum.host_bytes).c_str(), n_ranks, why.c_str());
    return RAD_E_NOMEM;
}

int kvstream_fill(KVManager& kv) {
    /* After the carve, which backs an elastic pool's range; drained before the first pass reads the
     * maps. */
    RadStream st = nullptr;
    int rc = rad_stream_create(&st, 0);
    if (rc == RAD_OK) rc = kv.init_stream(st);
    if (rc == RAD_OK) rc = rad_stream_sync(st);
    rad_stream_destroy(st);
    return rc;
}

void kvstream_report(const KVStreamSetup& s, const KVStreamHostUse& host, int n_ranks) {
    const int64_t flag = s.raised_tokens > 0 ? s.raised_tokens : s.asked_tokens;
    if (s.raised_tokens > 0 && s.block_size > 0)
        RAD_INFO("kv streaming: --kv-resident %lld became %lld tokens (%lld -> %lld blocks of "
                 "%lld tokens), %s",
                 (long long)s.asked_tokens, (long long)s.raised_tokens,
                 (long long)((s.asked_tokens + s.block_size - 1) / s.block_size),
                 (long long)(s.raised_tokens / s.block_size), (long long)s.block_size,
                 s.raised_by_union ? "the blocks one decode step can select"
                                   : "the floor below which misses cost more than the ring saves");
    if (host.sum.groups > 0) {
        const std::string holds =
            s.host_tokens > 0
                ? fmt("%lld tokens shared by every sequence (--kv-host-tokens) of the %lld at "
                      "full length", (long long)s.host_tokens, (long long)s.context_tokens)
                : fmt("every sequence at full length (%lld tokens)", (long long)s.context_tokens);
        RAD_INFO("kv streaming: %lld group(s) stream (%s): up to %s of pinned host mirror a "
                 "rank (%s over %d), %s of ring maps in the KV pools; the mirror holds %s",
                 (long long)host.sum.groups, s.group_name.c_str(),
                 humanb(host.max_rank_bytes).c_str(), humanb(host.sum.host_bytes).c_str(), n_ranks,
                 humanb(host.sum.map_bytes).c_str(), holds.c_str());
    }
    if (s.stage_blocks > 0)
        RAD_INFO("kv streaming: prefill staging, group '%s' ring %lld blocks, one-layer stage %lld "
                 "blocks (one layer of its %lld-block context); decode passes use the ring",
                 s.group_name.c_str(), (long long)s.ring_blocks,
                 (long long)s.stage_blocks, (long long)s.ctx_blocks);
    if (s.group < 0 && s.asked_tokens > 0 && s.ctx_blocks > 0) {
        /* The id space the ring covers: the context, or the budget that holds it under that. */
        const int64_t space = s.host_tokens > 0 ? s.host_tokens : s.context_tokens;
        RAD_INFO("kv streaming: nothing streams: --kv-resident %lld covers group '%s''s "
                 "%lld-token %s (%lld blocks), so the group stays resident; below %lld "
                 "tokens it would stream",
                 (long long)flag, s.group_name.c_str(), (long long)space,
                 s.host_tokens > 0 ? "budget (--kv-host-tokens)" : "context",
                 (long long)s.ctx_blocks, (long long)space);
    }
}

}  /* namespace rad */
