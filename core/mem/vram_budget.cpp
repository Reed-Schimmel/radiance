/* vram_budget.cpp -- the budget arithmetic and its printed report. See vram_budget.h for why a
 * derived budget does not violate §6. */
#include "mem/vram_budget.h"

#include <algorithm>
#include <cmath>

namespace rad {

namespace {
/* kMiB is shared in core/rad_internal.h. */

/* Rounds down: the pools multiply MiB back up, and rounding up would ask the card for more than
 * the arithmetic found, failing at allocation with the driver's message instead of ours. */
int64_t to_mib(int64_t bytes) { return bytes > 0 ? bytes / kMiB : 0; }

/* Rounds up, for the weights budget only. The KV budget is a capacity and may be truncated; the
 * weights budget (`statics + experts`) must cover every tensor, and a dense model is budgeted its
 * static footprint to the byte. The extra MiB comes out of the headroom. */
int64_t to_mib_up(int64_t bytes) { return bytes > 0 ? (bytes + kMiB - 1) / kMiB : 0; }

/* How much the driver's own holding moves after `already_held` is read. On ROCm 7.2 the reading
 * has come in 4 MiB below what the driver later held, leaving the first kernel launches short of
 * headroom. Four times that, charged before anything is split. */
constexpr int64_t kDriverDrift = 16 * kMiB;
}  /* namespace */

/* One buffer of the prefill staging ring: a layer's share of the experts left off the card
 * (`off` of `experts`), the most one step can see, RAD_ALIGN_UNIT-aligned. */
static int64_t stage_buffer(int64_t off, int64_t experts, int64_t layer_max) {
    const double f = (double)off / (double)experts;
    return ((int64_t)std::ceil(f * (double)layer_max) + RAD_ALIGN_UNIT - 1) / RAD_ALIGN_UNIT *
           RAD_ALIGN_UNIT;
}

/* The fraction of the paged (context) part of the ceiling the cache backs. The ceiling also
 * includes fixed recurrent and conv state (gigabytes per card on a hybrid model), which a ratio
 * over the whole ceiling would wrongly count as context. */
static double paged_share(const VramBudget& b) {
    const double ctx = (double)(b.kv_ceiling - b.kv_fixed);
    return ctx > 0 ? std::max(0.0, (double)(b.kv - b.kv_fixed)) / ctx : 0.0;
}

int64_t vram_budget_headroom_mib(const Config& cfg, size_t rank) {
    if (rank < cfg.devices.size()) {
        const auto it = cfg.card_headroom_mib.find(cfg.devices[rank]);
        if (it != cfg.card_headroom_mib.end()) return std::max<int64_t>(it->second, 0);
    }
    return std::max<int64_t>(cfg.gpu_headroom_mib, 0);
}

static int64_t rank_room(const Config& cfg, const VramFacts& f, size_t rank) {
    return f.free - std::max(vram_budget_headroom_mib(cfg, rank) * kMiB, f.host_reserve);
}

int64_t vram_budget_rank_spare_mib(const Config& cfg, const std::vector<VramFacts>& per_rank,
                                   size_t rank) {
    if (cfg.vram_claim > 0 || rank >= per_rank.size()) return 0;
    bool named = false;
    for (size_t i = 0; i < per_rank.size() && i < cfg.devices.size(); ++i)
        named = named || cfg.card_headroom_mib.count(cfg.devices[i]) != 0;
    if (!named) return 0;
    int64_t least = INT64_MAX;
    for (size_t i = 0; i < per_rank.size(); ++i)
        least = std::min(least, rank_room(cfg, per_rank[i], i));
    return std::max<int64_t>((rank_room(cfg, per_rank[rank], rank) - least) / kMiB, 0);
}

/* The full-length sessions the ceiling prices: --max-num-seqs, or under a streamed
 * --kv-host-tokens the sessions that budget holds (kvstream_id_blocks sizes the streamed group and
 * its dense-read sibling for it, so the ceiling is the budget, not every sequence). */
static bool ceiling_budgeted(const Config& cfg) {
    return cfg.kv_streams && cfg.kv_host_tokens > 0 && cfg.max_ctx > 0 &&
           cfg.kv_host_tokens < cfg.max_seqs * cfg.max_ctx;
}
static std::string ceiling_case(const Config& cfg) {
    if (ceiling_budgeted(cfg))
        return fmt("--kv-host-tokens %lld shared by %lld sequences of up to %lld tokens",
                   (long long)cfg.kv_host_tokens, (long long)cfg.max_seqs, (long long)cfg.max_ctx);
    return fmt("%lld sequences all at %lld tokens", (long long)cfg.max_seqs, (long long)cfg.max_ctx);
}
static double ceiling_sessions(const Config& cfg) {
    if (ceiling_budgeted(cfg)) return (double)cfg.kv_host_tokens / (double)cfg.max_ctx;
    return (double)cfg.max_seqs;
}

/* The resolver. `log` is false for vram_budget_trial, whose split may never be used, so its
 * refusals must not print as startup failures. */
static int resolve(Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out, bool log) {
    VramBudget b;
    if (per_rank.empty()) { if (out) *out = b; return RAD_OK; }

    /* The smallest card and the largest program, since one split serves every rank. Normally a
     * no-op; a mixed pair degrades to the card that binds. An uneven world's cheaper ranks are
     * re-split afterwards (vram_budget_rank_split, from Engine::plan). */
    b.capacity   = per_rank[0].capacity;
    int64_t freeb = per_rank[0].free;
    int64_t layer_max = 0, kv_one = 0;
    for (const VramFacts& f : per_rank) {
        b.capacity   = std::min(b.capacity, f.capacity);
        freeb        = std::min(freeb, f.free);
        b.arena      = std::max(b.arena, f.arena);
        b.staging    = std::max(b.staging, f.staging);
        b.prefetch   = std::max(b.prefetch, f.prefetch);
        if ((int64_t)f.n_queues * f.queue_bytes + f.queue_scratch > b.queues) {
            b.queues      = (int64_t)f.n_queues * f.queue_bytes + f.queue_scratch;
            b.n_queues    = f.n_queues;
            b.queue_bytes = f.queue_bytes;
        }
        b.kv_ceiling = std::max(b.kv_ceiling, f.kv_ceiling);
        b.kv_fixed   = std::max(b.kv_fixed, f.kv_fixed);
        b.statics    = std::max(b.statics, f.statics);
        b.expert_ceiling = std::max(b.expert_ceiling, f.experts);
        layer_max        = std::max(layer_max, f.expert_layer_max);
        /* The rank that needs most on the card sets the floor. */
        b.expert_floor = std::max(b.expert_floor, f.expert_floor);
        kv_one = std::max(kv_one, f.kv_one);
    }
    b.lends = true;
    for (const VramFacts& f : per_rank) b.lends = b.lends && f.lends;
    /* Ranks whose program-derived terms differ: an attention-zero rank, an uneven expert split.
     * Measured terms (free VRAM, a queue's bytes) are left out, so equal ranks stay equal. */
    bool uneven = false;
    for (const VramFacts& f : per_rank) {
        const VramFacts& g = per_rank[0];
        uneven = uneven || f.experts != g.experts || f.expert_layer_max != g.expert_layer_max ||
                 f.expert_floor != g.expert_floor || f.expert_spare != g.expert_spare ||
                 f.statics != g.statics || f.kv_ceiling != g.kv_ceiling || f.arena != g.arena;
    }
    /* One RAM ledger on a unified-memory device: the pinned host pools come off the same
     * bytes as the device pools. Every rank must agree the device is unified for the
     * charge to apply (the ranks share the host on one node). */
    b.unified = !per_rank.empty();
    for (const VramFacts& f : per_rank) {
        b.unified = b.unified && f.unified;
        if (f.unified) b.host_pinned = std::max(b.host_pinned, f.host_pinned);
    }
    if (!b.unified) b.host_pinned = 0;
    /* --gpu-memory-mib is the inverse of --gpu-headroom-mib: N + headroom = the card, in MiB.
     * Convert once the smallest rank capacity is known. A device that reports no capacity has
     * nothing to claim, so the flag does not apply. */
    /* A model in a fleet of several (docs/MULTIMODEL.md §6.3) is granted its part of each card by
     * the fleet, which keeps the headroom and knows what the other models hold. The grant is the
     * card as far as this split is concerned: nothing in it is already held, and no headroom comes
     * out of it. It must be free now; the fleet made room before granting it. */
    const int64_t phys_cap = b.capacity;
    const bool claimed = b.capacity > 0 && cfg.vram_claim > 0;
    if (claimed) {
        if (cfg.vram_claim > freeb) {
            b.report = fmt("the fleet granted %s of the card, but only %s is free",
                           humanb(cfg.vram_claim).c_str(), humanb(freeb).c_str());
            if (log) RAD_ERR("%s", b.report.c_str());
            if (out) *out = b;
            return RAD_E_NOMEM;
        }
        b.capacity = cfg.vram_claim;
        freeb = cfg.vram_claim;
    }
    if (!claimed && b.capacity > 0 && cfg.gpu_memory_mib > 0) {
        const int64_t cap_mib = b.capacity / kMiB;
        if (cfg.gpu_memory_mib > cap_mib) {
            b.report = fmt("--gpu-memory-mib %lld is above this card's %lld MiB",
                           (long long)cfg.gpu_memory_mib, (long long)cap_mib);
            if (log) RAD_ERR("%s", b.report.c_str());
            if (out) *out = b;
            return RAD_E_INVAL;
        }
        cfg.gpu_headroom_mib = cap_mib - cfg.gpu_memory_mib;
        cfg.given["--gpu-headroom-mib"] = "derived from --gpu-memory-mib";
    }
    b.headroom = 0;
    bool shared = false;
    if (!claimed) {
        int64_t least_room = INT64_MAX;
        for (size_t i = 0; i < per_rank.size(); ++i) {
            const int64_t configured = vram_budget_headroom_mib(cfg, i) * kMiB;
            shared = shared || per_rank[i].host_reserve > configured;
            b.headroom = std::max(b.headroom, std::max(configured, per_rank[i].host_reserve));
            least_room = std::min(least_room, rank_room(cfg, per_rank[i], i));
        }
        /* Keep one common split, bounded by the card with least room after its own reserve.
         * Express that bound as free + the largest reserve for the existing budget report. */
        freeb = least_room + b.headroom;
    }

    /* A device that reports no capacity has nothing to split, and inventing one is the inference
     * §6 forbids. Each pool gets what it needs: weights what the planner copies out of the
     * container (weight_footprint), the cache its ceiling. (The host backend reports half the
     * machine's memory and is split like a card.) */
    if (b.capacity <= 0) {
        b.weights = std::max<int64_t>(b.statics + b.expert_ceiling, kMiB);
        b.kv      = std::max<int64_t>(b.kv_ceiling, kMiB);
        cfg.vram_weights_mib = to_mib_up(b.weights);
        cfg.vram_kv_mib      = to_mib_up(b.kv);
        if (log)
            b.report = fmt("the device reports no capacity: weights pool %s (what the planner "
                           "copies out of the container), cache %s (every sequence at the full "
                           "context)", humanb(cfg.vram_weights_mib * kMiB).c_str(),
                           humanb(cfg.vram_kv_mib * kMiB).c_str());
        if (out) *out = b;
        return RAD_OK;
    }

    /* The only measured term: the driver, loaded code objects and anything else on the card (e.g.
     * a desktop compositor), so it is reported on its own line rather than folded into the
     * headroom. Read after declare(), once every kernel plugin's code object is resident.
     *
     * `held_out` is taken back out: it is the engine's own allocation that the program does not
     * see (core/cvec.h's direction table), which the headroom already covers. */
    int64_t held_out = 0;
    for (const VramFacts& f : per_rank) held_out = std::max(held_out, f.held_out);
    b.already_held = std::max<int64_t>(b.capacity - freeb - held_out, 0);

    /* What is left after the fixed terms. */
    b.drift = kDriverDrift;
    b.claimable = b.capacity - (b.already_held + b.drift + b.headroom + b.arena + b.staging +
                                b.queues + b.prefetch + b.host_pinned);

    if (b.claimable < 0) {
        const char* how = cfg.gpu_memory_mib > 0
            ? "Raise --gpu-memory-mib, lower --max-num-batched-tokens (the arena scales with it), "
              "or free the card.\n"
            : "Lower --gpu-headroom-mib, lower --max-num-batched-tokens (the arena scales with it), "
              "or free the card.\n";
        /* KL mode holds a whole-vocabulary row for every scored token and lends no pool back, so
         * its fixed cost sits far above a serve's at the same flags. Without naming the split, the
         * operator has no way to know which knob to turn. */
        const char* kld_hint = cfg.kld()
            ? "KL mode holds a full-vocabulary logits row for every scored token and lends no pool "
              "back: pass --gpu-headroom-mib and --host-pool-mib explicitly, and lower "
              "--max-num-batched-tokens (the logits rows scale with it).\n"
            : "";
        b.report = fmt(
            "VRAM does not cover the fixed costs before a single pool is sized:\n"
            "  card total         %10s\n"
            "  already held       %10s   (driver context, code objects, anything else on the card)\n"
            "  driver drift       %10s   (what that moves by after it is read)\n"
            "  --gpu-headroom-mib %10s\n"
            "  activation arena   %10s   (buffer plan + kernel scratch)\n"
            "  step staging       %10s   (block tables, media and KV tier staging)\n"
            "  hardware queues    %10s   (%d at %s each, measured, + resident queue scratch)\n"
            "  expert prefetch    %10s   (its ring of expert units and buffers)\n"
            "  ------------------------------\n"
            "  short by           %10s\n"
            "%s",
            humanb(b.capacity).c_str(), humanb(b.already_held).c_str(), humanb(b.drift).c_str(),
            humanb(b.headroom).c_str(), humanb(b.arena).c_str(), humanb(b.staging).c_str(),
            humanb(b.queues).c_str(), b.n_queues, humanb(b.queue_bytes).c_str(),
            humanb(b.prefetch).c_str(), humanb(-b.claimable).c_str(), how);
        if (*kld_hint) b.report += kld_hint;
        if (log) RAD_ERR("%s", b.report.c_str());
        if (out) *out = b;
        return RAD_E_NOMEM;
    }

    /* ---- the static weights come off the top, as a floor ------------------------------------ */
    const int64_t want_statics = b.statics;
    b.statics = std::min(b.statics, b.claimable);
    if (want_statics >= b.claimable && b.claimable > 0) {
        /* Not fatal: the planner demotes what does not fit and the model serves slowly. Warn so
         * the slowdown is explained at startup. */
        if (log) RAD_WARN("the static (non-expert) weights alone want %s of the %s this card can "
                          "give, so every expert streams from host memory and the KV cache gets "
                          "nothing; use more cards or a smaller --max-num-batched-tokens",
                          humanb(want_statics).c_str(), humanb(b.claimable).c_str());
    }
    /* An explicit --placement layer_offload keeps one --max-model-len sequence's cache ahead of the
     * static weights: the planner spills the layers that no longer fit to the pinned host pool and
     * stages them in each pass (assign_layer_offload). Otherwise a dense model whose weights
     * nearly fill the card could never hold one full-length sequence. */
    if (cfg.placement == "layer_offload" && kv_one > 0 && b.claimable - b.statics < kv_one) {
        const int64_t spilled = b.statics - std::max<int64_t>(b.claimable - kv_one, 0);
        b.statics -= spilled;
        if (log) RAD_INFO("layer_offload: %s of the static weights leave the card so one "
                          "--max-model-len sequence's cache (%s) fits",
                          humanb(spilled).c_str(), humanb(kv_one).c_str());
    }
    b.elastic = b.claimable - b.statics;
    if (b.elastic < 0) b.elastic = 0;

    /* ---- the rest is divided ---------------------------------------------------------------- */
    {
        /* An unset cache ceiling (plan_groups failed) bounds nothing. An expert ceiling of zero is
         * real: weight_footprint always measures it. */
        const int64_t kv_cap = b.kv_ceiling > 0 ? b.kv_ceiling : b.elastic;
        int64_t kv = 0, exp = 0;
        if (kv_cap + b.expert_ceiling <= b.elastic) {
            /* Both fit: nothing trades. */
            kv  = kv_cap;
            exp = b.expert_ceiling;
        } else if (b.lends) {
            /* The cache lends: size it for what live requests could need; it gives back what
             * they do not. The experts keep what the host pool cannot hold. */
            exp = std::min(b.expert_floor, b.elastic);
            kv  = std::min(kv_cap, std::max(b.elastic - exp, kv_one));
            exp = std::min(std::max(b.expert_ceiling, b.expert_floor), b.elastic - kv);
            /* One full-length sequence wins; experts it pushes off the card have no tier and the
             * planner refuses them. Warn here too, with the flags that fix it. */
            if (log && b.expert_floor > 0 && exp < b.expert_floor)
                RAD_WARN("one --max-model-len sequence's cache (%s) leaves the experts %s, short of "
                         "the %s the pinned host pool cannot hold: raise --host-pool-mib or lower "
                         "--max-model-len",
                         humanb(kv_one).c_str(), humanb(exp).c_str(),
                         humanb(b.expert_floor).c_str());
        } else {
            /* No lender: an unused block would sit empty, so experts come first and the cache
             * keeps one --max-model-len sequence. */
            kv  = std::min(kv_cap, std::max(b.elastic - b.expert_ceiling, kv_one));
            exp = std::min(b.expert_ceiling, b.elastic - kv);
        }
        if (kv > b.elastic) kv = b.elastic;
        if (exp < 0) exp = 0;
        b.experts  = exp;
        b.kv       = kv;
        b.weights  = b.statics + exp;
        b.unusable = std::max<int64_t>(b.elastic - kv - exp, 0);
    }
    /* The weights pool must exist even when empty (every weight read from the container's
     * mapping on the host backend), since the pools treat a zero budget as an unresolved one. One
     * MiB, out of the headroom. */
    b.weights = std::max<int64_t>(b.weights, kMiB);

    /* ---- the prefill staging region ----------------------------------------------------------
     *
     * Two layers' share of the experts left off the card, for the prefill stager's ring
     * (core/place/stager.h). It exists only for experts that do not fit, so it comes out of the
     * expert share (or, when the cache lends, the cache's). It sits at the top of the activation
     * arena, which steps smaller than the full plan lend back to the expert slab, so decode keeps
     * the residency.
     *
     * The share is what the slab alone leaves off, the most a step can see: KV and arena loans only
     * add residency. A layer larger than its share stages what fits and streams the rest.
     *
     * An uneven world under expert_tiered sizes it per rank instead (VramBudget::stage_per_rank):
     * the floor here is the dearest rank's against an even share of a host pool that is then
     * re-split by overflow, so it would refuse every rank the ring, and a rank whose experts are
     * all resident would be charged one it never fills.
     *
     * One uneven world keeps the common ring: the cache lends, the experts sit at their host-pool
     * floor, the cache can spare the ring, and the per-rank path would refuse a rank its own. That
     * path pays for a ring out of the room the host pool has left after every rank's overflow, and
     * ranks that all sit at the floor leave none whatever --host-pool-mib is: Flash-Next at two
     * ranks, whose arenas differ by two MiB, got no ring at all. The cache pays for the common one
     * there, as in an even world. A world where a rank frees pool room (an attention-zero rank with
     * every expert resident) still sizes its rings per rank. */
    bool stage_from_experts = false;
    const bool off_card = layer_max > 0 && b.expert_ceiling > b.experts;
    const int64_t one =
        off_card ? stage_buffer(b.expert_ceiling - b.experts, b.expert_ceiling, layer_max) : 0;
    /* Engine::plan's own arithmetic for the per-rank rings, at the common split: true when some
     * rank that leaves experts off the card would get no ring. Count each rank's full host
     * overflow (including slab spare slots, hosted draft experts, copyless-resident demand, and
     * any disk-tier staging reserve) so room matches Engine::plan's overflow_mib() rather than
     * treating spare slots as free host-pool headroom. */
    auto per_rank_refuses = [&]() {
        const int64_t w_mib = to_mib_up(b.weights);
        int64_t room = cfg.host_pool_mib * (int64_t)per_rank.size();
        for (const VramFacts& f : per_rank) {
            int64_t diff = cfg.copyless_residents
                               ? f.experts
                               : std::max<int64_t>(f.statics + f.experts + f.expert_spare - w_mib * kMiB, 0);
            if (diff > 0 && cfg.weights_disk_tier) diff += f.file_stage_reserve;
            room -= to_mib_up(diff);
        }
        for (const VramFacts& f : per_rank) {
            const RankStage st = vram_budget_rank_stage(w_mib, f.statics, f.experts,
                                                        f.expert_layer_max,
                                                        std::max<int64_t>(room, 0));
            if (st.no_room) return true;
            room -= st.pool_mib;
        }
        return false;
    };
    const bool cache_pays_common = off_card && b.lends && b.experts - 2 * one < b.expert_floor &&
                                   b.kv - 2 * one >= kv_one && per_rank_refuses();
    if (off_card && cfg.placement == "expert_tiered" && uneven && !cache_pays_common) {
        b.stage_per_rank = true;
    } else if (off_card && cfg.placement != "all_vram" && cfg.placement != "layer_offload") {
        if (b.lends) {
            /* Expert residency above its host-pool floor pays first, so the cache keeps its
             * configured coverage; otherwise the cache pays. Either way the region is lent to the
             * slab in small steps. */
            if (b.experts - 2 * one >= b.expert_floor) {
                b.stage = 2 * one;
                b.experts -= b.stage;
                stage_from_experts = true;
                b.weights = b.statics + b.experts;
            } else if (b.kv - 2 * one >= kv_one) {
                b.stage = 2 * one;
                b.kv   -= b.stage;
            }
        } else if (2 * one < b.experts) {
            b.stage    = 2 * one;
            b.experts -= b.stage;
            stage_from_experts = true;
            b.weights  = b.statics + b.experts;
        }
    }

    /* How much of max_seqs x max_ctx the pool backs: a provisioning choice, reported, not warned
     * about. A paged cache holds only the blocks a sequence occupies (KVManager::ensure grows it,
     * and RAD_E_FULL makes the scheduler preempt), so all sequences at max_ctx at once is the
     * worst case, not the workload, and sizing for it takes VRAM from experts that do not fit.
     * The real limit, that one max-length sequence fits, is checked in configure_kv
     * (core/engine_bringup.cpp). */
    if (log && b.kv_ceiling > 0 && cfg.max_ctx > 0)
        RAD_INFO("kv: the pool backs %.0f%% of the worst case (%s), %.1f full-length sessions; a "
                 "larger --host-pool-mib gives the cache more",
                 100.0 * paged_share(b), ceiling_case(cfg).c_str(),
                 ceiling_sessions(cfg) * paged_share(b));
    /* Rounding the weights up claims up to a MiB the split did not hand out; take it back from
     * the cache so the headroom stays whole. */
    cfg.vram_weights_mib = to_mib_up(b.weights);
    const int64_t w_over = cfg.vram_weights_mib * kMiB - b.weights;
    cfg.vram_kv_mib      = to_mib(std::max<int64_t>(b.kv - w_over, 0));
    /* One --max-model-len sequence is a requirement, not a share. kv_one is the least whole MiB
     * that pages it (KVManager::pool_mib_for_tokens), so the truncation above and the MiB the
     * weights' round-up takes back leave a pool that holds the floor (b.kv == kv_one: no lender,
     * or experts that want the whole card) a MiB short of it, and every paged group short of the
     * context: ERNIE-5.5 at --max-model-len 32768, two sequences and no lender got 317 of its 318
     * MiB and paged 32640 tokens in its compressed group, 32752 in its latent ones. A streamed
     * plan's maps are charged in kv_one too. Rounded up, out of the headroom, as the weights' MiB
     * is. */
    if (kv_one > 0 && b.kv >= kv_one && cfg.vram_kv_mib * kMiB < kv_one)
        cfg.vram_kv_mib = to_mib_up(kv_one);
    /* A cache given its whole ceiling is rounded up to cover it, out of the headroom as the
     * weights' MiB is: truncated, a ceiling under a MiB would be an empty pool and one just over a
     * whole MiB a pool short of its own context. */
    if (b.kv_ceiling > 0 && b.kv >= b.kv_ceiling && cfg.vram_kv_mib * kMiB < b.kv_ceiling)
        cfg.vram_kv_mib = to_mib_up(b.kv_ceiling);
    /* A model with no KV groups (image/video generator in joint layout) still needs a 1 MiB KV
     * pool from headroom, since Pools::configure treats 0 MiB as an unresolved split and
     * KVManager::carve_into requires budget_bytes > fixed (0). */
    if (kv_one == 0 && b.kv_ceiling == 0 && cfg.vram_kv_mib <= 0)
        cfg.vram_kv_mib = 1;

    /* The report: every term in the order spent. `unclaimed` includes what to_mib truncated,
     * which stays beside the headroom. */
    const int64_t granted   = cfg.vram_weights_mib * kMiB + cfg.vram_kv_mib * kMiB;
    const int64_t unclaimed = b.capacity - b.already_held - b.drift - b.arena - b.staging - b.queues -
                              b.prefetch - b.host_pinned - b.stage - granted;
    const double  ela       = b.elastic > 0 ? (double)b.elastic : 1.0;
    const std::string cap_line = claimed
        ? fmt("  fleet claim        %10s   (of %s card total; flex grows into free VRAM)\n",
              humanb(b.capacity).c_str(), humanb(phys_cap).c_str())
        : fmt("  card total         %10s\n", humanb(b.capacity).c_str());
    b.report = fmt(
        "VRAM budget, per card:\n"
        "%s"
        "  already held       %10s   measured: driver context, code objects, anything else resident\n"
        "  driver drift       %10s   what that moves by after it is read: kept free\n"
        "  activation arena   %10s   computed from the buffer plan\n"
        "  step staging       %10s   the step batch's block tables and media staging, and the\n"
        "                                  KV tiers' copy staging\n"
        "  hardware queues    %10s   %d a card at %s each, measured: the engine's streams\n"
        "  expert prefetch    %10s   the next-layer prefetch's ring of expert units and buffers\n"
        "  %-18s %10s   %s\n"
        "  ------------------------------\n"
        "  claimable          %10s\n"
        "  static weights     %10s   %s\n"
        "  ------------------------------\n"
        "  elastic            %10s   %s\n"
        "    experts          %10s   %.0f%% of it%s\n"
        "    kv cache         %10s   %.0f%% of it%s\n"
        "%s"
        "%s"
        "  ==============================\n"
        "  vram_weights       %10s   %s\n"
        "  vram_kv            %10s   %s\n"
        "  unclaimed          %10s   the headroom, the unusable above, and what MiB rounding\n"
        "                                  could not place\n",
        cap_line.c_str(), humanb(b.already_held).c_str(), humanb(b.drift).c_str(),
        humanb(b.arena).c_str(), humanb(b.staging).c_str(),
        humanb(b.queues).c_str(), b.n_queues, humanb(b.queue_bytes).c_str(), humanb(b.prefetch).c_str(),
        shared ? "left to the host" : cfg.card_headroom_mib.empty()
            ? "--gpu-headroom-mib" : "card headroom (maximum)", humanb(b.headroom).c_str(),
        shared ? "integrated graphics: this memory is the host's"
               : "left unclaimed on purpose",
        humanb(b.claimable).c_str(),
        humanb(b.statics).c_str(),
        "off the top: every rank's own shard, and not a share of anything",
        humanb(b.elastic).c_str(),
        b.lends ? "the experts keep what the host pool cannot hold; the cache takes the rest\n"
                  "                                  and lends what no live request holds to the "
                  "expert slab"
                : "no lender: the experts first, the cache at least one full-length sequence",
        humanb(b.experts).c_str(), 100.0 * (double)b.experts / ela,
        b.expert_ceiling == 0
            ? " -- a dense model, so there is no expert plane for this share to fill and the\n"
              "                                  cache took everything it could address"
        : (b.experts >= b.expert_ceiling)
            ? " -- the whole expert plane is resident, so more would do nothing" : "",
        humanb(b.kv).c_str(), 100.0 * (double)b.kv / ela,
        (b.kv_ceiling > 0 && b.kv >= b.kv_ceiling)
            ? fmt(" -- backs %s at once, which is the worst case and\n"
                  "                                  more would be unusable",
                  ceiling_case(cfg).c_str()).c_str()
            : (b.kv_ceiling > 0
                   /* Given as a session count, comparable with --max-num-seqs. Sessions, not
                    * running requests: prefix caching holds a finished sequence's blocks for the
                    * next turn, so multi-turn demand is live sessions. When they do not fit, the
                    * cache evicts prefixes and the next turn re-prefills its whole context
                    * (radiance:prefix_cache_evictions_total). */
                   ? fmt(" -- %.0f%% backing of the worst case (%s): %.1f full-length\n"
                         "                                  sessions. With prefix caching a "
                         "finished sequence's blocks stay held\n"
                         "                                  for reuse, so the demand is live "
                         "sessions, not running requests",
                         100.0 * paged_share(b), ceiling_case(cfg).c_str(),
                         ceiling_sessions(cfg) * paged_share(b)).c_str()
                   : ""),
        b.unusable > 0
            ? fmt("    unusable         %10s   neither side could take it: both are at their "
                  "ceiling\n", humanb(b.unusable).c_str()).c_str()
            : "",
        b.stage > 0
            ? fmt("    prefill staging  %10s   out of the %s: two buffers of one layer's "
                  "non-resident experts,\n"
                  "                                  at the arena's top and lent back to the "
                  "slab while steps are small\n", humanb(b.stage).c_str(),
                  stage_from_experts ? "experts" : "cache").c_str()
            : b.stage_per_rank
            ? "    prefill staging    per rank   the ranks differ: each sizes its own ring out of "
              "its own experts\n"
              "                                  once its pools are final (the `prefill ring:` "
              "lines)\n"
            : "",
        humanb(cfg.vram_weights_mib * kMiB).c_str(), "static + experts",
        humanb(cfg.vram_kv_mib * kMiB).c_str(), "the cache's share",
        humanb(unclaimed).c_str());
    if (b.unified)
        b.report += fmt("  unified memory: the pinned host pools (%s) are charged above, in "
                        "\"claimable\", against this same ledger\n",
                        humanb(b.host_pinned).c_str());
    if (!claimed && !cfg.card_headroom_mib.empty())
        for (size_t i = 0; i < per_rank.size() && i < cfg.devices.size(); ++i)
            b.report += fmt("  card %d reserve: %s (%s)\n", cfg.devices[i],
                            humanb(vram_budget_headroom_mib(cfg, i) * kMiB).c_str(),
                            cfg.card_headroom_mib.count(cfg.devices[i])
                                ? "memory.card-headroom-mib" : "--gpu-headroom-mib");

    /* Resident weights that fill everything the card gives after the arena leave the cache
     * nothing; with experts the planner streams them instead, so this is a model whose fixed
     * weights alone fill the card. */
    if (cfg.vram_kv_mib <= 0 && (kv_one > 0 || (b.kv_ceiling > 0 && b.statics >= b.claimable))) {
        b.report += fmt(
            "The KV cache gets nothing: the static weights take all %s the card can give after the "
            "activation arena (%s) and the fixed costs. Keep fewer weights on the card (--placement "
            "layer_offload, the towers in host memory), shrink the arena (--max-num-batched-tokens; "
            "an image generator's --image-gen-max-pixels and --image-gen-max-refs), or use another "
            "card.\n",
            humanb(b.claimable).c_str(), humanb(b.arena).c_str());
        if (log) RAD_ERR("%s", b.report.c_str());
        if (out) *out = b;
        return RAD_E_NOMEM;
    }

    if (out) *out = b;
    return RAD_OK;
}

int vram_budget_resolve(Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out) {
    return resolve(cfg, per_rank, out, true);
}

int vram_budget_trial(const Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out) {
    Config c = cfg;
    return resolve(c, per_rank, out, false);
}

RankSplit vram_budget_rank_split(int64_t common_weights_mib, int64_t common_kv_mib,
                                 int64_t need_kv_mib, int64_t weights_cap_bytes) {
    RankSplit s;
    s.weights_mib = common_weights_mib;
    s.kv_mib      = common_kv_mib;
    if (need_kv_mib < 0 || need_kv_mib >= common_kv_mib) return s;
    const int64_t saved = common_kv_mib - need_kv_mib;
    /* At least the common weights pool and at most every weight resident: the weights pool is one
     * allocation, so MiB this rank could never place stay unclaimed rather than allocated empty. */
    const int64_t cap   = std::max(common_weights_mib, to_mib_up(weights_cap_bytes));
    const int64_t grown = std::min(common_weights_mib + saved, cap);
    s.kv_mib       = need_kv_mib;
    s.weights_mib  = grown;
    s.unusable_mib = saved - (grown - common_weights_mib);
    s.resplit      = true;
    return s;
}

RankStage vram_budget_rank_stage(int64_t weights_mib, int64_t statics, int64_t experts,
                                 int64_t layer_max, int64_t pool_room_mib) {
    RankStage st;
    st.weights_mib = weights_mib;
    if (experts <= 0 || layer_max <= 0) return st;
    const int64_t on_card = std::max<int64_t>(weights_mib * kMiB - statics, 0);
    st.off_card = std::max<int64_t>(experts - on_card, 0);
    if (st.off_card <= 0) return st;   /* every expert resident: nothing to stage */
    const int64_t ring = 2 * stage_buffer(st.off_card, experts, layer_max);
    /* Whole MiB, rounded up, so the weights pool plus the ring stay within the pool it had. */
    const int64_t cut = (ring + kMiB - 1) / kMiB;
    if (cut > pool_room_mib || cut * kMiB >= on_card) {
        st.no_room = true;
        return st;
    }
    st.stage       = ring;
    st.weights_mib = weights_mib - cut;
    st.pool_mib    = cut;
    return st;
}

/* What a fleet grants against (docs/MULTIMODEL.md §6.3): the same fixed terms resolve() charges,
 * plus the floor or the ceiling of the two elastic shares. */
void vram_budget_need(const std::vector<VramFacts>& per_rank, int64_t* need, int64_t* want) {
    int64_t arena = 0, staging = 0, prefetch = 0, queues = 0, statics = 0, floor = 0, kv_one = 0,
            experts = 0, kv_ceiling = 0, host_pinned = 0;
    for (const VramFacts& f : per_rank) {
        arena = std::max(arena, f.arena);
        staging = std::max(staging, f.staging);
        prefetch = std::max(prefetch, f.prefetch);
        queues = std::max(queues, (int64_t)f.n_queues * f.queue_bytes + f.queue_scratch);
        statics = std::max(statics, f.statics);
        floor = std::max(floor, f.expert_floor);
        kv_one = std::max(kv_one, f.kv_one);
        experts = std::max(experts, f.experts);
        kv_ceiling = std::max(kv_ceiling, f.kv_ceiling);
        if (f.unified) host_pinned = std::max(host_pinned, f.host_pinned);
    }
    const int64_t fixed = kDriverDrift + arena + staging + prefetch + queues + host_pinned + statics;
    /* MiB of rounding on each pool, as resolve() rounds them up out of the claim. */
    *need = fixed + std::min(floor, experts) + kv_one + 2 * kMiB;
    *want = fixed + experts + std::max(kv_ceiling, kv_one) + 2 * kMiB;
}

bool vram_budget_host_pool_split(const std::vector<int64_t>& overflow_mib, int64_t total_host_mib,
                                 std::vector<int64_t>* out_mib) {
    if (!out_mib || overflow_mib.size() <= 1 || total_host_mib <= 0) return false;
    const size_t n = overflow_mib.size();
    std::vector<int64_t> over(n, 0);
    int64_t sum = 0;
    bool same = true;
    for (size_t i = 0; i < n; ++i) {
        over[i] = std::max<int64_t>(0, overflow_mib[i]);
        sum += over[i];
        if (over[i] != over[0]) same = false;
    }
    if (same || sum == 0) return false;
    if (sum <= total_host_mib) {
        *out_mib = std::move(over);
        return true;
    }
    out_mib->assign(n, 0);
    int64_t used = 0;
    for (size_t i = 0; i < n; ++i) {
        const int64_t share = (int64_t)(((__int128)total_host_mib * over[i]) / sum);
        (*out_mib)[i] = std::min(over[i], share);
        used += (*out_mib)[i];
    }
    int64_t rem = total_host_mib - used;
    while (rem > 0) {
        bool progressed = false;
        for (size_t i = 0; i < n && rem > 0; ++i) {
            if ((*out_mib)[i] < over[i]) {
                ++(*out_mib)[i];
                --rem;
                progressed = true;
            }
        }
        if (!progressed) break;
    }
    return true;
}

int64_t vram_budget_host_pool_headroom(const std::vector<int64_t>& overflow_mib,
                                       const std::vector<int64_t>& donor_cap_mib,
                                       int64_t total_host_mib, std::vector<int64_t>* host_mib) {
    if (!host_mib || host_mib->size() != overflow_mib.size() ||
        donor_cap_mib.size() != overflow_mib.size() || total_host_mib <= 0)
        return 0;
    const size_t n = overflow_mib.size();
    int64_t sum = 0, over_sum = 0, cap_sum = 0;
    std::vector<int64_t> cap(n, 0);
    for (size_t i = 0; i < n; ++i) {
        sum += std::max<int64_t>(0, (*host_mib)[i]);
        if (overflow_mib[i] > 0 && donor_cap_mib[i] > 0) {
            cap[i] = donor_cap_mib[i];
            over_sum += overflow_mib[i];
            cap_sum += cap[i];
        }
    }
    const int64_t spare = std::min(total_host_mib - sum, cap_sum);
    if (spare <= 0 || over_sum <= 0) return 0;

    int64_t given = 0;
    for (size_t i = 0; i < n; ++i) {
        if (cap[i] <= 0) continue;
        const int64_t add = std::min(cap[i], (int64_t)(((__int128)spare * overflow_mib[i]) / over_sum));
        (*host_mib)[i] += add;
        cap[i] -= add;
        given += add;
    }
    int64_t rem = spare - given;
    while (rem > 0) {
        bool progressed = false;
        for (size_t i = 0; i < n && rem > 0; ++i) {
            if (cap[i] > 0) {
                ++(*host_mib)[i];
                --cap[i];
                ++given;
                --rem;
                progressed = true;
            }
        }
        if (!progressed) break;
    }
    return given;
}

}  /* namespace rad */
