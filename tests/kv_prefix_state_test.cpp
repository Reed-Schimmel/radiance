/* kv_prefix_state_test.cpp -- Deterministic multi-turn stateful property test over REAL
 * Pools + KVManager + CheckpointStore + PrefixCache + IdleTiers (no FakeKV).
 *
 * Targets historical bug classes:
 *   - #962: post-publish reserve trimming evicting active conversation's block 0 under >75% KV
 *   - ea03f049: saved prefix-cache reload colliding with fresh session IDs (SID 1)
 *   - KV block leaks, double-free/aliasing across live sequences, refcount drift
 */
#include "rad_test.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/pools.h"
#include "mem/prefix.h"
#include "rad_internal.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

using namespace rad;

namespace {

enum : int32_t { G_NULL = 0, G_FULL = 1, G_GDN = 2 };

struct LiveSeq {
    uint64_t sid = 0;
    std::vector<int32_t> tokens;
    int32_t n_filled = 0;
};

struct RealMemRig {
    Pools pools;
    CheckpointStore ck;
    KVManager kv;
    PrefixCache pc;
    Config cfg;

    int init(int64_t kv_mib = 1, int64_t ckpt_slots = 12) {
        cfg = Config{};
        cfg.vram_weights_mib = 1;
        cfg.vram_kv_mib = kv_mib;
        cfg.gpu_headroom_mib = 1;
        cfg.host_pool_mib = 0;
        cfg.max_seqs = 16;
        cfg.checkpoint_interval = 32;
        cfg.checkpoint_slots = ckpt_slots;
        cfg.prefix_cache = true;

        std::vector<KVGroupInfo> groups;
        groups.push_back(KVGroupInfo{});
        {
            KVGroupInfo full;
            full.name = "full";
            full.decl.kind = RAD_KV_FULL;
            full.decl.dtype = RAD_BF16;
            full.decl.n_head_kv = 2;
            full.decl.head_dim = 8;
            full.block_size = 16;
            full.layers = { 0, 1 };
            groups.push_back(full);
        }
        {
            KVGroupInfo gdn;
            gdn.name = "gdn";
            gdn.decl.kind = RAD_KV_LINEAR;
            gdn.decl.dtype = RAD_F32;
            gdn.decl.n_head_kv = 2;
            gdn.decl.state_dim[0] = 8;
            gdn.decl.state_dim[1] = 8;
            gdn.layers = { 2, 3 };
            groups.push_back(gdn);
        }

        int rc = pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator());
        if (rc < 0) return rc;
        rc = kv.configure(groups, cfg, pools.kv());
        if (rc < 0) return rc;
        if (kv.checkpoint_bytes() > 0 && ckpt_slots > 0) {
            rc = ck.open(kv.checkpoint_bytes(), kv.checkpoint_bytes() * ckpt_slots);
            if (rc < 0) return rc;
            kv.set_checkpoint_store(&ck, 0);
        }
        return pc.configure(cfg, &kv, cfg.checkpoint_interval);
    }

    int attach_host_tier(IdleTiers& tiers, int64_t cap_blocks = 128) {
        IdleTiers::Config ic;
        ic.entry_bytes = kv.plan(G_FULL)->bytes_per_block;
        ic.host_cap_bytes = ic.entry_bytes * cap_blocks;
        ic.ckpt_bytes = kv.checkpoint_bytes();
        ic.ckpt_slots = cfg.checkpoint_slots;
        ic.block_tokens = pc.block_size();
        const int rc = tiers.configure(ic);
        if (rc < 0) return rc;
        pc.set_tiers(&tiers);
        return RAD_OK;
    }

    void check_invariants(const std::map<uint64_t, LiveSeq>& live) const {
        const int64_t total_b = kv.total_blocks(G_FULL);
        const int64_t live_b = kv.live_blocks(G_FULL);
        const int64_t free_b = kv.free_blocks(G_FULL);
        CHECK(total_b > 0);
        CHECK(free_b >= 0 && free_b <= live_b);
        CHECK_EQ(kv.pool_bytes_used(G_FULL),
                 (live_b - free_b) * kv.plan(G_FULL)->bytes_per_block);

        /* CheckpointStore slot accounting must never go negative or exceed capacity. */
        if (kv.checkpoint_slots() > 0) {
            const int64_t free_ck = kv.free_checkpoint_slots();
            CHECK(free_ck >= 0 && free_ck <= kv.checkpoint_slots());
        }

        /* Every live sequence's block IDs must be valid, and two live sequences with different
         * token prefixes at block index i MUST NEVER alias the same physical block ID! */
        std::map<int32_t, std::vector<int32_t>> blk_tokens;
        const int32_t bsz = (int32_t)pc.block_size();
        for (const auto& [sid, seq] : live) {
            const auto& bt = kv.block_table(sid, G_FULL);
            for (size_t bi = 0; bi < bt.size(); ++bi) {
                const int32_t bid = bt[bi];
                CHECK(bid >= 0 && bid < total_b);
                const size_t t_end = std::min(seq.tokens.size(), (bi + 1) * (size_t)bsz);
                const size_t t_beg = bi * (size_t)bsz;
                if (t_beg < t_end && (int32_t)t_end <= seq.n_filled) {
                    std::vector<int32_t> slice(seq.tokens.begin() + (ptrdiff_t)t_beg,
                                               seq.tokens.begin() + (ptrdiff_t)t_end);
                    auto [it, inserted] = blk_tokens.emplace(bid, slice);
                    if (!inserted) {
                        /* Shared physical block is legal ONLY for identical prefix tokens. */
                        CHECK(it->second == slice);
                    }
                }
            }
        }
    }
};

}  // namespace

/* Property test: 250 randomized multi-turn admit/ensure/publish/trim_sparing/free operations
 * under tight KV pool pressure over real KVManager + PrefixCache. */
TEST(real_kv_and_prefix_cache_preserve_pool_and_active_chain_invariants_under_pressure) {
    RealMemRig rig;
    REQUIRE_OK(rig.init(/*kv_mib=*/1, /*ckpt_slots=*/16));

    /* Restrict pool to ~48 blocks (768 tokens) by loaning the rest so >75% pressure hits rapidly. */
    const int64_t total_blocks = rig.kv.total_blocks(G_FULL);
    const int64_t target_live = std::min<int64_t>(total_blocks, 48);
    if (total_blocks > target_live) {
        REQUIRE_OK(rig.kv.set_loan((total_blocks - target_live) * 16));
    }

    uint64_t rng = 0x123456789abcdef0ull;
    auto rnd = [&](int64_t mod) -> int64_t {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        return (int64_t)((rng >> 33) % (uint64_t)mod);
    };

    /* Shared conversation stems so prefix lookups hit, branch, and stress refcounts. */
    std::vector<std::vector<int32_t>> stems(4);
    for (int s = 0; s < 4; ++s) {
        stems[(size_t)s].resize(128);
        for (int i = 0; i < 128; ++i) stems[(size_t)s][(size_t)i] = 100 + s * 1000 + i;
    }

    std::map<uint64_t, LiveSeq> live;
    uint64_t next_sid = 1;

    for (int step = 0; step < 250; ++step) {
        rig.pc.begin_step();
        const int op = (int)rnd(5);
        if ((op == 0 || live.empty()) && live.size() < 6) {
            const auto& stem = stems[(size_t)rnd(4)];
            const int32_t plen = 32 + (int32_t)(rnd(6) * 16);
            std::vector<int32_t> prompt(stem.begin(), stem.begin() + std::min<size_t>(stem.size(), (size_t)plen));
            for (int i = 0; i < 16; ++i) prompt.push_back(5000 + (int32_t)rnd(8));

            std::vector<std::vector<int32_t>> hit_blocks;
            const uint64_t sid = next_sid++;
            const CacheHit hit = rig.pc.lookup(prompt, {}, &hit_blocks, nullptr, sid);

            if (rig.kv.add_sequence(sid) == RAD_OK) {
                if (hit.n_attn_tokens > 0 && !hit_blocks.empty()) {
                    CHECK_OK(rig.kv.adopt(sid, G_FULL, hit_blocks[0], hit.n_attn_tokens));
                }
                int rc = rig.kv.ensure(sid, (int64_t)prompt.size());
                if (rc == RAD_E_FULL) {
                    rig.pc.evict_lru(16);
                    rc = rig.kv.ensure(sid, (int64_t)prompt.size());
                }
                if (rc == RAD_OK) {
                    live[sid] = LiveSeq{ sid, std::move(prompt), hit.n_attn_tokens };
                } else {
                    rig.kv.free_sequence(sid);
                }
            }
        } else if (op == 1 && !live.empty()) {
            /* Advance a live sequence, publish its filled prefix + linear checkpoint on interval,
             * and trigger post-publish trim_sparing under >75% pressure (#962: block 0 MUST survive). */
            auto it = live.begin();
            std::advance(it, (ptrdiff_t)rnd((int64_t)live.size()));
            LiveSeq& seq = it->second;
            const int32_t grow = 16;
            const int64_t want_tok = (int64_t)seq.tokens.size() + grow;
            if (rig.kv.can_grow(seq.sid, want_tok)) {
                if (rig.kv.ensure(seq.sid, want_tok) == RAD_OK) {
                    for (int i = 0; i < grow; ++i) seq.tokens.push_back(9000 + (int32_t)rnd(16));
                    seq.n_filled = (int32_t)seq.tokens.size();
                    const std::vector<std::vector<int32_t>> blks = { rig.kv.block_table(seq.sid, G_FULL) };
                    CHECK_OK(rig.pc.insert(seq.sid, seq.tokens, {}, blks, seq.n_filled));
                    /* Exercise G_GDN CheckpointStore reserve + commit on checkpoint intervals. */
                    if (rig.pc.is_checkpoint(seq.n_filled)) {
                        const BlockHash pkey = rig.pc.prefix_key(seq.tokens, {}, seq.n_filled);
                        int32_t ck_slot = -1;
                        if (rig.pc.reserve_checkpoint(seq.sid, seq.n_filled, pkey, &ck_slot) == RAD_OK) {
                            CHECK(ck_slot >= 0 && ck_slot < rig.kv.checkpoint_slots());
                            void* ptr = rig.kv.checkpoint_ptr(ck_slot);
                            REQUIRE(ptr != nullptr);
                            std::memset(ptr, (int)(seq.sid & 0x7f), (size_t)rig.kv.checkpoint_bytes());
                            rig.pc.commit_checkpoint(pkey);
                        }
                    }
                    (void)rig.pc.trim_sparing(seq.tokens, {}, seq.n_filled, 8);
                    const CacheHit after = rig.pc.probe_hit(seq.tokens, {});
                    CHECK(after.n_attn_tokens >= 16);
                }
            }
        } else if (op == 2 && !live.empty()) {
            auto it = live.begin();
            std::advance(it, (ptrdiff_t)rnd((int64_t)live.size()));
            const uint64_t sid = it->first;
            rig.kv.free_sequence(sid);
            live.erase(it);
        } else if (op == 3) {
            (void)rig.pc.trim(4);
            (void)rig.pc.evict_lru(4);
            (void)rig.pc.sweep_dead();
        } else {
            if (live.empty()) {
                rig.pc.evict_lru(rig.pc.resident());
                (void)rig.pc.sweep_dead();
                CHECK_EQ(rig.kv.pool_bytes_used(G_FULL), 0ll);
            }
        }
        rig.check_invariants(live);
    }

    /* Final drain: freeing all live sequences and clearing prefix cache must return 100% of blocks
     * AND 100% of CheckpointStore slots (zero leaks!). */
    for (const auto& [sid, seq] : live) rig.kv.free_sequence(sid);
    live.clear();
    rig.pc.begin_step();
    rig.pc.clear();
    CHECK_EQ(rig.kv.pool_bytes_used(G_FULL), 0ll);
    CHECK_EQ(rig.kv.free_checkpoint_slots(), rig.kv.checkpoint_slots());
}

/* Regression for ea03f049: saving a prefix cache with session ID 1, loading into a fresh
 * process/rig, and then allocating fresh session ID 1 must NEVER collide or corrupt state. */
TEST(prefix_cache_save_reload_avoids_session_id_collision_with_fresh_sid_1) {
    const std::string path = radtest::tmp_path("kv_state_sid_collision.pcs");

    RealMemRig a;
    REQUIRE_OK(a.init(/*kv_mib=*/1, /*ckpt_slots=*/8));
    IdleTiers ta;
    REQUIRE_OK(a.attach_host_tier(ta));

    std::vector<int32_t> promptA(64);
    for (int i = 0; i < 64; ++i) promptA[(size_t)i] = 1000 + i;
    REQUIRE_OK(a.kv.add_sequence(1));
    REQUIRE_OK(a.kv.ensure(1, 64));
    const std::vector<std::vector<int32_t>> blksA = { a.kv.block_table(1, G_FULL) };
    REQUIRE_OK(a.pc.insert(1, promptA, {}, blksA, 64));
    a.kv.free_sequence(1);
    for (int k = 0; k < 32; ++k) {
        std::vector<TierJob> jobs;
        ta.plan_writeback(1 << 20, &jobs);
        if (jobs.empty()) break;
        for (const auto& j : jobs) ta.report(j, true);
    }

    PrefixCache::FileStats st{};
    REQUIRE_OK(a.pc.save(path, "model-x", a.ck.mem_arena(), &st));
    CHECK(st.entries > 0);

    RealMemRig b;
    REQUIRE_OK(b.init(/*kv_mib=*/1, /*ckpt_slots=*/8));
    IdleTiers tb;
    REQUIRE_OK(b.attach_host_tier(tb));
    REQUIRE_OK(b.pc.load(path, "model-x", b.ck.mem_arena(), &st));
    CHECK(st.entries > 0);

    /* Now allocate brand-new session ID 1 with a DIFFERENT prompt on the reloaded rig. */
    std::vector<int32_t> promptB(64);
    for (int i = 0; i < 64; ++i) promptB[(size_t)i] = 8000 + i;
    REQUIRE_OK(b.kv.add_sequence(1));
    REQUIRE_OK(b.kv.ensure(1, 64));
    const std::vector<std::vector<int32_t>> blksB = { b.kv.block_table(1, G_FULL) };
    REQUIRE_OK(b.pc.insert(1, promptB, {}, blksB, 64));

    std::vector<int32_t> qA = promptA; qA.push_back(7);
    std::vector<int32_t> qB = promptB; qB.push_back(9);
    const auto restorable = b.pc.restorable_from(qA, {});
    REQUIRE(restorable.size() >= 4u);
    CHECK(b.pc.probe_hit(qB, {}).n_attn_tokens >= 48);

    /* Actually restore qA's entries back into VRAM via reserve_blocks + rebind and verify
     * lookup() hits qA without disturbing qB! */
    for (const BlockHash& key : restorable) {
        std::vector<int32_t> rblks;
        REQUIRE_EQ(b.kv.reserve_blocks(G_FULL, 1, &rblks), 1);
        REQUIRE_OK(b.pc.rebind(key, rblks));
    }
    CHECK(b.pc.probe_hit(qA, {}).n_attn_tokens >= 64);
    CHECK(b.pc.probe_hit(qB, {}).n_attn_tokens >= 48);

    b.kv.free_sequence(1);
    b.pc.clear();
    CHECK_EQ(b.kv.pool_bytes_used(G_FULL), 0ll);
}

RAD_TEST_MAIN()
