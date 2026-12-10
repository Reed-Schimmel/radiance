/* ckpt_store_test.cpp -- unit tests for CheckpointStore (memory & NVMe disk modes) and
 * --checkpoint-dir / YAML checkpoint-dir configuration. */
#include "rad_test.h"

#include "device/device.h"
#include "fleet/config.h"
#include "mem/ckpt_store.h"
#include "mem/kv.h"
#include "mem/pools.h"
#include "rad_internal.h"

#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

namespace {

using namespace rad;

struct TempDir : radtest::TempDir {
    TempDir() : radtest::TempDir("ckpt_store", false, true) {}
};

void fill_pattern(void* dst, size_t bytes, uint8_t seed) {
    auto* p = (uint8_t*)dst;
    for (size_t i = 0; i < bytes; ++i)
        p[i] = (uint8_t)((seed * 131u + i * 17u + (i >> 8)) & 0xffu);
}

bool check_pattern(const void* src, size_t bytes, uint8_t seed) {
    const auto* p = (const uint8_t*)src;
    for (size_t i = 0; i < bytes; ++i) {
        const uint8_t want = (uint8_t)((seed * 131u + i * 17u + (i >> 8)) & 0xffu);
        if (p[i] != want) return false;
    }
    return true;
}

/* Simple reusable gate for deterministic writer-thread synchronization in tests. */
struct Gate {
    std::mutex mu;
    std::condition_variable cv;
    bool entered = false;
    bool release = false;

    void wait_entered() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return entered; });
    }
    void open() {
        {
            std::lock_guard<std::mutex> lk(mu);
            release = true;
        }
        cv.notify_all();
    }
    void block_here() {
        std::unique_lock<std::mutex> lk(mu);
        entered = true;
        cv.notify_all();
        cv.wait(lk, [&] { return release; });
    }
};

/* ------------------------------------------------------------------ tests */

TEST(memory_mode_preserves_host_arena_allocator_semantics) {
    CheckpointStore store;
    REQUIRE_EQ(store.open(1024, 1024 * 4), RAD_OK);
    CHECK(store.enabled());
    CHECK(!store.disk_mode());
    CHECK_EQ(store.slot_bytes(), 1024ll);
    CHECK_EQ(store.capacity(), 4ll);
    CHECK_EQ(store.cap_bytes(), 4096ll);
    CHECK_EQ(store.pinned_bytes(), 4096ll);
    CHECK_EQ(store.used_slots(), 0ll);
    CHECK_EQ(store.free_slots(), 4ll);

    int32_t s0 = store.alloc();
    int32_t s1 = store.alloc();
    CHECK(s0 >= 0 && s1 >= 0 && s0 != s1);
    CHECK(store.in_use(s0));
    CHECK(store.in_use(s1));
    CHECK(store.at(s0) != nullptr);
    CHECK(store.at(s1) != nullptr);
    CHECK_EQ(store.used_slots(), 2ll);

    store.free(s0);
    store.free(s0);  /* idempotent double-free */
    CHECK(!store.in_use(s0));
    CHECK_EQ(store.used_slots(), 1ll);

    store.close();
    CHECK(!store.enabled());
}

TEST(disk_mode_round_trip_single_and_multi_slot_byte_exact) {
    TempDir td;
    REQUIRE(!td.path.empty());

    /* Use a non-4096-aligned logical slot size to verify 4096 B stride padding. */
    constexpr int64_t kSlotBytes = 12345;
    constexpr int64_t kSlots     = 6;

    CheckpointStore store;
    REQUIRE_EQ(store.open_disk(td.path.c_str(), kSlotBytes, kSlots), RAD_OK);
    CHECK(store.enabled());
    CHECK(store.disk_mode());
    CHECK_EQ(store.slot_bytes(), kSlotBytes);
    CHECK_EQ(store.stride_bytes(), 16384ll);
    CHECK_EQ(store.capacity(), kSlots);
    CHECK_EQ(store.pinned_bytes(), 16384ll * CheckpointStore::kDefaultStagingSlots);
    CHECK(store.at(0) == nullptr);

    RadStream stream = nullptr;
    REQUIRE_EQ(rad_stream_create(&stream, 0), RAD_OK);

    /* Save all 6 slots with distinct deterministic byte patterns. */
    std::vector<int32_t> slots;
    for (int i = 0; i < kSlots; ++i) {
        int32_t s = store.alloc();
        REQUIRE(s >= 0);
        slots.push_back(s);

        CheckpointStore::SaveHandle sh;
        /* Drain if staging ring is transiently full while saving 6 slots back-to-back. */
        int rc = store.begin_save(s, &sh);
        if (rc == RAD_E_FULL) {
            store.drain();
            rc = store.begin_save(s, &sh);
        }
        REQUIRE_EQ(rc, RAD_OK);
        REQUIRE(sh.ptr != nullptr);
        fill_pattern(sh.ptr, (size_t)kSlotBytes, (uint8_t)(i + 1));
        REQUIRE_EQ(store.record_save_event(sh, 0, stream), RAD_OK);
        store.commit_save(sh);
    }
    CHECK(store.full());
    CHECK_EQ(store.alloc(), -1);
    store.drain();
    CHECK_EQ(store.disk_writes(), (uint64_t)kSlots);

    /* Restore all 6 slots in reverse order and verify byte-exactness. */
    for (int i = (int)kSlots - 1; i >= 0; --i) {
        CheckpointStore::RestoreHandle rh;
        REQUIRE_EQ(store.acquire_restore(slots[(size_t)i], &rh), RAD_OK);
        CHECK(!rh.from_staging);
        REQUIRE(rh.ptr != nullptr);
        CHECK(check_pattern(rh.ptr, (size_t)kSlotBytes, (uint8_t)(i + 1)));
        REQUIRE_EQ(store.record_restore_event(rh, 0, stream), RAD_OK);
        store.finish_restore(rh);
    }
    store.drain();
    CHECK_EQ(store.disk_reads(), (uint64_t)kSlots);

    rad_stream_destroy(stream);
    store.close();
}

TEST(disk_mode_creates_visible_named_file_and_unlinks_on_close) {
    TempDir td;
    REQUIRE(!td.path.empty());

    CheckpointStore store;
    REQUIRE_EQ(store.open_disk(td.path.c_str(), 8192, 2), RAD_OK);

    const std::string path = store.disk_path();
    REQUIRE(!path.empty());

    /* File name must follow radiance-ckpt-<PID>-<N>.bin inside td.path. */
    const std::string fname = std::filesystem::path(path).filename().string();
    const std::string expected_prefix =
        "radiance-ckpt-" + std::to_string((long long)::getpid()) + "-";
    CHECK(fname.rfind(expected_prefix, 0) == 0);
    CHECK(fname.size() > expected_prefix.size() + 4);
    CHECK(fname.substr(fname.size() - 4) == ".bin");

    long long parsed_pid = 0;
    unsigned long long parsed_seq = 0;
    CHECK_EQ(std::sscanf(fname.c_str(), "radiance-ckpt-%lld-%llu.bin", &parsed_pid, &parsed_seq), 2);
    CHECK_EQ(parsed_pid, (long long)::getpid());

    /* Visible on the filesystem while open. */
    struct stat st{};
    REQUIRE_EQ(::stat(path.c_str(), &st), 0);
    CHECK(S_ISREG(st.st_mode));

    /* Cleanly unlinked on close(). */
    store.close();
    CHECK(store.disk_path().empty());
    errno = 0;
    CHECK_EQ(::stat(path.c_str(), &st), -1);
    CHECK_EQ(errno, ENOENT);
}

TEST(disk_mode_large_slot_parallel_io_round_trip) {
    TempDir td;
    REQUIRE(!td.path.empty());

    /* >= 1 MiB exercises the 4-thread parallel DirectFile::read_at / write_at path. */
    constexpr int64_t kSlotBytes = (2 << 20) + 777;
    CheckpointStore store;
    REQUIRE_EQ(store.open_disk(td.path.c_str(), kSlotBytes, 2), RAD_OK);

    int32_t s0 = store.alloc();
    int32_t s1 = store.alloc();
    REQUIRE(s0 >= 0 && s1 >= 0);

    CheckpointStore::SaveHandle sh0, sh1;
    REQUIRE_EQ(store.begin_save(s0, &sh0), RAD_OK);
    fill_pattern(sh0.ptr, (size_t)kSlotBytes, 0x3A);
    store.commit_save(sh0);

    REQUIRE_EQ(store.begin_save(s1, &sh1), RAD_OK);
    fill_pattern(sh1.ptr, (size_t)kSlotBytes, 0x9C);
    store.commit_save(sh1);

    store.drain();
    CHECK_EQ(store.disk_writes(), 2ull);

    CheckpointStore::RestoreHandle rh0, rh1;
    REQUIRE_EQ(store.acquire_restore(s0, &rh0), RAD_OK);
    CHECK(check_pattern(rh0.ptr, (size_t)kSlotBytes, 0x3A));
    store.finish_restore(rh0);

    REQUIRE_EQ(store.acquire_restore(s1, &rh1), RAD_OK);
    CHECK(check_pattern(rh1.ptr, (size_t)kSlotBytes, 0x9C));
    store.finish_restore(rh1);

    CHECK_EQ(store.disk_reads(), 2ull);
    store.close();
}

TEST(restore_hits_in_flight_write_directly_from_staging_without_disk_read) {
    TempDir td;
    REQUIRE(!td.path.empty());

    constexpr int64_t kSlotBytes = 8192;
    CheckpointStore store;
    REQUIRE_EQ(store.open_disk(td.path.c_str(), kSlotBytes, 4), RAD_OK);

    Gate gate;
    store.set_write_delay_hook([&](int32_t) { gate.block_here(); });

    int32_t s = store.alloc();
    REQUIRE(s >= 0);

    CheckpointStore::SaveHandle sh;
    REQUIRE_EQ(store.begin_save(s, &sh), RAD_OK);
    fill_pattern(sh.ptr, (size_t)kSlotBytes, 0x55);
    store.commit_save(sh);

    /* Wait until writer thread has picked up the slot and is paused before disk I/O. */
    gate.wait_entered();

    /* Restore must hit staging directly with zero disk reads. */
    CheckpointStore::RestoreHandle rh;
    REQUIRE_EQ(store.acquire_restore(s, &rh), RAD_OK);
    CHECK(rh.from_staging);
    CHECK_EQ(store.staging_hits(), 1ull);
    CHECK_EQ(store.disk_reads(), 0ull);
    CHECK(check_pattern(rh.ptr, (size_t)kSlotBytes, 0x55));

    /* Release the writer while restore still holds the staging buffer (pins it safely). */
    gate.open();
    store.drain();
    CHECK_EQ(store.disk_writes(), 1ull);

    /* Still valid until finish_restore(). */
    CHECK(check_pattern(rh.ptr, (size_t)kSlotBytes, 0x55));
    store.finish_restore(rh);

    /* Now that the write is finished and staging is released, a second restore reads from disk. */
    CheckpointStore::RestoreHandle rh2;
    REQUIRE_EQ(store.acquire_restore(s, &rh2), RAD_OK);
    CHECK(!rh2.from_staging);
    CHECK_EQ(store.disk_reads(), 1ull);
    CHECK(check_pattern(rh2.ptr, (size_t)kSlotBytes, 0x55));
    store.finish_restore(rh2);

    store.close();
}

TEST(free_during_in_flight_write_defers_recycling_until_writer_finishes) {
    TempDir td;
    REQUIRE(!td.path.empty());

    constexpr int64_t kSlotBytes = 4096;
    CheckpointStore store;
    /* Capacity 1 so we can prove alloc() cannot reuse the doomed slot while writer holds it. */
    REQUIRE_EQ(store.open_disk(td.path.c_str(), kSlotBytes, 1), RAD_OK);

    Gate gate;
    store.set_write_delay_hook([&](int32_t) { gate.block_here(); });

    int32_t s = store.alloc();
    REQUIRE_EQ(s, 0);

    CheckpointStore::SaveHandle sh;
    REQUIRE_EQ(store.begin_save(s, &sh), RAD_OK);
    fill_pattern(sh.ptr, (size_t)kSlotBytes, 0x77);
    store.commit_save(sh);

    gate.wait_entered();

    /* Free while write is in flight -> marked doomed, not yet recycled. */
    store.free(s);
    CHECK(!store.in_use(s));
    CHECK_EQ(store.doomed_frees(), 1ull);
    CHECK_EQ(store.used_slots(), 1ll);
    CHECK_EQ(store.alloc(), -1);  /* cannot race on slot 0 while writer is active */

    /* Restore on a doomed slot must be refused. */
    CheckpointStore::RestoreHandle rh;
    CHECK_EQ(store.acquire_restore(s, &rh), RAD_E_INVAL);

    /* Unblock writer -> writer skips doomed disk write and recycles slot 0 cleanly. */
    gate.open();
    store.drain();

    CHECK_EQ(store.used_slots(), 0ll);
    CHECK_EQ(store.free_slots(), 1ll);
    CHECK_EQ(store.disk_writes(), 0ull);  /* doomed slot skipped disk I/O */

    int32_t s_reused = store.alloc();
    CHECK_EQ(s_reused, 0);
    store.close();
}

TEST(staging_ring_backpressure_skips_save_cleanly_without_stalling) {
    TempDir td;
    REQUIRE(!td.path.empty());

    constexpr int64_t kSlotBytes = 4096;
    CheckpointStore store;
    REQUIRE_EQ(store.open_disk(td.path.c_str(), kSlotBytes, 4, /*staging_slots=*/2), RAD_OK);

    Gate gate;
    std::atomic<int> hooked{0};
    store.set_write_delay_hook([&](int32_t) {
        if (hooked.fetch_add(1) == 0) gate.block_here();
    });

    int32_t s0 = store.alloc();
    int32_t s1 = store.alloc();
    int32_t s2 = store.alloc();
    REQUIRE(s0 >= 0 && s1 >= 0 && s2 >= 0);

    /* Occupy both staging buffers with in-flight saves. */
    CheckpointStore::SaveHandle sh0, sh1, sh2;
    REQUIRE_EQ(store.begin_save(s0, &sh0), RAD_OK);
    fill_pattern(sh0.ptr, (size_t)kSlotBytes, 1);
    store.commit_save(sh0);
    gate.wait_entered();

    REQUIRE_EQ(store.begin_save(s1, &sh1), RAD_OK);
    fill_pattern(sh1.ptr, (size_t)kSlotBytes, 2);
    store.commit_save(sh1);

    /* Third concurrent save must hit backpressure and return RAD_E_FULL immediately. */
    CHECK_EQ(store.begin_save(s2, &sh2), RAD_E_FULL);
    CHECK_EQ(store.backpressure_skips(), 1ull);

    /* Release the writer and drain -> staging buffers become free again. */
    gate.open();
    store.drain();

    REQUIRE_EQ(store.begin_save(s2, &sh2), RAD_OK);
    fill_pattern(sh2.ptr, (size_t)kSlotBytes, 3);
    store.commit_save(sh2);
    store.drain();
    CHECK_EQ(store.disk_writes(), 3ull);

    store.close();
}

TEST(kv_manager_checkpoint_save_and_restore_work_with_disk_staging_buffer) {
    TempDir td;
    REQUIRE(!td.path.empty());

    std::vector<KVGroupInfo> groups;
    groups.push_back(KVGroupInfo{});  /* sentinel at index 0 */
    {
        KVGroupInfo g{};
        g.name              = "gdn";
        g.decl.kind         = RAD_KV_LINEAR;
        g.decl.dtype        = RAD_F32;
        g.decl.n_head_kv    = 2;
        g.decl.state_dim[0] = 8;
        g.decl.state_dim[1] = 8;
        g.layers            = { 0, 1 };
        groups.push_back(g);
    }

    Config cfg;
    cfg.max_seqs = 4;
    cfg.max_ctx  = 64;
    cfg.vram_weights_mib = 1;
    cfg.vram_kv_mib = 1;
    cfg.checkpoint_slots = 2;

    Pools pools;
    REQUIRE_EQ(pools.configure(cfg, (int64_t)2 << 20, &rad_malloc_allocator(),
                               &rad_malloc_allocator()), RAD_OK);
    KVManager kv;
    REQUIRE_EQ(kv.configure(groups, cfg, pools.kv()), RAD_OK);
    REQUIRE(kv.checkpoint_bytes() > 0);
    const int64_t layer_bytes = kv.plan(1)->layer_bytes_per_state();
    REQUIRE(layer_bytes > 0);

    CheckpointStore store;
    REQUIRE_EQ(store.open_disk(td.path.c_str(), kv.checkpoint_bytes(), 2), RAD_OK);
    kv.set_checkpoint_store(&store, 0);

    REQUIRE_EQ(kv.add_sequence(1), RAD_OK);
    REQUIRE_EQ(kv.add_sequence(2), RAD_OK);
    REQUIRE_EQ(kv.ensure(1, 1), RAD_OK);
    REQUIRE_EQ(kv.ensure(2, 1), RAD_OK);

    int32_t st1 = kv.state_slot(1, 1);
    int32_t st2 = kv.state_slot(2, 1);
    REQUIRE(st1 >= 0 && st2 >= 0 && st1 != st2);

    /* Fill sequence 1's state across both layers with distinct bytes. */
    for (int32_t l = 0; l < 2; ++l) {
        fill_pattern(kv.state_ptr(1, l, st1), (size_t)layer_bytes, (uint8_t)(0x10 + l));
        std::memset(kv.state_ptr(1, l, st2), 0, (size_t)layer_bytes);
    }

    int32_t ck = -1;
    REQUIRE_EQ(kv.alloc_checkpoint(&ck), RAD_OK);

    RadStream stream = nullptr;
    REQUIRE_EQ(rad_stream_create(&stream, 0), RAD_OK);

    int32_t slots1[2] = { -1, st1 };
    int32_t slots2[2] = { -1, st2 };

    CheckpointStore::SaveHandle sh;
    REQUIRE_EQ(store.begin_save(ck, &sh), RAD_OK);
    REQUIRE_EQ(kv.checkpoint_save(slots1, 2, ck, stream, nullptr, sh.ptr), RAD_OK);
    REQUIRE_EQ(store.record_save_event(sh, 0, stream), RAD_OK);
    store.commit_save(sh);
    store.drain();

    CheckpointStore::RestoreHandle rh;
    REQUIRE_EQ(store.acquire_restore(ck, &rh), RAD_OK);
    CHECK(!rh.from_staging);
    REQUIRE_EQ(kv.checkpoint_restore(slots2, 2, ck, stream, nullptr, rh.ptr), RAD_OK);
    REQUIRE_EQ(store.record_restore_event(rh, 0, stream), RAD_OK);
    store.finish_restore(rh);
    REQUIRE_EQ(rad_stream_sync(stream), RAD_OK);

    for (int32_t l = 0; l < 2; ++l)
        CHECK(check_pattern(kv.state_ptr(1, l, st2), (size_t)layer_bytes, (uint8_t)(0x10 + l)));

    rad_stream_destroy(stream);
    store.close();
}

TEST(disk_mode_force_buffered_opens_without_o_direct_and_round_trips) {
    TempDir td;
    REQUIRE(!td.path.empty());

    constexpr int64_t kSlotBytes = 10000;
    CheckpointStore store;
    REQUIRE_EQ(store.open_disk(td.path.c_str(), kSlotBytes, 4,
                               CheckpointStore::kDefaultStagingSlots,
                               /*allow_buffered=*/false, /*force_buffered=*/true), RAD_OK);
    CHECK(store.enabled());
    CHECK(store.disk_mode());
    CHECK(!store.direct());  /* explicitly buffered, never O_DIRECT */

    int32_t s0 = store.alloc();
    int32_t s1 = store.alloc();
    REQUIRE(s0 >= 0 && s1 >= 0);

    CheckpointStore::SaveHandle sh0, sh1;
    REQUIRE_EQ(store.begin_save(s0, &sh0), RAD_OK);
    fill_pattern(sh0.ptr, (size_t)kSlotBytes, 0xA1);
    store.commit_save(sh0);

    REQUIRE_EQ(store.begin_save(s1, &sh1), RAD_OK);
    fill_pattern(sh1.ptr, (size_t)kSlotBytes, 0xB2);
    store.commit_save(sh1);
    store.drain();
    CHECK_EQ(store.disk_writes(), 2ull);

    CheckpointStore::RestoreHandle rh0, rh1;
    REQUIRE_EQ(store.acquire_restore(s0, &rh0), RAD_OK);
    CHECK(!rh0.from_staging);
    CHECK(check_pattern(rh0.ptr, (size_t)kSlotBytes, 0xA1));
    store.finish_restore(rh0);

    REQUIRE_EQ(store.acquire_restore(s1, &rh1), RAD_OK);
    CHECK(!rh1.from_staging);
    CHECK(check_pattern(rh1.ptr, (size_t)kSlotBytes, 0xB2));
    store.finish_restore(rh1);
    CHECK_EQ(store.disk_reads(), 2ull);

    store.close();
}

TEST(yaml_checkpoint_dir_key_parses_under_defaults_and_models) {
    const std::string yaml = R"(
defaults:
  checkpoint-dir: /mnt/nvme/default-ckpts
  checkpoint-io: buffered
  checkpoint-staging-slots: 8
models:
  m1:
    model: /models/m1.rad
  m2:
    model: /models/m2.rad
    checkpoint-dir: /mnt/nvme/m2-ckpts
    checkpoint-io: direct
    checkpoint-staging-slots: 4
)";
    fleet::FleetConfig fc;
    REQUIRE_EQ(fleet::parse(yaml, "ckpt_store_test.yaml", &fc), RAD_OK);
    REQUIRE_EQ(fc.models.size(), 2u);
    CHECK_EQ(fc.models[0].cfg.checkpoint_dir, std::string("/mnt/nvme/default-ckpts"));
    CHECK_EQ(fc.models[0].cfg.checkpoint_io, std::string("buffered"));
    CHECK_EQ(fc.models[0].cfg.checkpoint_staging_slots, 8);
    CHECK_EQ(fc.models[1].cfg.checkpoint_dir, std::string("/mnt/nvme/m2-ckpts"));
    CHECK_EQ(fc.models[1].cfg.checkpoint_io, std::string("direct"));
    CHECK_EQ(fc.models[1].cfg.checkpoint_staging_slots, 4);

    const std::string bad_yaml = R"(
models:
  m1:
    model: /models/m1.rad
    checkpoint-io: bogus
)";
    fleet::FleetConfig bad_fc;
    CHECK_EQ(fleet::parse(bad_yaml, "bad_ckpt_io.yaml", &bad_fc), RAD_E_INVAL);

    const std::string bad_staging_yaml = R"(
models:
  m1:
    model: /models/m1.rad
    checkpoint-staging-slots: 1
)";
    fleet::FleetConfig bad_staging_fc;
    CHECK_EQ(fleet::parse(bad_staging_yaml, "bad_ckpt_staging.yaml", &bad_staging_fc), RAD_E_INVAL);
}

TEST(free_during_active_restore_defers_recycling_until_finish_restore) {
    TempDir td;
    REQUIRE(!td.path.empty());

    constexpr int64_t kSlotBytes = 8192;
    CheckpointStore store;
    /* Capacity 1 so we can verify alloc() cannot recycle slot 0 during active restore. */
    REQUIRE_EQ(store.open_disk(td.path.c_str(), kSlotBytes, 1), RAD_OK);

    int32_t s = store.alloc();
    REQUIRE_EQ(s, 0);

    CheckpointStore::SaveHandle sh;
    REQUIRE_EQ(store.begin_save(s, &sh), RAD_OK);
    fill_pattern(sh.ptr, (size_t)kSlotBytes, 0x42);
    store.commit_save(sh);
    store.drain();

    /* Acquire restore from disk. */
    CheckpointStore::RestoreHandle rh;
    REQUIRE_EQ(store.acquire_restore(s, &rh), RAD_OK);
    CHECK(!rh.from_staging);
    CHECK(store.has_active_restore(s));
    CHECK(check_pattern(rh.ptr, (size_t)kSlotBytes, 0x42));

    /* Concurrently free(s) (e.g. /reset_prefix_cache) during active restore window. */
    store.free(s);
    CHECK(!store.in_use(s));             /* immediately invisible to new lookups */
    CHECK(store.has_active_restore(s));  /* still pinned by active restore */
    CHECK_EQ(store.doomed_frees(), 1ull);
    CHECK_EQ(store.used_slots(), 1ll);   /* bitmap slot NOT recycled yet */
    CHECK_EQ(store.alloc(), -1);         /* cannot reuse slot 0 prematurely */

    /* Another restore on the doomed slot must be refused. */
    CheckpointStore::RestoreHandle rh2;
    CHECK_EQ(store.acquire_restore(s, &rh2), RAD_E_INVAL);

    /* Staging buffer contents remain intact until finish_restore(). */
    CHECK(check_pattern(rh.ptr, (size_t)kSlotBytes, 0x42));

    /* Finishing the restore completes the deferred free and recycles slot 0 cleanly. */
    store.finish_restore(rh);
    CHECK(!store.has_active_restore(s));
    CHECK_EQ(store.used_slots(), 0ll);
    CHECK_EQ(store.free_slots(), 1ll);
    CHECK_EQ(store.alloc(), 0);

    /* Combined race: free(s) while BOTH write is in flight AND staging-hit restore is active. */
    Gate gate;
    store.set_write_delay_hook([&](int32_t) { gate.block_here(); });
    CheckpointStore::SaveHandle sh2;
    REQUIRE_EQ(store.begin_save(0, &sh2), RAD_OK);
    fill_pattern(sh2.ptr, (size_t)kSlotBytes, 0x63);
    store.commit_save(sh2);
    gate.wait_entered();

    CheckpointStore::RestoreHandle rh_stage;
    REQUIRE_EQ(store.acquire_restore(0, &rh_stage), RAD_OK);
    CHECK(rh_stage.from_staging);
    store.free(0);
    CHECK(!store.in_use(0));
    CHECK_EQ(store.alloc(), -1);

    /* Writer finishes first, but slot 0 must stay held until rh_stage is finished. */
    gate.open();
    store.drain();
    CHECK_EQ(store.used_slots(), 1ll);
    CHECK_EQ(store.alloc(), -1);
    CHECK(check_pattern(rh_stage.ptr, (size_t)kSlotBytes, 0x63));

    store.finish_restore(rh_stage);
    CHECK_EQ(store.used_slots(), 0ll);
    CHECK_EQ(store.alloc(), 0);
    store.close();
}

TEST(write_failed_slot_reports_error_and_retires_cleanly) {
    TempDir td;
    REQUIRE(!td.path.empty());

    constexpr int64_t kSlotBytes = 4096;
    CheckpointStore store;
    REQUIRE_EQ(store.open_disk(td.path.c_str(), kSlotBytes, 2), RAD_OK);

    bool fail_writes = true;
    store.set_write_fail_hook([&](int32_t) { return fail_writes; });

    int32_t s = store.alloc();
    REQUIRE_EQ(s, 0);

    CheckpointStore::SaveHandle sh;
    REQUIRE_EQ(store.begin_save(s, &sh), RAD_OK);
    fill_pattern(sh.ptr, (size_t)kSlotBytes, 0x19);
    store.commit_save(sh);
    store.drain();

    /* Slot is marked write_failed and acquire_restore() returns RAD_E_IO. */
    CHECK(store.in_use(s));
    CHECK(store.write_failed(s));
    CHECK_EQ(store.disk_writes(), 0ull);
    CheckpointStore::RestoreHandle rh;
    CHECK_EQ(store.acquire_restore(s, &rh), RAD_E_IO);

    /* Retiring (freeing) the poisoned slot recycles it cleanly with write_failed cleared. */
    store.free(s);
    CHECK(!store.in_use(s));
    CHECK(!store.write_failed(s));
    CHECK_EQ(store.used_slots(), 0ll);

    fail_writes = false;
    int32_t s_new = store.alloc();
    REQUIRE(s_new >= 0);
    CHECK(!store.write_failed(s_new));
    REQUIRE_EQ(store.begin_save(s_new, &sh), RAD_OK);
    fill_pattern(sh.ptr, (size_t)kSlotBytes, 0x2A);
    store.commit_save(sh);
    store.drain();
    CHECK(!store.write_failed(s_new));
    REQUIRE_EQ(store.acquire_restore(s_new, &rh), RAD_OK);
    CHECK(check_pattern(rh.ptr, (size_t)kSlotBytes, 0x2A));
    store.finish_restore(rh);

    store.close();
}

TEST(abort_save_syncs_recorded_events_before_releasing_staging_buffer) {
    TempDir td;
    REQUIRE(!td.path.empty());

    constexpr int64_t kSlotBytes = 4096;
    CheckpointStore store;
    /* Single staging buffer so reuse proves abort_save() returned it to Free after syncing. */
    REQUIRE_EQ(store.open_disk(td.path.c_str(), kSlotBytes, 2, /*staging_slots=*/1), RAD_OK);

    RadStream stream0 = nullptr;
    RadStream stream1 = nullptr;
    REQUIRE_EQ(rad_stream_create(&stream0, 0), RAD_OK);
    REQUIRE_EQ(rad_stream_create(&stream1, 0), RAD_OK);

    int32_t s = store.alloc();
    REQUIRE(s >= 0);

    CheckpointStore::SaveHandle sh;
    REQUIRE_EQ(store.begin_save(s, &sh), RAD_OK);
    fill_pattern(sh.ptr, (size_t)kSlotBytes, 0x7E);
    REQUIRE_EQ(store.record_save_event(sh, 0, stream0), RAD_OK);
    REQUIRE_EQ(store.record_save_event(sh, 1, stream1), RAD_OK);

    /* Abort before commit_save(): must sync both recorded events and return buffer to Free. */
    store.abort_save(sh);

    /* Staging buffer is immediately reusable for a subsequent save + restore. */
    CheckpointStore::SaveHandle sh2;
    REQUIRE_EQ(store.begin_save(s, &sh2), RAD_OK);
    fill_pattern(sh2.ptr, (size_t)kSlotBytes, 0x8F);
    REQUIRE_EQ(store.record_save_event(sh2, 0, stream0), RAD_OK);
    store.commit_save(sh2);
    store.drain();

    CheckpointStore::RestoreHandle rh;
    REQUIRE_EQ(store.acquire_restore(s, &rh), RAD_OK);
    CHECK(check_pattern(rh.ptr, (size_t)kSlotBytes, 0x8F));
    store.finish_restore(rh);

    rad_stream_destroy(stream1);
    rad_stream_destroy(stream0);
    store.close();
}

TEST(open_disk_sweeps_stale_dead_pid_files) {
    TempDir td;
    REQUIRE(!td.path.empty());

    /* Create a stale checkpoint file belonging to a dead PID. */
    const std::string dead_path = td.path + "/radiance-ckpt-999999-0.bin";
    {
        std::ofstream ofs(dead_path, std::ios::binary);
        ofs << "stale";
    }
    struct stat st{};
    REQUIRE_EQ(::stat(dead_path.c_str(), &st), 0);

    /* Standalone CheckpointStore::open_disk() must sweep the dead-PID file. */
    CheckpointStore store;
    REQUIRE_EQ(store.open_disk(td.path.c_str(), 4096, 2), RAD_OK);

    errno = 0;
    CHECK_EQ(::stat(dead_path.c_str(), &st), -1);
    CHECK_EQ(errno, ENOENT);

    store.close();
}

TEST(open_disk_handles_stale_own_pid_file_without_eexist) {
    TempDir td;
    REQUIRE(!td.path.empty());

    const long long self_pid = (long long)::getpid();

    /* Keep one live store open in td.path to verify sweep does NOT delete our own live file. */
    CheckpointStore live_store;
    REQUIRE_EQ(live_store.open_disk(td.path.c_str(), 4096, 2), RAD_OK);
    const std::string live_path = live_store.disk_path();

    /* Simulate container PID-1 restart after SIGKILL: pre-create a stale file with our own PID. */
    const std::string stale_own =
        td.path + "/radiance-ckpt-" + std::to_string(self_pid) + "-0.bin";
    if (stale_own != live_path) {
        std::ofstream ofs(stale_own, std::ios::binary);
        ofs << "stale-pid1";
    }

    CheckpointStore store2;
    REQUIRE_EQ(store2.open_disk(td.path.c_str(), 4096, 2), RAD_OK);
    CHECK(!store2.disk_path().empty());
    CHECK(store2.disk_path() != live_path);

    /* Live store's file must still exist; stale own-PID file must have been swept. */
    struct stat st{};
    CHECK_EQ(::stat(live_path.c_str(), &st), 0);
    if (stale_own != live_path && stale_own != store2.disk_path()) {
        errno = 0;
        CHECK_EQ(::stat(stale_own.c_str(), &st), -1);
        CHECK_EQ(errno, ENOENT);
    }

    store2.close();
    live_store.close();
}

/* Freeing a slot between begin_save() and commit_save()/abort_save() must defer bitmap recycling
 * until commit_save() drains or abort_save() runs, preventing slot reuse mid-build. */
TEST(free_during_save_building_defers_recycling_until_abort_or_commit) {
    TempDir td;
    REQUIRE(!td.path.empty());

    constexpr int64_t kSlotBytes = 4096;
    CheckpointStore store;
    REQUIRE_EQ(store.open_disk(td.path.c_str(), kSlotBytes, 1, /*staging_slots=*/2), RAD_OK);

    /* Case 1: begin_save -> free -> alloc must fail -> abort_save reaps the doomed slot. */
    const int32_t s0 = store.alloc();
    REQUIRE_EQ(s0, 0);
    CheckpointStore::SaveHandle sh;
    REQUIRE_EQ(store.begin_save(s0, &sh), RAD_OK);
    store.free(s0);
    CHECK_EQ(store.used_slots(), 1ll);
    CHECK_EQ(store.alloc(), -1);
    store.abort_save(sh);
    CHECK_EQ(store.used_slots(), 0ll);

    /* Case 2: begin_save -> free -> alloc must fail -> commit_save skips I/O and reaps on drain. */
    const int32_t s1 = store.alloc();
    REQUIRE_EQ(s1, 0);
    REQUIRE_EQ(store.begin_save(s1, &sh), RAD_OK);
    store.free(s1);
    CHECK_EQ(store.alloc(), -1);
    store.commit_save(sh);
    store.drain();
    CHECK_EQ(store.used_slots(), 0ll);
    CHECK_EQ(store.disk_writes(), 0ull);

    store.close();
}

TEST(concurrent_open_disk_in_same_dir_preserves_every_live_backing_file) {
    TempDir td;
    REQUIRE(!td.path.empty());

    constexpr int kThreads = 6;
    std::vector<CheckpointStore> stores(kThreads);
    std::vector<int> rcs(kThreads, RAD_E_IO);
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            rcs[(size_t)t] = stores[(size_t)t].open_disk(td.path.c_str(), 4096, 2, 2);
        });
    }
    for (auto& w : workers) w.join();

    for (int t = 0; t < kThreads; ++t) {
        REQUIRE_EQ(rcs[(size_t)t], RAD_OK);
        struct stat st{};
        CHECK_EQ(::stat(stores[(size_t)t].disk_path().c_str(), &st), 0);
        stores[(size_t)t].close();
    }
}

}  /* namespace */

RAD_TEST_MAIN()
