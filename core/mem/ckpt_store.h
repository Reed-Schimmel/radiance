/* ckpt_store.h -- linear-state and sliding-window checkpoint snapshot store.
 *
 * Wraps two storage backends behind one fixed-slot bitmap allocator:
 *   - Memory mode (default, when --checkpoint-dir is unset): delegates directly to HostArena
 *     (all slots in pinned host RAM, zero overhead, zero background threads).
 *   - Disk mode (when --checkpoint-dir is set): backs slots with a visible named sparse file
 *     (`radiance-ckpt-<PID>-<N>.bin`, O_CREAT | O_EXCL | O_RDWR | O_DIRECT via DirectFile) padded
 *     to 4096 B per slot, unlinked cleanly on close() (and swept on startup if left behind by a
 *     crash), using a small pinned staging ring (default 2 slots) and a background writer thread
 *     with 4-thread parallel I/O for large slots. Only the staging ring counts against pinned
 *     host RAM.
 *
 * Concurrency:
 *   - Memory mode is single-threaded (engine thread), matching HostArena.
 *   - Disk mode shares the bitmap and staging ring between the engine thread and the background
 *     writer thread under an internal mutex. Disk I/O and RadEvent waits always run outside the
 *     mutex so neither the engine thread nor HTTP/cancel threads stall.
 */
#pragma once
#include "device/directio.h"
#include "mem/hostarena.h"
#include "rad_core.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace rad {

class CheckpointStore {
public:
    static constexpr int kDefaultStagingSlots = 2;

    struct SaveHandle {
        int32_t buf_idx = -1;
        int32_t slot    = -1;
        void*   ptr     = nullptr;
    };

    struct RestoreHandle {
        int32_t buf_idx      = -1;
        int32_t slot         = -1;
        void*   ptr          = nullptr;
        bool    from_staging = false;
    };

    CheckpointStore() = default;
    ~CheckpointStore();
    CheckpointStore(const CheckpointStore&)            = delete;
    CheckpointStore& operator=(const CheckpointStore&) = delete;

    /* Memory mode: identical semantics to HostArena::open(). */
    int  open(int64_t slot_bytes, int64_t cap_bytes);

    /* Disk mode: visible named sparse file (`radiance-ckpt-<PID>-<N>.bin`) in `dir` holding
     * `n_slots` slots of `slot_bytes` (padded on disk to DirectFile::alignment()), with
     * `staging_slots` pinned staging buffers. Unlinked on close(). When `force_buffered` is true,
     * opens directly without O_DIRECT (Linux page cache, no warning). */
    int  open_disk(const char* dir, int64_t slot_bytes, int64_t n_slots,
                   int staging_slots = kDefaultStagingSlots, bool allow_buffered = true,
                   bool force_buffered = false);

    void close();

    bool               enabled() const      { return disk_mode_ ? file_.is_open() : arena_.enabled(); }
    bool               disk_mode() const    { return disk_mode_; }
    HostArena*         mem_arena()          { return disk_mode_ ? nullptr : &arena_; }
    const HostArena*   mem_arena() const    { return disk_mode_ ? nullptr : &arena_; }
    bool               direct() const       { return disk_mode_ && file_.direct(); }
    const std::string& disk_path() const    { return disk_path_; }
    int64_t slot_bytes() const   { return disk_mode_ ? slot_bytes_ : arena_.slot_bytes(); }
    int64_t stride_bytes() const { return disk_mode_ ? stride_bytes_ : arena_.slot_bytes(); }
    int64_t capacity() const     { return disk_mode_ ? cap_slots_ : arena_.capacity(); }
    int64_t cap_bytes() const    { return disk_mode_ ? stride_bytes_ * cap_slots_ : arena_.cap_bytes(); }
    int64_t pinned_bytes() const {
        return disk_mode_ ? stride_bytes_ * (int64_t)staging_.size() : arena_.cap_bytes();
    }

    int64_t used_slots() const;
    int64_t free_slots() const { return capacity() - used_slots(); }
    bool    full() const       { return used_slots() >= capacity(); }

    /* Pinned RAM required by the staging ring in disk mode for a slot of `slot_bytes`. */
    static int64_t staging_bytes_for(int64_t slot_bytes, int staging_slots = kDefaultStagingSlots);

    /* Bitmap slot allocator. In disk mode, freeing a slot whose background write or restore is
     * still in flight marks it doomed and defers bitmap recycling until both finish. */
    int32_t alloc();
    void    free(int32_t slot);
    bool    in_use(int32_t slot) const;
    /* True when a background disk write for `slot` failed (I/O or event error). */
    bool    write_failed(int32_t slot) const;
    /* True when `slot` has an active acquire_restore()..finish_restore() handle pinning it. */
    bool    has_active_restore(int32_t slot) const;
    /* True when a memory-mode slot is pinned for an off-lock prefix-cache save. */
    bool    is_pinned(int32_t slot) const { return !disk_mode_ && arena_.is_pinned(slot); }

    /* Memory-mode direct pointer (nullptr in disk mode). */
    void*   at(int32_t slot) const { return disk_mode_ ? nullptr : arena_.at(slot); }

    /* ---------------- Disk-mode save path ---------------- */

    /* Acquire a pinned staging buffer to receive D2H copies for `slot`. Returns RAD_E_FULL under
     * staging-ring backpressure (all staging buffers busy) so decode never stalls. */
    int  begin_save(int32_t slot, SaveHandle* out);

    /* Record a D2H completion event for `rank_idx` on `stream` (must be called with `rank_idx`'s
     * device bound). The writer thread syncs all recorded events before writing to disk. */
    int  record_save_event(const SaveHandle& h, size_t rank_idx, RadStream stream);

    /* Hand off the staged slot to the background writer thread. */
    void commit_save(const SaveHandle& h);

    /* Release a staging buffer if D2H enqueue failed before commit_save(). */
    void abort_save(const SaveHandle& h);

    /* ---------------- Disk-mode restore path ---------------- */

    /* Acquire a pinned staging buffer holding `slot`'s bytes. If `slot` is still in staging
     * (in-flight write), returns that staging buffer directly with `out->from_staging = true`
     * (zero disk read). Otherwise reads from disk into a free staging buffer (outside the lock).
     *
     * Same-stream ordering precondition on staging hits (`out->from_staging == true`): if D2H save
     * events were recorded via record_save_event(), the caller must enqueue H2D restore copies on
     * the same stream per rank (so device stream ordering guarantees D2H completes before H2D reads
     * `out->ptr`), or synchronize the save stream before reading `out->ptr` from host/other streams. */
    int  acquire_restore(int32_t slot, RestoreHandle* out);

    /* Record an H2D completion event for `rank_idx` on `stream` so the staging buffer is not
     * recycled until the device has finished reading it. */
    int  record_restore_event(const RestoreHandle& h, size_t rank_idx, RadStream stream);

    /* Finish the restore handoff (releases immediately if no H2D events were recorded, otherwise
     * recycles asynchronously once all recorded events complete). */
    void finish_restore(const RestoreHandle& h);

    /* Wait for all in-flight writes and pending H2D restore events to finish. */
    void drain();

    /* Diagnostics / test counters. */
    uint64_t staging_hits() const       { return staging_hits_.load(std::memory_order_relaxed); }
    uint64_t disk_reads() const         { return disk_reads_.load(std::memory_order_relaxed); }
    uint64_t disk_writes() const        { return disk_writes_.load(std::memory_order_relaxed); }
    uint64_t backpressure_skips() const { return backpressure_skips_.load(std::memory_order_relaxed); }
    uint64_t doomed_frees() const       { return doomed_frees_.load(std::memory_order_relaxed); }

    /* Test hook: invoked on the writer thread right before writing a slot to disk. */
    void set_write_delay_hook(std::function<void(int32_t slot)> hook);
    /* Test hook: invoked on the writer thread right before parallel_io(); returning true injects
     * a RAD_E_IO write failure for `slot`. */
    void set_write_fail_hook(std::function<bool(int32_t slot)> hook);

private:
    enum class BufState { Free, SaveBuilding, SaveInFlight, RestoreBusy };

    struct SlotMeta {
        int32_t in_flight_buf   = -1;
        int     active_restores = 0;   /* active acquire_restore()..finish_restore() holders */
        bool    save_building   = false; /* between begin_save() and commit_save()/abort_save() */
        bool    doomed          = false;
        bool    write_failed    = false;
    };

    struct EvPool {
        std::vector<RadEvent> ev;
        std::vector<uint8_t>  on;
        void collect(std::vector<RadEvent>& out) const {
            for (size_t i = 0; i < ev.size(); ++i)
                if (i < on.size() && on[i] && ev[i]) out.push_back(ev[i]);
        }
        void clear_active() { std::fill(on.begin(), on.end(), (uint8_t)0); }
        void destroy() { for (RadEvent e : ev) if (e) rad_event_destroy(e); }
    };

    struct StagingBuf {
        void*    ptr                = nullptr;
        BufState state              = BufState::Free;
        int32_t  slot               = -1;
        bool     writer_done        = true;
        int      active_restores    = 0;
        bool     restore_ev_pending = false;
        EvPool   save_ev;
        EvPool   restore_ev;
    };

    bool is_used_locked(int64_t s) const {
        return (bits_[(size_t)(s >> 6)] >> (s & 63)) & 1ull;
    }
    bool live_slot_locked(int32_t s) const {
        return s >= 0 && s < cap_slots_ && is_used_locked(s) && !slots_[(size_t)s].doomed;
    }
    int32_t find_free_buf_locked() const;
    void release_buf_if_idle_locked(StagingBuf& b);
    int  record_event(int32_t buf_idx, bool for_restore, size_t rank_idx, RadStream stream);
    void maybe_reap_doomed_slot_locked(int32_t slot);
    void reap_restores_locked();
    void writer_loop();
    int  parallel_io(void* buf, int64_t off, int64_t bytes, bool write);

    HostArena  arena_;
    bool       disk_mode_ = false;

    DirectFile  file_;
    std::string disk_path_;
    std::string open_path_key_;
    void*       staging_base_ = nullptr;
    int64_t    slot_bytes_   = 0;
    int64_t    stride_bytes_ = 0;
    int64_t    cap_slots_    = 0;

    mutable std::mutex      mu_;
    std::condition_variable writer_cv_;
    std::condition_variable free_cv_;
    bool                    stop_ = false;

    int64_t               used_   = 0;
    int64_t               cursor_ = 0;
    std::vector<uint64_t> bits_;
    std::vector<SlotMeta> slots_;
    std::vector<StagingBuf> staging_;
    std::deque<int32_t>   write_queue_;
    int                   in_flight_writes_ = 0;

    std::thread writer_thread_;
    std::function<void(int32_t)> write_delay_hook_;
    std::function<bool(int32_t)> write_fail_hook_;

    std::atomic<uint64_t> staging_hits_{0};
    std::atomic<uint64_t> disk_reads_{0};
    std::atomic<uint64_t> disk_writes_{0};
    std::atomic<uint64_t> backpressure_skips_{0};
    std::atomic<uint64_t> doomed_frees_{0};
};

}  /* namespace rad */
