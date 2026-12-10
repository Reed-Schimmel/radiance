/* ckpt_store.cpp -- see ckpt_store.h. */
#include "mem/ckpt_store.h"

#include "rad_internal.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_set>

#include <unistd.h>

namespace rad {

namespace {

constexpr int     kIoThreads        = 4;
constexpr int64_t kParallelMinBytes = 1 << 20;   /* 1 MiB: below this one pread/pwrite wins */
constexpr int     kMaxOpenRetries   = 1024;

std::atomic<uint64_t>           g_ckpt_seq{0};
std::mutex                      g_open_ckpt_mu;
std::unordered_set<std::string> g_open_ckpt_paths;

std::string ckpt_path_key(const std::string& p) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path c = fs::weakly_canonical(p, ec);
    return ec ? p : c.string();
}

std::string new_ckpt_file(const char* dir) {
    std::string p(dir);
    if (!p.empty() && p.back() != '/') p.push_back('/');
    p += "radiance-ckpt-" + std::to_string((long long)::getpid()) + "-" +
         std::to_string((unsigned long long)g_ckpt_seq.fetch_add(1)) + ".bin";
    return p;
}

/* Sweep stale `radiance-ckpt-<PID>-<N>.bin` files in `dir`:
 *  - any file whose owning PID is no longer alive (kill(pid, 0) == -1 && errno == ESRCH), AND
 *  - any file whose PID matches our own PID (e.g. PID 1 in a restarted container after SIGKILL)
 *    that is not currently open in this process. */
void sweep_stale_ckpt_files(const char* dir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const long long self_pid = (long long)::getpid();
    for (const auto& f : fs::directory_iterator(dir, ec)) {
        const std::string n = f.path().filename().string();
        long long pid = 0;
        unsigned long long seq = 0;
        if (std::sscanf(n.c_str(), "radiance-ckpt-%lld-%llu.bin", &pid, &seq) != 2 || pid <= 0)
            continue;
        if (pid == self_pid) {
            const std::string key = ckpt_path_key(f.path().string());
            std::lock_guard<std::mutex> lk(g_open_ckpt_mu);
            if (g_open_ckpt_paths.count(key)) continue;   /* live file owned by this process */
            fs::remove(f.path(), ec);
        } else if (::kill((pid_t)pid, 0) != 0 && errno == ESRCH) {
            fs::remove(f.path(), ec);
        }
    }
}

}  /* namespace */

CheckpointStore::~CheckpointStore() { close(); }

int64_t CheckpointStore::staging_bytes_for(int64_t slot_bytes, int staging_slots) {
    if (slot_bytes <= 0 || staging_slots <= 0) return 0;
    const int64_t stride = align_up(slot_bytes, DirectFile::alignment());
    if (staging_slots > INT64_MAX / stride) return INT64_MAX;
    return stride * staging_slots;
}

int CheckpointStore::open(int64_t slot_bytes, int64_t cap_bytes) {
    close();
    const int rc = arena_.open(slot_bytes, cap_bytes);
    if (rc != RAD_OK) return rc;
    disk_mode_ = false;
    return RAD_OK;
}

int CheckpointStore::open_disk(const char* dir, int64_t slot_bytes, int64_t n_slots,
                               int staging_slots, bool allow_buffered, bool force_buffered) {
    close();
    if (!dir || !*dir || slot_bytes <= 0 || n_slots <= 0 || staging_slots <= 0)
        return RAD_E_INVAL;

    const int64_t stride = align_up(slot_bytes, DirectFile::alignment());
    if (staging_slots > INT64_MAX / stride || n_slots > INT64_MAX / stride)
        return RAD_E_NOMEM;

    sweep_stale_ckpt_files(dir);

    const int dio_flags = RAD_DIO_WRITE |
                          (force_buffered ? RAD_DIO_BUFFERED
                                          : (allow_buffered ? RAD_DIO_ALLOW_BUFFERED : 0));
    std::string path;
    int frc = RAD_E_IO;
    for (int attempt = 0; attempt < kMaxOpenRetries; ++attempt) {
        path = new_ckpt_file(dir);
        errno = 0;
        frc = file_.open_named(path.c_str(), dio_flags);
        if (frc == RAD_OK) break;
        if (errno != EEXIST) return frc;
    }
    if (frc != RAD_OK) {
        RAD_ERR("checkpoint store: could not create unique checkpoint file in %s after %d attempts",
                dir, kMaxOpenRetries);
        return frc;
    }

    const std::string path_key = ckpt_path_key(path);
    {
        std::lock_guard<std::mutex> lk(g_open_ckpt_mu);
        g_open_ckpt_paths.insert(path_key);
    }
    auto release_open_path = [&]() {
        std::lock_guard<std::mutex> lk(g_open_ckpt_mu);
        g_open_ckpt_paths.erase(path_key);
    };

    const int64_t stage_total = stride * (int64_t)staging_slots;
    staging_base_ = rad_dev_alloc(stage_total, RAD_MEM_HOST_PINNED);
    if (!staging_base_) {
        file_.close();
        ::unlink(path.c_str());
        release_open_path();
        return RAD_E_NOMEM;
    }
    if (((uintptr_t)staging_base_ % (uintptr_t)DirectFile::alignment()) != 0) {
        RAD_ERR("checkpoint store: staging buffer %p is not %lld-byte aligned for O_DIRECT",
                staging_base_, (long long)DirectFile::alignment());
        rad_dev_free(staging_base_, RAD_MEM_HOST_PINNED);
        staging_base_ = nullptr;
        file_.close();
        ::unlink(path.c_str());
        release_open_path();
        return RAD_E_INVAL;
    }
    std::memset(staging_base_, 0, (size_t)stage_total);

    disk_path_     = std::move(path);
    open_path_key_ = path_key;
    disk_mode_    = true;
    slot_bytes_   = slot_bytes;
    stride_bytes_ = stride;
    cap_slots_    = n_slots;
    used_         = 0;
    cursor_       = 0;
    stop_         = false;
    in_flight_writes_ = 0;

    bits_.assign((size_t)((n_slots + 63) / 64), 0ull);
    slots_.assign((size_t)n_slots, SlotMeta{});
    staging_.resize((size_t)staging_slots);
    for (int i = 0; i < staging_slots; ++i)
        staging_[(size_t)i].ptr = (char*)staging_base_ + (int64_t)i * stride;

    staging_hits_.store(0, std::memory_order_relaxed);
    disk_reads_.store(0, std::memory_order_relaxed);
    disk_writes_.store(0, std::memory_order_relaxed);
    backpressure_skips_.store(0, std::memory_order_relaxed);
    doomed_frees_.store(0, std::memory_order_relaxed);

    writer_thread_ = std::thread(&CheckpointStore::writer_loop, this);
    return RAD_OK;
}

void CheckpointStore::close() {
    if (!disk_mode_) {
        arena_.close();
        return;
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    writer_cv_.notify_all();
    free_cv_.notify_all();
    if (writer_thread_.joinable()) writer_thread_.join();

    /* Sync any pending H2D restore events before freeing the pinned staging buffers. */
    for (StagingBuf& b : staging_) {
        if (b.restore_ev_pending) {
            std::vector<RadEvent> evs;
            b.restore_ev.collect(evs);
            for (RadEvent ev : evs) (void)rad_event_sync(ev);
        }
        b.save_ev.destroy();
        b.restore_ev.destroy();
    }
    staging_.clear();

    if (staging_base_) {
        rad_dev_free(staging_base_, RAD_MEM_HOST_PINNED);
        staging_base_ = nullptr;
    }
    file_.close();
    if (!disk_path_.empty()) {
        ::unlink(disk_path_.c_str());
        disk_path_.clear();
    }
    if (!open_path_key_.empty()) {
        std::lock_guard<std::mutex> lk(g_open_ckpt_mu);
        g_open_ckpt_paths.erase(open_path_key_);
        open_path_key_.clear();
    }
    bits_.clear();
    slots_.clear();
    write_queue_.clear();
    write_delay_hook_ = nullptr;
    write_fail_hook_  = nullptr;

    disk_mode_    = false;
    slot_bytes_   = 0;
    stride_bytes_ = 0;
    cap_slots_    = 0;
    used_         = 0;
    cursor_       = 0;
    stop_         = false;
    in_flight_writes_ = 0;
}

int64_t CheckpointStore::used_slots() const {
    if (!disk_mode_) return arena_.used_slots();
    std::lock_guard<std::mutex> lk(mu_);
    return used_;
}

int32_t CheckpointStore::alloc() {
    if (!disk_mode_) return arena_.alloc();
    std::lock_guard<std::mutex> lk(mu_);
    if (!file_.is_open() || used_ >= cap_slots_) return -1;
    int64_t s = -1;
    for (int pass = 0; pass < 2 && s < 0; ++pass) {
        const int64_t lo = pass == 0 ? cursor_ : 0;
        const int64_t hi = pass == 0 ? cap_slots_ : cursor_;
        for (int64_t i = lo; i < hi;) {
            const uint64_t w = bits_[(size_t)(i >> 6)];
            if ((i & 63) == 0 && w == ~0ull) { i += 64; continue; }
            if (!is_used_locked(i)) { s = i; break; }
            ++i;
        }
    }
    if (s < 0) return -1;
    bits_[(size_t)(s >> 6)] |= 1ull << (s & 63);
    ++used_;
    cursor_ = s + 1 >= cap_slots_ ? 0 : s + 1;
    slots_[(size_t)s] = SlotMeta{};
    return (int32_t)s;
}

void CheckpointStore::maybe_reap_doomed_slot_locked(int32_t slot) {
    if (slot < 0 || slot >= cap_slots_) return;
    SlotMeta& m = slots_[(size_t)slot];
    if (m.doomed && m.in_flight_buf < 0 && !m.save_building && m.active_restores == 0 &&
        is_used_locked(slot)) {
        bits_[(size_t)(slot >> 6)] &= ~(1ull << (slot & 63));
        m = SlotMeta{};
        --used_;
    }
}

void CheckpointStore::free(int32_t slot) {
    if (!disk_mode_) {
        arena_.free(slot);
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= cap_slots_) return;
    if (!is_used_locked(slot)) return;
    SlotMeta& m = slots_[(size_t)slot];
    if (m.doomed) return;   /* already freed while write or restore in flight */
    if (m.in_flight_buf >= 0 || m.save_building || m.active_restores > 0) {
        /* Write, staged save build, or restore is still in flight: defer bitmap recycling until
         * all finish so a new alloc() cannot race on the same file offset or slot metadata. */
        m.doomed = true;
        doomed_frees_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    bits_[(size_t)(slot >> 6)] &= ~(1ull << (slot & 63));
    m = SlotMeta{};
    --used_;
}

bool CheckpointStore::in_use(int32_t slot) const {
    if (!disk_mode_) return arena_.in_use(slot);
    std::lock_guard<std::mutex> lk(mu_);
    return live_slot_locked(slot);
}

bool CheckpointStore::write_failed(int32_t slot) const {
    if (!disk_mode_) return false;
    std::lock_guard<std::mutex> lk(mu_);
    return slot >= 0 && slot < cap_slots_ && is_used_locked(slot) &&
           slots_[(size_t)slot].write_failed;
}

bool CheckpointStore::has_active_restore(int32_t slot) const {
    if (!disk_mode_) return false;
    std::lock_guard<std::mutex> lk(mu_);
    return slot >= 0 && slot < cap_slots_ && is_used_locked(slot) &&
           slots_[(size_t)slot].active_restores > 0;
}

int32_t CheckpointStore::find_free_buf_locked() const {
    for (size_t i = 0; i < staging_.size(); ++i)
        if (staging_[i].state == BufState::Free) return (int32_t)i;
    return -1;
}

void CheckpointStore::release_buf_if_idle_locked(StagingBuf& b) {
    if (b.active_restores == 0 && !b.restore_ev_pending && b.writer_done) {
        b.state = BufState::Free;
        b.slot  = -1;
        free_cv_.notify_all();
    }
}

void CheckpointStore::reap_restores_locked() {
    for (StagingBuf& b : staging_) {
        if (!b.restore_ev_pending || b.active_restores > 0) continue;
        bool all_done = true;
        for (size_t i = 0; i < b.restore_ev.ev.size(); ++i) {
            if (i < b.restore_ev.on.size() && b.restore_ev.on[i] && b.restore_ev.ev[i] &&
                rad_event_query(b.restore_ev.ev[i]) == 0) {
                all_done = false;
                break;
            }
        }
        if (all_done) {
            b.restore_ev_pending = false;
            b.restore_ev.clear_active();
            release_buf_if_idle_locked(b);
        }
    }
}

int CheckpointStore::record_event(int32_t buf_idx, bool for_restore, size_t rank_idx,
                                  RadStream stream) {
    if (!disk_mode_ || buf_idx < 0 || (size_t)buf_idx >= staging_.size()) return RAD_E_INVAL;
    auto pool_of = [&](StagingBuf& b) -> EvPool& { return for_restore ? b.restore_ev : b.save_ev; };
    RadEvent ev = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu_);
        StagingBuf& b = staging_[(size_t)buf_idx];
        if (for_restore ? (b.active_restores <= 0) : (b.state != BufState::SaveBuilding))
            return RAD_E_STATE;
        EvPool& p = pool_of(b);
        if (rank_idx >= p.ev.size()) {
            p.ev.resize(rank_idx + 1, nullptr);
            p.on.resize(rank_idx + 1, 0);
        }
        ev = p.ev[rank_idx];
    }
    if (!ev) {
        RAD_TRY(rad_event_create(&ev));
        RadEvent dup = nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            EvPool& p = pool_of(staging_[(size_t)buf_idx]);
            if (p.ev[rank_idx]) {
                dup = ev;
                ev = p.ev[rank_idx];
            } else {
                p.ev[rank_idx] = ev;
            }
        }
        if (dup) rad_event_destroy(dup);
    }
    RAD_TRY(rad_event_record(ev, stream));
    {
        std::lock_guard<std::mutex> lk(mu_);
        StagingBuf& b = staging_[(size_t)buf_idx];
        pool_of(b).on[rank_idx] = 1;
        if (for_restore) b.restore_ev_pending = true;
    }
    return RAD_OK;
}

/* ------------------------------------------------------------------ save path */

int CheckpointStore::begin_save(int32_t slot, SaveHandle* out) {
    if (!out) return RAD_E_INVAL;
    *out = SaveHandle{};
    if (!disk_mode_ || !file_.is_open()) return RAD_E_STATE;

    std::lock_guard<std::mutex> lk(mu_);
    if (!live_slot_locked(slot)) return RAD_E_INVAL;
    if (slots_[(size_t)slot].in_flight_buf >= 0 || slots_[(size_t)slot].save_building) {
        backpressure_skips_.fetch_add(1, std::memory_order_relaxed);
        return RAD_E_FULL;
    }
    reap_restores_locked();
    const int32_t picked = find_free_buf_locked();
    if (picked < 0) {
        backpressure_skips_.fetch_add(1, std::memory_order_relaxed);
        return RAD_E_FULL;
    }

    StagingBuf& b = staging_[(size_t)picked];
    b.state       = BufState::SaveBuilding;
    b.slot        = slot;
    b.writer_done = false;
    b.save_ev.clear_active();
    slots_[(size_t)slot].save_building = true;

    *out = { picked, slot, b.ptr };
    return RAD_OK;
}

int CheckpointStore::record_save_event(const SaveHandle& h, size_t rank_idx, RadStream stream) {
    return record_event(h.buf_idx, /*for_restore=*/false, rank_idx, stream);
}

void CheckpointStore::commit_save(const SaveHandle& h) {
    if (!disk_mode_ || h.buf_idx < 0 || (size_t)h.buf_idx >= staging_.size()) return;
    {
        std::lock_guard<std::mutex> lk(mu_);
        StagingBuf& b = staging_[(size_t)h.buf_idx];
        if (b.state != BufState::SaveBuilding) return;
        b.state = BufState::SaveInFlight;
        slots_[(size_t)b.slot].save_building = false;
        slots_[(size_t)b.slot].in_flight_buf = h.buf_idx;
        slots_[(size_t)b.slot].write_failed  = false;
        write_queue_.push_back(h.buf_idx);
        ++in_flight_writes_;
    }
    writer_cv_.notify_one();
}

void CheckpointStore::abort_save(const SaveHandle& h) {
    if (!disk_mode_ || h.buf_idx < 0 || (size_t)h.buf_idx >= staging_.size()) return;
    std::vector<RadEvent> to_sync;
    {
        std::lock_guard<std::mutex> lk(mu_);
        StagingBuf& b = staging_[(size_t)h.buf_idx];
        if (b.state != BufState::SaveBuilding) return;
        b.save_ev.collect(to_sync);
    }
    /* Wait for any already-enqueued rank D2H copies outside mu_ before returning the buffer. */
    for (RadEvent ev : to_sync) (void)rad_event_sync(ev);
    {
        std::lock_guard<std::mutex> lk(mu_);
        StagingBuf& b = staging_[(size_t)h.buf_idx];
        if (b.state != BufState::SaveBuilding) return;
        const int32_t slot = b.slot;
        b.state       = BufState::Free;
        b.slot        = -1;
        b.writer_done = true;
        b.save_ev.clear_active();
        if (slot >= 0 && slot < cap_slots_) {
            slots_[(size_t)slot].save_building = false;
            maybe_reap_doomed_slot_locked(slot);
        }
    }
    free_cv_.notify_all();
}

/* ------------------------------------------------------------------ restore path */

int CheckpointStore::acquire_restore(int32_t slot, RestoreHandle* out) {
    if (!out) return RAD_E_INVAL;
    *out = RestoreHandle{};
    if (!disk_mode_ || !file_.is_open()) return RAD_E_STATE;

    int32_t picked = -1;
    void*   ptr    = nullptr;

    {
        std::unique_lock<std::mutex> lk(mu_);
        for (;;) {
            if (!live_slot_locked(slot)) return RAD_E_INVAL;
            if (slots_[(size_t)slot].write_failed) return RAD_E_IO;

            /* Fast path: slot is still in staging (write in flight) -> zero disk read. */
            const int32_t in_flight = slots_[(size_t)slot].in_flight_buf;
            if (in_flight >= 0) {
                StagingBuf& b = staging_[(size_t)in_flight];
                b.active_restores++;
                slots_[(size_t)slot].active_restores++;
                staging_hits_.fetch_add(1, std::memory_order_relaxed);
                *out = { in_flight, slot, b.ptr, true };
                return RAD_OK;
            }

            reap_restores_locked();
            picked = find_free_buf_locked();
            if (picked >= 0) {
                StagingBuf& b = staging_[(size_t)picked];
                b.state           = BufState::RestoreBusy;
                b.slot            = slot;
                b.writer_done     = true;
                b.active_restores = 1;
                slots_[(size_t)slot].active_restores++;
                ptr               = b.ptr;
                break;
            }

            /* Reclaim any RestoreBusy buffer waiting only on H2D events, outside mu_. */
            std::vector<RadEvent> to_sync;
            for (StagingBuf& b : staging_) {
                if (b.state == BufState::RestoreBusy && b.active_restores == 0 &&
                    b.restore_ev_pending) {
                    b.restore_ev.collect(to_sync);
                    break;
                }
            }
            if (!to_sync.empty()) {
                lk.unlock();
                for (RadEvent ev : to_sync) (void)rad_event_sync(ev);
                lk.lock();
                continue;
            }

            if (stop_) return RAD_E_STATE;
            free_cv_.wait(lk);
        }
    }

    const int rc = parallel_io(ptr, (int64_t)slot * stride_bytes_, stride_bytes_, /*write=*/false);
    if (rc != RAD_OK) {
        finish_restore({ picked, slot, ptr, false });
        return rc;
    }

    disk_reads_.fetch_add(1, std::memory_order_relaxed);
    *out = { picked, slot, ptr, false };
    return RAD_OK;
}

int CheckpointStore::record_restore_event(const RestoreHandle& h, size_t rank_idx,
                                          RadStream stream) {
    return record_event(h.buf_idx, /*for_restore=*/true, rank_idx, stream);
}

void CheckpointStore::finish_restore(const RestoreHandle& h) {
    if (!disk_mode_ || h.buf_idx < 0 || (size_t)h.buf_idx >= staging_.size()) return;
    std::lock_guard<std::mutex> lk(mu_);
    StagingBuf& b = staging_[(size_t)h.buf_idx];
    if (b.active_restores > 0) b.active_restores--;
    release_buf_if_idle_locked(b);
    if (h.slot >= 0 && h.slot < cap_slots_) {
        SlotMeta& m = slots_[(size_t)h.slot];
        if (m.active_restores > 0) m.active_restores--;
        maybe_reap_doomed_slot_locked(h.slot);
    }
}

void CheckpointStore::drain() {
    if (!disk_mode_) return;
    std::unique_lock<std::mutex> lk(mu_);
    free_cv_.wait(lk, [&] { return in_flight_writes_ == 0 && write_queue_.empty(); });

    std::vector<RadEvent> to_sync;
    for (StagingBuf& b : staging_)
        if (b.restore_ev_pending) b.restore_ev.collect(to_sync);
    lk.unlock();
    for (RadEvent ev : to_sync) (void)rad_event_sync(ev);
    lk.lock();
    reap_restores_locked();
}

void CheckpointStore::set_write_delay_hook(std::function<void(int32_t)> hook) {
    std::lock_guard<std::mutex> lk(mu_);
    write_delay_hook_ = std::move(hook);
}

void CheckpointStore::set_write_fail_hook(std::function<bool(int32_t)> hook) {
    std::lock_guard<std::mutex> lk(mu_);
    write_fail_hook_ = std::move(hook);
}

/* ------------------------------------------------------------------ background writer & I/O */

int CheckpointStore::parallel_io(void* buf, int64_t off, int64_t bytes, bool write) {
    if (bytes < kParallelMinBytes) {
        return write ? file_.write_at(buf, off, bytes)
                     : file_.read_at(buf, off, bytes);
    }

    const int64_t A = DirectFile::alignment();
    const int64_t chunk = align_up((bytes + kIoThreads - 1) / kIoThreads, A);
    std::atomic<int> err{RAD_OK};
    std::vector<std::thread> workers;
    workers.reserve(kIoThreads - 1);

    auto run_slice = [&](int64_t c0, int64_t c1) {
        const int rc = write ? file_.write_at((const char*)buf + c0, off + c0, c1 - c0)
                             : file_.read_at((char*)buf + c0, off + c0, c1 - c0);
        if (rc != RAD_OK) {
            int expected = RAD_OK;
            err.compare_exchange_strong(expected, rc, std::memory_order_relaxed);
        }
    };

    for (int t = 1; t < kIoThreads; ++t) {
        const int64_t c0 = (int64_t)t * chunk;
        if (c0 >= bytes) break;
        const int64_t c1 = std::min(c0 + chunk, bytes);
        workers.emplace_back(run_slice, c0, c1);
    }

    run_slice(0, std::min(chunk, bytes));
    for (std::thread& w : workers) w.join();
    return err.load(std::memory_order_relaxed);
}

void CheckpointStore::writer_loop() {
    for (;;) {
        int32_t bidx = -1;
        int32_t slot = -1;
        void*   ptr  = nullptr;
        std::vector<RadEvent> save_evs;
        std::function<void(int32_t)> delay_hook;
        std::function<bool(int32_t)> fail_hook;
        bool stopping = false;

        {
            std::unique_lock<std::mutex> lk(mu_);
            writer_cv_.wait(lk, [&] { return !write_queue_.empty() || stop_; });
            if (write_queue_.empty() && stop_) return;

            bidx = write_queue_.front();
            write_queue_.pop_front();
            StagingBuf& b = staging_[(size_t)bidx];
            slot = b.slot;
            ptr  = b.ptr;
            b.save_ev.collect(save_evs);
            delay_hook = write_delay_hook_;
            fail_hook  = write_fail_hook_;
            stopping   = stop_;
        }

        /* Always wait for D2H copies on all ranks before reading or freeing the staging buffer,
         * even during shutdown (stop_ == true), so GPU DMA finishes before close() frees memory. */
        int ev_rc = RAD_OK;
        for (RadEvent ev : save_evs) {
            const int s = rad_event_sync(ev);
            if (s < 0 && ev_rc == RAD_OK) ev_rc = s;
        }

        if (delay_hook && !stopping) delay_hook(slot);

        bool skip_io = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            /* Skip disk I/O if the slot was doomed or we are shutting down (close() will unlink
             * the backing file right after joining this thread). */
            skip_io = slots_[(size_t)slot].doomed || stop_;
        }

        int io_rc = ev_rc;
        if (!skip_io && io_rc == RAD_OK) {
            if (fail_hook && fail_hook(slot)) {
                io_rc = RAD_E_IO;
            } else {
                const int64_t off = (int64_t)slot * stride_bytes_;
                io_rc = parallel_io(ptr, off, stride_bytes_, /*write=*/true);
            }
            if (io_rc == RAD_OK) {
                disk_writes_.fetch_add(1, std::memory_order_relaxed);
            } else {
                RAD_ERR("checkpoint store: disk write failed for slot %d: %s",
                        (int)slot, rad_strerror(io_rc));
            }
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            SlotMeta& m = slots_[(size_t)slot];
            m.in_flight_buf = -1;
            if (io_rc != RAD_OK && !m.doomed) m.write_failed = true;
            maybe_reap_doomed_slot_locked(slot);

            StagingBuf& b = staging_[(size_t)bidx];
            b.writer_done = true;
            b.save_ev.clear_active();
            if (b.active_restores == 0 && !b.restore_ev_pending) {
                b.state = BufState::Free;
                b.slot  = -1;
            } else {
                b.state = BufState::RestoreBusy;
            }
            --in_flight_writes_;
        }
        free_cv_.notify_all();
    }
}

}  /* namespace rad */
