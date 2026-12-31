/* prefix_file.cpp -- the prefix cache across a restart (--prefix-cache-save); see prefix.h.
 *
 * Layout, native byte order (the identity names the build, so a file never crosses machines it
 * could be misread on):
 *
 *   u32 identity length, identity bytes (the caller's, plus the slot and block sizes),
 *   u64 entries, u64 snapshots, u64 sessions,
 *   entries:   hash, u64 age ns, i64 depth, u8 children, i32 tokens[block], slot bytes
 *   snapshots: hash, u64 session, i64 pos, u64 age ns, slot bytes
 *   sessions:  u64 id, i64 tokens, u64 first-seen age, u64 last-used age, u32 label length,
 *              label, u64 chain length, hashes
 *   u64 checksum of everything after the identity.
 *
 * Entries are written most valuable first (recent, then shallow), so a smaller host tier at load
 * keeps what it would have kept anyway and skips the rest. */
#include "mem/kvtier.h"
#include "mem/prefix.h"

#include "rad_internal.h"

#include <algorithm>
#include <cerrno>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <queue>
#include <thread>
#include <unordered_set>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {

namespace {

/* Restored sessions get ids no request of this process takes: request ids count up from one, so
 * the top bit keeps them apart and leaves each saved id distinct. */
constexpr uint64_t kRestoredId = 1ull << 63;

constexpr size_t   kAlign          = 4096;
constexpr size_t   kChunkBytes     = 16u << 20;   /* 16 MiB aligned I/O chunks */
constexpr size_t   kStripBytes     = 64u << 10;   /* 64 KiB cache-hot copy+hash strips (mult of 8) */
constexpr uint64_t kAsyncThreshold = 4ull << 20;  /* stay sync below 4 MiB (zero thread overhead) */
constexpr int      kRingBufs       = 4;           /* 64 MiB staging ring when async */

static_assert(kStripBytes % 8 == 0, "kStripBytes must be a multiple of 8 to preserve sum64");
static_assert(kChunkBytes % kAlign == 0, "kChunkBytes must be 4096-byte aligned for O_DIRECT");

size_t align_up_sz(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

uint8_t* alloc_aligned(size_t n) {
    void* p = nullptr;
    if (::posix_memalign(&p, kAlign, n) != 0 || !p) return nullptr;
    return static_cast<uint8_t*>(p);
}

bool pwrite_all(int fd, const void* buf, size_t n, off_t off, int* err_out) {
    const uint8_t* b = static_cast<const uint8_t*>(buf);
    size_t done = 0;
    while (done < n) {
        const ssize_t w = ::pwrite(fd, b + done, n - done, off + (off_t)done);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            if (err_out) *err_out = w < 0 ? errno : EIO;
            return false;
        }
        done += (size_t)w;
    }
    return true;
}

bool add_u64(uint64_t* acc, uint64_t v) {
    if (UINT64_MAX - *acc < v) return false;
    *acc += v;
    return true;
}

bool mul_add_u64(uint64_t* acc, uint64_t a, uint64_t b) {
    if (a != 0 && UINT64_MAX / a < b) return false;
    return add_u64(acc, a * b);
}

bool snapshot_byte_size(const PrefixCache::SaveSnapshot& snap, uint64_t* out) {
    uint64_t total = 0;
    if (!add_u64(&total, sizeof(uint32_t))) return false;
    if (!add_u64(&total, snap.id.size())) return false;
    if (!add_u64(&total, 3 * sizeof(uint64_t))) return false;
    uint64_t ent_fixed = sizeof(BlockHash) + sizeof(uint64_t) + sizeof(int64_t) + sizeof(uint8_t);
    if (!mul_add_u64(&ent_fixed, (uint64_t)snap.block_size, sizeof(int32_t))) return false;
    if (!add_u64(&ent_fixed, (uint64_t)snap.slot_bytes)) return false;
    if (!mul_add_u64(&total, snap.ents.size(), ent_fixed)) return false;
    uint64_t ck_fixed = sizeof(BlockHash) + sizeof(uint64_t) + sizeof(int64_t) + sizeof(uint64_t);
    if (!add_u64(&ck_fixed, (uint64_t)snap.ck_bytes)) return false;
    if (!mul_add_u64(&total, snap.cks.size(), ck_fixed)) return false;
    for (const PrefixCache::SaveSnapshot::Row& r : snap.rows) {
        if (!add_u64(&total, sizeof(uint64_t) + sizeof(int64_t) + 2 * sizeof(uint64_t) +
                                 sizeof(uint32_t)))
            return false;
        if (!add_u64(&total, r.label.size())) return false;
        if (!add_u64(&total, sizeof(uint64_t))) return false;
        if (!mul_add_u64(&total, r.chain.size(), sizeof(BlockHash))) return false;
    }
    if (!add_u64(&total, sizeof(uint64_t))) return false; /* trailing checksum */
    *out = total;
    return true;
}

/* Not FNV-1a (the core's fnv() copies hash a byte at a time, ~8x slower on tens of GiB): FNV's
 * constants over 64-bit words with a shift to mix the high bits down. It guards against a short or
 * damaged file, not an adversary. Writer and reader call it with the same record boundaries. */
uint64_t sum64(uint64_t h, const void* p, size_t n) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (; n >= 8; n -= 8, b += 8) {
        uint64_t w;
        std::memcpy(&w, b, 8);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    for (; n; --n, ++b) h = (h ^ *b) * 0x100000001b3ull;
    return h;
}

struct DirectOut {
    struct Job { int idx = -1; uint64_t off = 0; size_t len = 0; size_t real_len = 0; };

    int      fd = -1;
    bool     direct = false;
    bool     async = false;
    uint64_t sum = 0xcbf29ce484222325ull;
    bool     ok = true;
    int      last_err = 0;

    uint64_t total_written = 0;
    uint64_t next_off = 0;
    size_t   buf_cap = 0;
    size_t   used = 0;
    int      cur_idx = -1;
    uint8_t* bufs[kRingBufs]{};
    int      n_bufs = 0;

    std::mutex              mu;
    std::condition_variable cv;
    std::queue<int>         free_q;
    std::queue<Job>         work_q;
    bool                    stop = false;
    bool                    io_err = false;
    int                     io_errno = 0;
    std::thread             worker;

    ~DirectOut() { cleanup(); }

    int open(const std::string& path, uint64_t total_bytes) {
        fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC | O_DIRECT,
                    0600);
        direct = fd >= 0;
        if (fd < 0 && (errno == EINVAL || errno == ENOTSUP || errno == EOPNOTSUPP)) {
            /* Some filesystems (e.g. tmpfs) create the inode before rejecting O_DIRECT. */
            ::unlink(path.c_str());
            fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
            direct = false;
        }
        if (fd < 0) {
            last_err = errno;
            return RAD_E_IO;
        }
        if (total_bytes >= kAsyncThreshold)
            (void)::posix_fallocate(fd, 0, (off_t)total_bytes);

        if (total_bytes > kAsyncThreshold) {
            async = true;
            buf_cap = kChunkBytes;
            n_bufs = kRingBufs;
            for (int i = 0; i < n_bufs; ++i) {
                bufs[i] = alloc_aligned(buf_cap);
                if (!bufs[i]) {
                    last_err = ENOMEM;
                    return RAD_E_NOMEM;
                }
            }
            cur_idx = 0;
            for (int i = 1; i < n_bufs; ++i) free_q.push(i);
            worker = std::thread([this] { writer_loop(); });
        } else {
            async = false;
            const size_t want = (size_t)std::max<uint64_t>(total_bytes, kAlign);
            buf_cap = std::min(align_up_sz(want, kAlign), (size_t)(256u << 10));
            n_bufs = 1;
            bufs[0] = alloc_aligned(buf_cap);
            if (!bufs[0]) {
                last_err = ENOMEM;
                return RAD_E_NOMEM;
            }
            cur_idx = 0;
        }
        return RAD_OK;
    }

    void writer_loop() {
        for (;;) {
            Job job;
            bool skip_io = false;
            {
                std::unique_lock lk(mu);
                cv.wait(lk, [&] { return !work_q.empty() || stop; });
                if (work_q.empty() && stop) return;
                job = work_q.front();
                work_q.pop();
                skip_io = io_err;
            }
            int err = 0;
            bool good = !skip_io;
            if (good && job.len > 0) {
                good = pwrite_all(fd, bufs[job.idx], job.len, (off_t)job.off, &err);
#ifdef __linux__
                if (good && !direct && job.real_len == kChunkBytes) {
                    (void)::sync_file_range(fd, (off64_t)job.off, (off64_t)job.real_len,
                                            SYNC_FILE_RANGE_WRITE);
                }
#endif
            }
            {
                std::lock_guard lk(mu);
                if (!good && !io_err) {
                    io_err = true;
                    io_errno = err ? err : EIO;
                }
                free_q.push(job.idx);
            }
            cv.notify_all();
        }
    }

    void submit_current(bool is_final) {
        if (!ok || cur_idx < 0 || used == 0) return;
        size_t write_len = used;
        if (direct && (write_len % kAlign) != 0) {
            const size_t padded = align_up_sz(write_len, kAlign);
            std::memset(bufs[cur_idx] + write_len, 0, padded - write_len);
            write_len = padded;
        }
        const uint64_t off = next_off;
        next_off += used;
        const size_t real_len = used;
        used = 0;

        if (!async) {
            int err = 0;
            if (!pwrite_all(fd, bufs[cur_idx], write_len, (off_t)off, &err)) {
                ok = false;
                last_err = err ? err : EIO;
            }
            return;
        }

        const int done_idx = cur_idx;
        cur_idx = -1;
        {
            std::lock_guard lk(mu);
            work_q.push(Job{ done_idx, off, write_len, real_len });
        }
        cv.notify_all();

        if (!is_final) {
            std::unique_lock lk(mu);
            cv.wait(lk, [&] { return !free_q.empty() || io_err; });
            if (io_err) {
                ok = false;
                last_err = io_errno;
                return;
            }
            cur_idx = free_q.front();
            free_q.pop();
        }
    }

    void raw(const void* p, size_t n) {
        if (!ok || n == 0) return;
        const uint8_t* src = static_cast<const uint8_t*>(p);
        while (n > 0 && ok) {
            const size_t avail = buf_cap - used;
            const size_t take = std::min(n, avail);
            std::memcpy(bufs[cur_idx] + used, src, take);
            used += take;
            total_written += take;
            src += take;
            n -= take;
            if (used == buf_cap) submit_current(/*is_final=*/false);
        }
    }

    void put(const void* p, size_t n) {
        if (!ok || n == 0) return;
        if (n <= kStripBytes) {
            sum = sum64(sum, p, n);
            raw(p, n);
            return;
        }
        const uint8_t* src = static_cast<const uint8_t*>(p);
        while (n > 0 && ok) {
            const size_t take = std::min(n, kStripBytes);
            sum = sum64(sum, src, take);
            raw(src, take);
            src += take;
            n -= take;
        }
    }

    template <class T> void val(const T& v) { put(&v, sizeof v); }

    bool finish() {
        if (used > 0) submit_current(/*is_final=*/true);
        if (async && worker.joinable()) {
            {
                std::lock_guard lk(mu);
                stop = true;
            }
            cv.notify_all();
            worker.join();
            if (io_err) {
                ok = false;
                if (!last_err) last_err = io_errno;
            }
        }
        if (ok && direct && (total_written % kAlign) != 0) {
            if (::ftruncate(fd, (off_t)total_written) != 0) {
                ok = false;
                last_err = errno;
            }
        }
        if (ok && ::fsync(fd) != 0) {
            ok = false;
            last_err = errno;
        }
        const int close_rc = fd >= 0 ? ::close(fd) : 0;
        const int close_err = errno;
        fd = -1;
        if (close_rc != 0 && ok) {
            ok = false;
            last_err = close_err;
        }
        free_bufs();
        return ok;
    }

    void free_bufs() {
        for (int i = 0; i < n_bufs; ++i) {
            std::free(bufs[i]);
            bufs[i] = nullptr;
        }
        n_bufs = 0;
    }

    void cleanup() {
        if (async && worker.joinable()) {
            {
                std::lock_guard lk(mu);
                stop = true;
            }
            cv.notify_all();
            worker.join();
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        free_bufs();
    }
};

struct DirectIn {
    struct Chunk { int idx = -1; size_t len = 0; bool eof = false; bool err = false; };

    int      fd = -1;
    bool     direct = false;
    bool     async = false;
    uint64_t file_size = 0;
    uint64_t pos = 0;
    uint64_t rem = 0;
    uint64_t sum = 0xcbf29ce484222325ull;
    bool     ok = true;

    size_t   buf_cap = 0;
    uint8_t* bufs[kRingBufs]{};
    int      n_bufs = 0;

    int      cur_idx = -1;
    size_t   cur_off = 0;
    size_t   cur_len = 0;
    uint64_t sync_off = 0;
    bool     eof_seen = false;

    std::mutex              mu;
    std::condition_variable cv;
    std::queue<int>         free_q;
    std::queue<Chunk>       ready_q;
    bool                    stop = false;
    std::thread             worker;

    ~DirectIn() { cleanup(); }

    int open_fd(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_DIRECT);
        direct = fd >= 0;
        if (fd < 0 && (errno == EINVAL || errno == ENOTSUP || errno == EOPNOTSUPP)) {
            fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
            direct = false;
        }
        if (fd < 0) return errno == ENOENT ? RAD_E_NOTFOUND : RAD_E_IO;
        return RAD_OK;
    }

    int start(uint64_t size) {
        file_size = size;
        rem = size;
        pos = 0;
        if (!direct)
            (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);

        if (file_size > kAsyncThreshold) {
            async = true;
            buf_cap = kChunkBytes;
            n_bufs = kRingBufs;
            for (int i = 0; i < n_bufs; ++i) {
                bufs[i] = alloc_aligned(buf_cap);
                if (!bufs[i]) return RAD_E_NOMEM;
                free_q.push(i);
            }
            worker = std::thread([this] { reader_loop(); });
        } else {
            async = false;
            const size_t want = (size_t)std::max<uint64_t>(file_size, kAlign);
            buf_cap = std::min(align_up_sz(want, kAlign), (size_t)(256u << 10));
            n_bufs = 1;
            bufs[0] = alloc_aligned(buf_cap);
            if (!bufs[0]) return RAD_E_NOMEM;
            cur_idx = 0;
            cur_off = 0;
            cur_len = 0;
        }
        return RAD_OK;
    }

    bool read_chunk_at(uint8_t* dst, uint64_t off, size_t want, size_t* got_out, bool* err_out) {
        *got_out = 0;
        *err_out = false;
        const size_t req = direct ? align_up_sz(want, kAlign) : want;
        size_t got = 0;
        while (got < want) {
            const ssize_t r = ::pread(fd, dst + got, req - got, (off_t)(off + got));
            if (r < 0) {
                if (errno == EINTR) continue;
                *err_out = true;
                return false;
            }
            if (r == 0) break;
            got += (size_t)r;
            if (direct && (got % kAlign) != 0) break;
        }
        *got_out = std::min(got, want);
        return true;
    }

    void reader_loop() {
        uint64_t off = 0;
        for (;;) {
            int idx = -1;
            {
                std::unique_lock lk(mu);
                cv.wait(lk, [&] { return !free_q.empty() || stop; });
                if (stop) return;
                idx = free_q.front();
                free_q.pop();
            }
            if (off >= file_size) {
                std::lock_guard lk(mu);
                ready_q.push(Chunk{ idx, 0, true, false });
                cv.notify_all();
                return;
            }
            const size_t want = (size_t)std::min<uint64_t>(buf_cap, file_size - off);
            size_t got = 0;
            bool err = false;
            read_chunk_at(bufs[idx], off, want, &got, &err);
            off += got;
            const bool eof = err || got == 0 || got < want || off >= file_size;
            {
                std::lock_guard lk(mu);
                ready_q.push(Chunk{ idx, got, eof, err });
            }
            cv.notify_all();
            if (eof) return;
        }
    }

    bool refill() {
        if (!async) {
            if (sync_off >= file_size) { ok = false; return false; }
            const size_t want = (size_t)std::min<uint64_t>(buf_cap, file_size - sync_off);
            size_t got = 0;
            bool err = false;
            read_chunk_at(bufs[0], sync_off, want, &got, &err);
            sync_off += got;
            cur_idx = 0;
            cur_off = 0;
            cur_len = got;
            if (err || got == 0) { ok = false; return false; }
            return true;
        }

        if (cur_idx >= 0) {
            {
                std::lock_guard lk(mu);
                free_q.push(cur_idx);
            }
            cur_idx = -1;
            cur_off = 0;
            cur_len = 0;
            cv.notify_all();
        }
        if (eof_seen) { ok = false; return false; }

        Chunk c;
        {
            std::unique_lock lk(mu);
            cv.wait(lk, [&] { return !ready_q.empty() || stop; });
            if (ready_q.empty()) { ok = false; return false; }
            c = ready_q.front();
            ready_q.pop();
        }
        cur_idx = c.idx;
        cur_off = 0;
        cur_len = c.len;
        if (c.eof) eof_seen = true;
        if (c.err || cur_len == 0) { ok = false; return false; }
        return true;
    }

    bool raw(void* p, size_t n) {
        if (!ok) return false;
        if (n > rem) { ok = false; return false; }
        uint8_t* dst = static_cast<uint8_t*>(p);
        while (n > 0) {
            if (cur_off >= cur_len && !refill()) return false;
            const size_t take = std::min(n, cur_len - cur_off);
            std::memcpy(dst, bufs[cur_idx] + cur_off, take);
            cur_off += take;
            dst += take;
            pos += take;
            rem -= take;
            n -= take;
        }
        return true;
    }

    bool get(void* p, size_t n) {
        if (n <= kStripBytes) {
            if (!raw(p, n)) return false;
            sum = sum64(sum, p, n);
            return true;
        }
        uint8_t* dst = static_cast<uint8_t*>(p);
        while (n > 0) {
            const size_t take = std::min(n, kStripBytes);
            if (!raw(dst, take)) return false;
            sum = sum64(sum, dst, take);
            dst += take;
            n -= take;
        }
        return true;
    }

    template <class T> bool val(T* v) { return get(v, sizeof *v); }

    void close() { cleanup(); }

    void cleanup() {
        if (async && worker.joinable()) {
            {
                std::lock_guard lk(mu);
                stop = true;
            }
            cv.notify_all();
            worker.join();
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        for (int i = 0; i < n_bufs; ++i) {
            std::free(bufs[i]);
            bufs[i] = nullptr;
        }
        n_bufs = 0;
        cur_idx = -1;
    }
};

uint64_t age_of(uint64_t now, uint64_t t) { return now > t ? now - t : 0; }
/* After a host reboot the monotonic clock can be younger than an entry: such entries all land on
 * the clock's start, still ordered by depth on the host list. */
uint64_t stamp_of(uint64_t now, uint64_t age) { return now - std::min(age, now - 1); }

int64_t slot_bytes_of(const HostArena* a) { return a && a->enabled() ? a->slot_bytes() : 0; }

/* The caller's identity plus what this file's records are cut to. */
std::string file_id(const std::string& identity, int64_t slot, int64_t ck, int64_t block) {
    return identity + fmt("; slot %lld, snapshot %lld, block %lld", (long long)slot, (long long)ck,
                          (long long)block);
}

uint64_t remap_saved_sid(std::unordered_map<uint64_t, uint64_t>* sid_map, uint64_t* next_sid,
                         uint64_t id) {
    auto [it, inserted] = sid_map->emplace(id, kRestoredId | *next_sid);
    if (inserted) ++(*next_sid);
    return it->second;
}

}  /* namespace */

void PrefixCache::collect_save_entries_locked(uint64_t now, SaveSnapshot* out,
                                              std::unordered_set<BlockHash, BlockHashHash>* want,
                                              std::unordered_map<uint64_t, uint64_t>* sid_map,
                                              uint64_t* next_sid) const {
    IdleTiers& T = *tiers_;
    /* Rows, minus the adapter ones: an adapter's load uid is in every block's key, and the next
     * process loads it under a new one. Their blocks and snapshots stay out with them. */
    struct RowRef { uint64_t id; const IdleTiers::Session* s; };
    std::vector<RowRef> rows;
    for (const auto& [id, s] : T.sessions_) {
        if (s.last_lora_slot >= 0 || s.chain.empty()) continue;
        rows.push_back({ id, &s });
        want->insert(s.chain.begin(), s.chain.end());
    }

    struct EntRef { const BlockHash* key; const Entry* e; const IdleTiers::Rec* r; };
    std::vector<EntRef> ents;
    for (const BlockHash& h : *want) {
        auto e = map_.find(h);
        auto r = T.recs_.find(h);
        if (e == map_.end() || r == T.recs_.end()) continue;
        const IdleTiers::Rec& rec = r->second;
        if (rec.host_slot < 0 || rec.pending || rec.doomed) continue;
        ents.push_back({ &e->first, &e->second, &rec });
    }
    std::sort(ents.begin(), ents.end(), [](const EntRef& a, const EntRef& b) {
        return a.e->used_ns != b.e->used_ns ? a.e->used_ns > b.e->used_ns : a.r->depth < b.r->depth;
    });

    out->slot_bytes = T.arena_.slot_bytes();
    out->ents.reserve(ents.size());
    for (const EntRef& x : ents) {
        const void* ptr = T.arena_.at(x.r->host_slot);
        if (!ptr) continue;
        SaveSnapshot::Ent e;
        e.key = *x.key;
        e.age_ns = age_of(now, x.e->used_ns);
        e.depth = x.r->depth;
        e.n_children = x.e->n_children;
        e.tokens = x.e->tokens;
        e.host_slot = x.r->host_slot;
        e.data = ptr;
        out->ents.push_back(std::move(e));
    }
    out->rows.reserve(rows.size());
    for (const RowRef& r : rows) {
        const IdleTiers::Session& s = *r.s;
        SaveSnapshot::Row row;
        row.id = remap_saved_sid(sid_map, next_sid, r.id);
        row.n_tokens = s.n_tokens;
        row.first_age_ns = age_of(now, s.first_seen_ns);
        row.last_age_ns = age_of(now, s.last_used_ns);
        row.label = s.label;
        row.chain = s.chain;
        out->rows.push_back(std::move(row));
    }
}

void PrefixCache::collect_save_ckpts(uint64_t now, const HostArena* ck_store,
                                     const std::unordered_set<BlockHash, BlockHashHash>& want,
                                     bool skip_reserved,
                                     const std::unordered_set<int32_t>* skip_ck_slots,
                                     std::unordered_map<uint64_t, uint64_t>* sid_map,
                                     uint64_t* next_sid,
                                     std::vector<SaveSnapshot::Ck>* out) const {
    for (const auto& [h, c] : ck_by_prefix_) {
        if (!c.valid || c.slot < 0 || !want.count(h)) continue;
        if (c.partial) continue;   /* prompt-tail prefill: upper windows stale; the flag is not on file */
        if (skip_reserved && reserved(h)) continue;
        if (skip_ck_slots && skip_ck_slots->count(c.slot)) continue;
        const void* ptr = ck_store->at(c.slot);
        if (!ptr) continue;
        SaveSnapshot::Ck ck;
        ck.prefix = c.prefix;
        ck.session = remap_saved_sid(sid_map, next_sid, c.session);
        ck.pos = c.pos;
        ck.age_ns = age_of(now, c.used_ns);
        ck.ck_slot = c.slot;
        ck.data = ptr;
        out->push_back(std::move(ck));
    }
}

int PrefixCache::prepare_save(const std::string& identity, HostArena* ck_store, SaveSnapshot* out,
                              const std::unordered_set<int32_t>* skip_ck_slots) const {
    if (!out) return RAD_E_INVAL;
    *out = SaveSnapshot{};
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) return RAD_E_UNSUPPORTED;
    IdleTiers& T = *tiers_;
    const uint64_t now = rad_mono_ns();
    std::unordered_set<BlockHash, BlockHashHash> want;
    std::unordered_map<uint64_t, uint64_t> sid_map;
    uint64_t next_sid = 1;
    {
        std::lock_guard lk(T.mu_);
        /* Build metadata copies before pinning so a vector allocation failure cannot leak pins. */
        collect_save_entries_locked(now, out, &want, &sid_map, &next_sid);
        /* Pin host slots after all allocations under T.mu_ have succeeded. */
        size_t kept = 0;
        for (size_t i = 0; i < out->ents.size(); ++i) {
            if (!T.arena_.pin(out->ents[i].host_slot)) continue;
            if (kept != i) out->ents[kept] = std::move(out->ents[i]);
            ++kept;
        }
        out->ents.resize(kept);
    }

    /* Checkpoint arena is governed by the caller's scheduler lock (not T.mu_), matching
     * finish_save(). Build metadata first, then pin. */
    const int64_t ck_bytes = slot_bytes_of(ck_store);
    out->id = file_id(identity, out->slot_bytes, ck_bytes, block_size_);
    out->block_size = block_size_;
    out->ck_bytes = ck_bytes;
    if (ck_bytes > 0 && ck_store) {
        std::vector<SaveSnapshot::Ck> cks;
        collect_save_ckpts(now, ck_store, want, /*skip_reserved=*/true, skip_ck_slots,
                           &sid_map, &next_sid, &cks);
        size_t kept = 0;
        for (size_t i = 0; i < cks.size(); ++i) {
            if (!ck_store->pin(cks[i].ck_slot)) continue;
            if (kept != i) cks[kept] = std::move(cks[i]);
            ++kept;
        }
        cks.resize(kept);
        out->cks = std::move(cks);
    }
    return RAD_OK;
}

void PrefixCache::finish_save(SaveSnapshot* snap, HostArena* ck_store) const {
    if (!snap) return;
    if (tiers_) {
        IdleTiers& T = *tiers_;
        std::lock_guard lk(T.mu_);
        bool unpinned_any = false;
        for (const SaveSnapshot::Ent& e : snap->ents)
            if (e.host_slot >= 0) {
                (void)T.arena_.unpin(e.host_slot);
                unpinned_any = true;
            }
        /* Unpinning restores host_lru_ eviction eligibility even when no slot had a deferred free,
         * so always clear wb_stuck_ to let deferred writebacks resume. */
        if (unpinned_any) T.wb_stuck_ = false;
    }
    if (ck_store) {
        for (const SaveSnapshot::Ck& c : snap->cks)
            if (c.ck_slot >= 0) (void)ck_store->unpin(c.ck_slot);
    }
    *snap = SaveSnapshot{};
}

int PrefixCache::write_save(const std::string& path, const SaveSnapshot& snap, FileStats* out) {
    if (!out) return RAD_E_INVAL;
    *out = FileStats{};
    if (snap.block_size <= 0 || snap.slot_bytes <= 0 || snap.ck_bytes < 0) return RAD_E_IO;
    for (const SaveSnapshot::Ent& x : snap.ents)
        if (!x.data || x.tokens.size() != (size_t)snap.block_size) return RAD_E_IO;
    for (const SaveSnapshot::Ck& c : snap.cks)
        if (!c.data || snap.ck_bytes <= 0) return RAD_E_IO;
    uint64_t total_bytes = 0;
    if (!snapshot_byte_size(snap, &total_bytes)) return RAD_E_IO;
    const std::string tmp = path + ".tmp";
    DirectOut o;
    /* Owner-only and new: the file holds every saved conversation's token ids. A .tmp left by a
     * crash is removed first; one that cannot be (another user's) fails the exclusive create. */
    std::remove(tmp.c_str());
    if (o.open(tmp, total_bytes) != RAD_OK) {
        RAD_WARN("prefix cache: cannot write %s: %s", tmp.c_str(), std::strerror(o.last_err));
        return RAD_E_IO;
    }
    const uint32_t id_len = (uint32_t)snap.id.size();
    o.raw(&id_len, sizeof id_len);
    o.raw(snap.id.data(), snap.id.size());
    o.val((uint64_t)snap.ents.size());
    o.val((uint64_t)snap.cks.size());
    o.val((uint64_t)snap.rows.size());
    for (const SaveSnapshot::Ent& x : snap.ents) {
        o.val(x.key);
        o.val(x.age_ns);
        o.val(x.depth);
        o.val(x.n_children);
        o.put(x.tokens.data(), (size_t)snap.block_size * sizeof(int32_t));
        o.put(x.data, (size_t)snap.slot_bytes);
    }
    for (const SaveSnapshot::Ck& c : snap.cks) {
        o.val(c.prefix);
        o.val(c.session);
        o.val(c.pos);
        o.val(c.age_ns);
        o.put(c.data, (size_t)snap.ck_bytes);
    }
    for (const SaveSnapshot::Row& r : snap.rows) {
        o.val(r.id);
        o.val(r.n_tokens);
        o.val(r.first_age_ns);
        o.val(r.last_age_ns);
        o.val((uint32_t)r.label.size());
        o.put(r.label.data(), r.label.size());
        o.val((uint64_t)r.chain.size());
        o.put(r.chain.data(), r.chain.size() * sizeof(BlockHash));
    }
    const uint64_t sum = o.sum;
    o.raw(&sum, sizeof sum);

    /* Written whole or not at all: a crash mid-write leaves only the .tmp, which is never read. */
    const bool ok = o.finish();
    out->bytes = (int64_t)o.total_written;
    if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
        const int err = !ok ? o.last_err : errno;
        RAD_WARN("prefix cache: writing %s failed: %s", path.c_str(), std::strerror(err));
        std::remove(tmp.c_str());
        return RAD_E_IO;
    }
    out->entries = (int64_t)snap.ents.size();
    out->snapshots = (int64_t)snap.cks.size();
    out->sessions = (int64_t)snap.rows.size();
    return RAD_OK;
}

int PrefixCache::save(const std::string& path, const std::string& identity,
                      const HostArena* ck_store, FileStats* out) const {
    if (!out) return RAD_E_INVAL;
    *out = FileStats{};
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) return RAD_E_UNSUPPORTED;
    IdleTiers& T = *tiers_;
    std::lock_guard lk(T.mu_);
    const uint64_t now = rad_mono_ns();

    std::unordered_set<BlockHash, BlockHashHash> want;
    std::unordered_map<uint64_t, uint64_t> sid_map;
    uint64_t next_sid = 1;
    SaveSnapshot snap;
    collect_save_entries_locked(now, &snap, &want, &sid_map, &next_sid);
    const int64_t ck_bytes = slot_bytes_of(ck_store);
    snap.id = file_id(identity, snap.slot_bytes, ck_bytes, block_size_);
    snap.block_size = block_size_;
    snap.ck_bytes = ck_bytes;
    if (ck_bytes > 0 && ck_store)
        collect_save_ckpts(now, ck_store, want, /*skip_reserved=*/false, nullptr,
                           &sid_map, &next_sid, &snap.cks);
    return write_save(path, snap, out);
}

int PrefixCache::load(const std::string& path, const std::string& identity, HostArena* ck_store,
                      FileStats* out) {
    if (!out) return RAD_E_INVAL;
    *out = FileStats{};
    DirectIn in;
    const int open_rc = in.open_fd(path);
    if (open_rc != RAD_OK) return open_rc;
    auto cold = [&](const char* why) {
        RAD_WARN("prefix cache: %s is not used (%s); starting cold", path.c_str(), why);
        return RAD_E_FORMAT;
    };
    /* Its bytes are served as KV: only a file this server's user wrote and nobody else can
     * change is read. Validate ownership/mode and host-tier availability BEFORE unlinking so an
     * untrusted path or misconfigured server never deletes a file it did not consume. */
    struct stat st{};
    if (::fstat(in.fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
        (st.st_mode & (S_IWGRP | S_IWOTH)) != 0) {
        return cold("not a regular file owned and writable only by this server's user");
    }
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) {
        return cold("this server has no host tier to load it into");
    }
    /* Used once, whatever happens below. */
    std::remove(path.c_str());
    const uint64_t fsize = st.st_size > 0 ? (uint64_t)st.st_size : 0;
    if (in.start(fsize) != RAD_OK) return RAD_E_NOMEM;

    IdleTiers& T = *tiers_;
    const int64_t slot_bytes = T.arena_.slot_bytes();
    const int64_t ck_bytes = slot_bytes_of(ck_store);
    const std::string want_id = file_id(identity, slot_bytes, ck_bytes, block_size_);
    uint32_t id_len = 0;
    std::string id;
    if (in.raw(&id_len, sizeof id_len) && id_len == want_id.size()) {
        id.resize(id_len);
        in.raw(id.data(), id_len);
    }
    if (!in.ok || id != want_id) return cold("written by another model, build or KV layout");
    uint64_t n_ent = 0, n_ck = 0, n_rows = 0;
    if (!in.val(&n_ent) || !in.val(&n_ck) || !in.val(&n_rows)) return cold("short file");
    if (n_ck > 0 && (ck_bytes <= 0 || !ck_store || !kv_))
        return cold("file contains snapshots but no memory snapshot store is active");
    const uint64_t ent_min = sizeof(BlockHash) + sizeof(uint64_t) + sizeof(int64_t) +
                             sizeof(uint8_t) + (uint64_t)block_size_ * sizeof(int32_t) +
                             (uint64_t)slot_bytes;
    const uint64_t ck_min = sizeof(BlockHash) + sizeof(uint64_t) + sizeof(int64_t) +
                            sizeof(uint64_t) + (uint64_t)ck_bytes;
    const uint64_t row_min = sizeof(uint64_t) + sizeof(int64_t) + sizeof(uint64_t) +
                             sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint64_t);
    if (in.rem < sizeof(uint64_t)) return cold("short file");
    uint64_t avail = in.rem - sizeof(uint64_t);
    if (n_ent > avail / ent_min) return cold("short file");
    avail -= n_ent * ent_min;
    if (n_ck > 0) {
        if (n_ck > avail / ck_min) return cold("short file");
        avail -= n_ck * ck_min;
    }
    if (n_rows > avail / row_min) return cold("short file");

    const uint64_t now = rad_mono_ns();
    std::vector<char> skip((size_t)std::max(slot_bytes, ck_bytes));
    std::vector<int32_t> toks((size_t)block_size_);
    {
        std::lock_guard lk(T.mu_);
        for (uint64_t i = 0; i < n_ent && in.ok; ++i) {
            BlockHash h;
            uint64_t age = 0;
            int64_t depth = 0;
            uint8_t children = 0;
            in.val(&h); in.val(&age); in.val(&depth); in.val(&children);
            in.get(toks.data(), toks.size() * sizeof(int32_t));
            /* Most valuable first: once the arena is full the rest is read past. */
            const int32_t slot = in.ok && !map_.count(h) ? T.arena_.alloc() : -1;
            void* dst = slot >= 0 ? T.arena_.at(slot) : skip.data();
            if (!in.get(dst, (size_t)slot_bytes)) {
                if (slot >= 0) T.arena_.free(slot);
                break;
            }
            if (slot < 0) continue;
            const uint64_t used = stamp_of(now, age);
            Entry e;
            e.tokens = toks;
            e.n_children = children;
            e.used_ns = used;
            map_.emplace(h, std::move(e));
            IdleTiers::Rec& r = T.recs_[h];
            r.tier = KVTier::Host;
            r.host_slot = slot;
            r.used_ns = used;
            r.depth = depth;
            T.relist(h, r);
            ++out->entries;
        }
    }

    for (uint64_t i = 0; i < n_ck && in.ok; ++i) {
        Ckpt c;
        uint64_t age = 0;
        in.val(&c.prefix); in.val(&c.session); in.val(&c.pos); in.val(&age);
        int32_t slot = -1;
        const bool fits = in.ok && ck_bytes > 0 && ck_store && kv_ &&
                          !ck_by_prefix_.count(c.prefix) && c.pos > 0 &&
                          c.pos % block_size_ == 0;
        if (fits && kv_->alloc_checkpoint(&slot) < 0) slot = -1;
        void* dst = slot >= 0 ? ck_store->at(slot) : skip.data();
        if (slot >= 0 && !dst) {
            kv_->free_checkpoint(slot);
            in.ok = false;
            break;
        }
        if (!in.get(dst, (size_t)ck_bytes)) {
            if (slot >= 0) kv_->free_checkpoint(slot);
            break;
        }
        if (slot < 0) continue;
        c.slot = slot;
        c.valid = true;
        c.used = c.made = ++clock_;
        c.used_ns = stamp_of(now, age);
        ck_by_prefix_.emplace(c.prefix, c);
        ++ck_positions_[c.pos];
        ck_by_session_[c.session].push_back(c.prefix);
        T.note_snapshot(c.prefix, slot, c.pos);
        ++out->snapshots;
    }

    {
        std::lock_guard lk(T.mu_);
        for (uint64_t i = 0; i < n_rows && in.ok; ++i) {
            uint64_t sid = 0, first = 0, last = 0, n_chain = 0;
            IdleTiers::Session s;
            uint32_t label_len = 0;
            in.val(&sid); in.val(&s.n_tokens); in.val(&first); in.val(&last); in.val(&label_len);
            if (!in.ok || label_len > (1u << 20) || label_len > in.rem) { in.ok = false; break; }
            s.label.resize(label_len);
            in.get(s.label.data(), label_len);
            in.val(&n_chain);
            if (!in.ok || n_chain > (1ull << 24) || n_chain > in.rem / sizeof(BlockHash)) {
                in.ok = false;
                break;
            }
            s.chain.resize((size_t)n_chain);
            in.get(s.chain.data(), s.chain.size() * sizeof(BlockHash));
            if (!in.ok || s.chain.empty() || T.sessions_.count(sid)) continue;
            /* Trim chains at the first block that was not loaded (e.g. smaller host arena than the
             * saved file) and drop sessions whose root was not loaded so non-hybrid models do not
             * keep phantom session rows. */
            size_t loaded = 0;
            while (loaded < s.chain.size() && map_.count(s.chain[loaded])) ++loaded;
            if (loaded == 0) continue;
            if (loaded < s.chain.size()) {
                s.chain.resize(loaded);
                s.n_tokens = std::min<int64_t>(s.n_tokens, (int64_t)loaded * block_size_);
            }
            s.first_seen_ns = stamp_of(now, first);
            s.last_used_ns = stamp_of(now, last);
            T.roots_[s.chain[0]].push_back(sid);
            T.sessions_.emplace(sid, std::move(s));
            ++out->sessions;
        }
    }

    uint64_t sum = 0;
    const uint64_t want = in.sum;
    if (!in.ok || !in.raw(&sum, sizeof sum) || sum != want) {
        clear();
        {
            std::lock_guard lk(T.mu_);
            T.sessions_.clear();
            T.roots_.clear();
        }
        *out = FileStats{};
        return cold("short file or bad checksum");
    }
    out->bytes = (int64_t)in.pos;
    /* Rows whose chain lost a block that was not saved (no host copy) are cut at the next step. */
    dead_pending_ = true;
    return RAD_OK;
}

}  /* namespace rad */
