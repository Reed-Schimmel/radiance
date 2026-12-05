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
#include <cstdio>
#include <cstring>
#include <unordered_set>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace rad {

namespace {

/* Restored sessions get ids no request of this process takes: request ids count up from one, so
 * the top bit keeps them apart and leaves each saved id distinct. */
constexpr uint64_t kRestoredId = 1ull << 63;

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

struct Out {
    FILE* f = nullptr;
    uint64_t sum = 0xcbf29ce484222325ull;
    bool ok = true;
    void raw(const void* p, size_t n) {
        if (ok && n && std::fwrite(p, 1, n, f) != n) ok = false;
    }
    void put(const void* p, size_t n) { sum = sum64(sum, p, n); raw(p, n); }
    template <class T> void val(const T& v) { put(&v, sizeof v); }
};

struct In {
    FILE* f = nullptr;
    uint64_t sum = 0xcbf29ce484222325ull;
    bool ok = true;
    bool raw(void* p, size_t n) {
        if (ok && n && std::fread(p, 1, n, f) != n) ok = false;
        return ok;
    }
    bool get(void* p, size_t n) {
        if (!raw(p, n)) return false;
        sum = sum64(sum, p, n);
        return true;
    }
    template <class T> bool val(T* v) { return get(v, sizeof *v); }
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

}  // namespace

int PrefixCache::save(const std::string& path, const std::string& identity,
                      const HostArena* ck_store, FileStats* out) const {
    *out = FileStats{};
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_) return RAD_E_UNSUPPORTED;
    IdleTiers& T = *tiers_;
    std::lock_guard lk(T.mu_);
    const uint64_t now = rad_mono_ns();

    /* Rows, minus the adapter ones: an adapter's load uid is in every block's key, and the next
     * process loads it under a new one. Their blocks and snapshots stay out with them. */
    struct Row { uint64_t id; const IdleTiers::Session* s; };
    std::vector<Row> rows;
    std::unordered_set<BlockHash, BlockHashHash> want;
    for (const auto& [id, s] : T.sessions_) {
        if (s.last_lora_slot >= 0 || s.chain.empty()) continue;
        rows.push_back({ id, &s });
        want.insert(s.chain.begin(), s.chain.end());
    }

    struct Ent { const BlockHash* key; const Entry* e; const IdleTiers::Rec* r; };
    std::vector<Ent> ents;
    for (const BlockHash& h : want) {
        auto e = map_.find(h);
        auto r = T.recs_.find(h);
        if (e == map_.end() || r == T.recs_.end()) continue;
        const IdleTiers::Rec& rec = r->second;
        if (rec.host_slot < 0 || rec.pending || rec.doomed) continue;
        ents.push_back({ &e->first, &e->second, &rec });
    }
    std::sort(ents.begin(), ents.end(), [](const Ent& a, const Ent& b) {
        return a.e->used_ns != b.e->used_ns ? a.e->used_ns > b.e->used_ns : a.r->depth < b.r->depth;
    });

    std::vector<const Ckpt*> cks;
    const int64_t ck_bytes = slot_bytes_of(ck_store);
    if (ck_bytes > 0)
        for (const auto& [h, c] : ck_by_prefix_)
            if (c.valid && c.slot >= 0 && want.count(h)) cks.push_back(&c);

    const std::string tmp = path + ".tmp";
    Out o;
    /* Owner-only and new: the file holds every saved conversation's token ids. A .tmp left by a
     * crash is removed first; one that cannot be (another user's) fails the exclusive create. */
    std::remove(tmp.c_str());
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    o.f = fd >= 0 ? ::fdopen(fd, "wb") : nullptr;
    if (!o.f && fd >= 0) ::close(fd);
    if (!o.f) {
        RAD_WARN("prefix cache: cannot write %s: %s", tmp.c_str(), std::strerror(errno));
        return RAD_E_IO;
    }
    std::setvbuf(o.f, nullptr, _IOFBF, 1 << 20);   /* records are a few small fields and a slot */
    const int64_t slot_bytes = T.arena_.slot_bytes();
    const std::string id = file_id(identity, slot_bytes, ck_bytes, block_size_);
    const uint32_t id_len = (uint32_t)id.size();
    o.raw(&id_len, sizeof id_len);
    o.raw(id.data(), id.size());
    o.val((uint64_t)ents.size());
    o.val((uint64_t)cks.size());
    o.val((uint64_t)rows.size());
    for (const Ent& x : ents) {
        o.val(*x.key);
        o.val(age_of(now, x.e->used_ns));
        o.val(x.r->depth);
        o.val(x.e->n_children);
        o.put(x.e->tokens.data(), (size_t)block_size_ * sizeof(int32_t));
        o.put(T.arena_.at(x.r->host_slot), (size_t)slot_bytes);
    }
    for (const Ckpt* c : cks) {
        o.val(c->prefix);
        o.val(kRestoredId | c->session);
        o.val(c->pos);
        o.val(age_of(now, c->used_ns));
        o.put(ck_store->at(c->slot), (size_t)ck_bytes);
    }
    for (const Row& r : rows) {
        const IdleTiers::Session& s = *r.s;
        o.val(kRestoredId | r.id);
        o.val(s.n_tokens);
        o.val(age_of(now, s.first_seen_ns));
        o.val(age_of(now, s.last_used_ns));
        o.val((uint32_t)s.label.size());
        o.put(s.label.data(), s.label.size());
        o.val((uint64_t)s.chain.size());
        o.put(s.chain.data(), s.chain.size() * sizeof(BlockHash));
    }
    const uint64_t sum = o.sum;
    o.raw(&sum, sizeof sum);

    /* Written whole or not at all: a crash mid-write leaves only the .tmp, which is never read. */
    bool ok = o.ok && std::fflush(o.f) == 0 && ::fsync(::fileno(o.f)) == 0;
    out->bytes = (int64_t)std::ftell(o.f);
    ok = std::fclose(o.f) == 0 && ok;
    if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
        RAD_WARN("prefix cache: writing %s failed: %s", path.c_str(), std::strerror(errno));
        std::remove(tmp.c_str());
        return RAD_E_IO;
    }
    out->entries = (int64_t)ents.size();
    out->snapshots = (int64_t)cks.size();
    out->sessions = (int64_t)rows.size();
    return RAD_OK;
}

int PrefixCache::load(const std::string& path, const std::string& identity, HostArena* ck_store,
                      FileStats* out) {
    *out = FileStats{};
    In in;
    const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) return errno == ENOENT ? RAD_E_NOTFOUND : RAD_E_IO;
    in.f = ::fdopen(fd, "rb");
    if (!in.f) { ::close(fd); return RAD_E_IO; }
    /* Used once, whatever happens below. */
    std::remove(path.c_str());
    struct Closer { FILE* f; ~Closer() { std::fclose(f); } } closer{ in.f };
    auto cold = [&](const char* why) {
        RAD_WARN("prefix cache: %s is not used (%s); starting cold", path.c_str(), why);
        return RAD_E_FORMAT;
    };
    /* Its bytes are served as KV: only a file this server's user wrote and nobody else can
     * change is read. The checksum catches damage, not a forger. */
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != ::geteuid() ||
        (st.st_mode & (S_IWGRP | S_IWOTH)) != 0)
        return cold("not a regular file owned and writable only by this server's user");
    if (!enabled_ || !tiers_ || !tiers_->host_on() || !demotable_)
        return cold("this server has no host tier to load it into");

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
        const bool fits = in.ok && !ck_by_prefix_.count(c.prefix) && c.pos > 0 &&
                          c.pos % block_size_ == 0;
        if (fits && kv_->alloc_checkpoint(&slot) < 0) slot = -1;
        void* dst = slot >= 0 ? ck_store->at(slot) : skip.data();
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
            if (!in.ok || label_len > (1u << 20)) { in.ok = false; break; }
            s.label.resize(label_len);
            in.get(s.label.data(), label_len);
            in.val(&n_chain);
            if (!in.ok || n_chain > (uint64_t)1 << 32) { in.ok = false; break; }
            s.chain.resize((size_t)n_chain);
            in.get(s.chain.data(), s.chain.size() * sizeof(BlockHash));
            if (!in.ok || s.chain.empty() || T.sessions_.count(sid)) continue;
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
    out->bytes = (int64_t)std::ftell(in.f);
    /* Rows whose chain lost a block that was not saved (no host copy) are cut at the next step. */
    dead_pending_ = true;
    return RAD_OK;
}

}  /* namespace rad */
