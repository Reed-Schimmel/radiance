/* stage.cpp -- see stage.h, which states the ordering rule. */
#include "kvstream/stage.h"

#include "device/device.h"
#include "kvstream/bind.h"
#include "runtime/wtab.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace rad {

namespace {
/* What the pass staged, reported at the next pass's start. */
struct PassStage {
    uint64_t layers = 0, bytes = 0;
    int64_t  tokens = 0, ctx = 0, live_row = 0;   /* live_row: the history one layer reads */
    int64_t  bound_blocks = 0;                    /* blocks a layer's copy covers, the gaps it joins included */
    int64_t  runs = 0;                            /* ranges a layer's list carries */
    int      phase = -1;
};

/* A staged layer's copy: ranges of its mirror row (by group-local position, not model layer) to
 * the same offsets from the pool base, where both views start. */
struct StageSrc {
    std::vector<uint64_t> src, dst, len;
    int64_t               bytes = 0;      /* the ranges' total */
};

/* The one list in flight per Ctx: the layer it fills and the ride it waits on. */
struct StagePipe {
    RadEvent done = nullptr;
    int      inflight = -1;    /* the layer the outstanding list fills */
    int      group = -1;
    void*    mark = nullptr;
    int64_t  bytes = 0;        /* what that list was told to move, for the pass's counter */
    Ctx*     ctx = nullptr;
    uint64_t pass_id = 0;

    void clear() {
        inflight = -1;
        group    = -1;
        bytes    = 0;
        ctx      = nullptr;
        pass_id  = 0;
        mark     = nullptr;
    }

    ~StagePipe() {
        if (mark) {
            rad_ride_release(mark, nullptr, 0);
            mark = nullptr;
        }
        if (done) {
            rad_event_destroy(done);
            done = nullptr;
        }
        clear();
    }
};

/* Per-Ctx staging state, keyed by Ctx* rather than thread_local so Ctx::shutdown() on another
 * thread reliably drains and destroys its DMA event/ride before the host mirror is freed. */
struct StageState {
    int        last_layer = -1;
    int        last_group = -1;
    uint64_t   pass_id = 0;
    PassStage  pass;
    StagePipe  pipe;
    StageSrc   src;
    bool       warned_ride = false;
};

std::mutex g_stage_mu;
std::unordered_map<const Ctx*, std::unique_ptr<StageState>> g_stages;

StageState* stage_state(const Ctx* c, bool create) {
    if (!c) return nullptr;
    std::lock_guard<std::mutex> lk(g_stage_mu);
    auto it = g_stages.find(c);
    if (it != g_stages.end()) return it->second.get();
    if (!create) return nullptr;
    auto st = std::make_unique<StageState>();
    StageState* p = st.get();
    g_stages.emplace(c, std::move(st));
    return p;
}

bool trace_stage() {
    static const bool on = std::getenv("RADIANCE_KV_STAGE_TRACE") != nullptr;
    return on;
}

/* Under RADIANCE_KV_STAGE_TRACE, one line per pass that staged: the bytes it moved against the
 * bytes of history it could read. */
void report_pass(const PassStage& ps) {
    if (!ps.layers || !trace_stage()) return;
    const double live = (double)ps.live_row * (double)ps.layers;
    RAD_INFO("kv streaming: stage pass phase=%d tokens=%lld ctx=%lld: %llu layers, %.1f MiB moved, "
             "%.1f MiB of live history (%.1fx), bound %lld blocks in %lld ranges",
             ps.phase, (long long)ps.tokens, (long long)ps.ctx,
             (unsigned long long)ps.layers, (double)ps.bytes / (1024.0 * 1024.0),
             live / (1024.0 * 1024.0), live > 0.0 ? (double)ps.bytes / live : 0.0,
             (long long)ps.bound_blocks, (long long)ps.runs);
}

/* A list handed over by arm_and_submit() is normally waited for by the next kvstage_wait or
 * consumed by kvstage_next, but a pass can end with one in flight. On the transition back to the
 * ring such a list, still writing base + 0, would land on the ring's layer-0 slots after the
 * refill the map reset causes, and `res` would call another layer's bytes resident. */
static void stage_pipe_drain(Ctx* c, StageState& st, bool sync_stream) {
    if (st.pipe.inflight < 0) return;
    if (c && c->stream() && st.pipe.done) {
        (void)rad_event_wait(c->stream(), st.pipe.done);
        if (sync_stream) (void)rad_stream_sync(c->stream());
    }
    if (st.pipe.mark) rad_ride_release(st.pipe.mark, nullptr, 0);
    st.pipe.clear();
}
}  /* namespace */

/* A pass visits its layers in order and may ask for one layer once per attention launch, so a
 * layer is staged once and a consecutive repeat is already done. */
static void kvstage_begin_pass(StageState& st) {
    report_pass(st.pass);
    st.last_layer = -1;
    st.last_group = -1;
    st.pass = PassStage();
    ++st.pass_id;
}

void kvstream_enter(Ctx* c, const RadBatch* b) {
    if (!c) return;
    StageState* stp = stage_state(c, b != nullptr);
    if (!stp) return;
    StageState& st = *stp;
    kvstage_begin_pass(st);
    stage_pipe_drain(c, st, /*sync_stream=*/false);
    if (!b) return;
    st.pass.tokens = b->n_tok;
    st.pass.ctx    = b->max_ctx_len;
    st.pass.phase  = b->phase;
    for (int i = 0; i < b->n_kv_groups; ++i) {
        if (!b->kv[i].stream) continue;
        KVPoolBinding* kb = c->kv_binding(b->kv[i].group);
        if (!kb || !kb->has_stage) continue;
        const bool was_stage = kb->depth == 1;
        kv_binding_enter(*kb, kv_pass_view(b->phase, b->n_tok, b->n_seq, b->n_spec));
        /* Back on the ring after a staged pass, the residency maps describe bytes the stage has
         * overwritten. A staged pass copies whole layers to the pool at block-id identity (block b
         * at base + b * block_bytes), which overlaps the ring's slots of other layers, and the
         * copy leaves the maps alone: a decode that trusts them reads another layer's, or another
         * request's, KV without a fault. The maps are reset, so the first ring pass resolves every
         * live block from the mirror as a request's first pass does. `slots < blocks` holds for
         * every stream with a stage: bringup gives a stream whose ring covers its context no
         * mirror, no resolve and no stage. */
        if (was_stage && kb->depth == 0) {
            const RadKVStream* ks = b->kv[i].stream;
            const int64_t bb     = ks->block_bytes;
            const int64_t blocks = bb > 0 ? ks->host_layer_stride / bb : 0;
            const int64_t layers = ks->host_layer_stride > 0
                                       ? ks->host_bytes / ks->host_layer_stride : 0;
            if (blocks > 0 && layers > 0 && ks->slots > 0 && ks->slots < blocks) {
                /* A list of the pass that just ended lands before the refill, not after it. */
                stage_pipe_drain(c, st, /*sync_stream=*/false);
                (void)rad_memset_async(ks->res, 0xff,
                                       layers * blocks * (int64_t)sizeof(int32_t), c->stream());
                (void)rad_memset_async(ks->slot_block, 0xff,
                                       layers * ks->slots * (int64_t)sizeof(int32_t),
                                       c->stream());
                (void)rad_memset_async(ks->slot_state, 0,
                                       layers * ks->slots * 2 * (int64_t)sizeof(int32_t),
                                       c->stream());
            }
        }
        /* The history one layer can read, up to the longest sequence's end, for the report. */
        if (kb->stage.bytes > 0 && b->kv[i].block_size > 0 && b->kv[i].stream->block_bytes > 0) {
            const int64_t reach = b->max_ctx_len + b->max_q_len;
            const int64_t live_blocks = (reach + b->kv[i].block_size - 1) / b->kv[i].block_size;
            const int64_t row = std::min(live_blocks * b->kv[i].stream->block_bytes, kb->stage.bytes);
            if (row > st.pass.live_row) st.pass.live_row = row;
            int64_t staged = 0;
            for (const KVStageRun& r : kb->stage_runs) staged += r.bytes;
            const int64_t bound = staged / b->kv[i].stream->block_bytes;
            if (bound > st.pass.bound_blocks) st.pass.bound_blocks = bound;
            if ((int64_t)kb->stage_runs.size() > st.pass.runs) st.pass.runs = (int64_t)kb->stage_runs.size();
        }
    }
}

void kvstream_runs(const std::vector<const std::vector<int32_t>*>& tables, int64_t block_bytes,
                   std::vector<KVStageRun>* out) {
    out->clear();
    if (block_bytes <= 0) return;
    using Run = std::pair<int64_t, int64_t>;   /* [first, end) in blocks */
    thread_local std::vector<Run> r, m, j;
    thread_local std::vector<int64_t> gaps;
    r.clear();
    /* Runs of consecutive ids in table order: an allocator that hands out ascending ids makes a
     * long table a few runs, so the sort below is over runs, not entries. */
    for (const std::vector<int32_t>* t : tables) {
        if (!t) continue;
        for (const int32_t id : *t) {
            if (id < 0) continue;
            if (!r.empty() && r.back().second == id) ++r.back().second;
            else r.emplace_back((int64_t)id, (int64_t)id + 1);
        }
    }
    if (r.empty()) return;
    std::sort(r.begin(), r.end());
    m.clear();
    for (const Run& x : r) {
        if (!m.empty() && x.first <= m.back().second + kStageGapBlocks)
            m.back().second = std::max(m.back().second, x.second);
        else
            m.push_back(x);
    }
    if ((int64_t)m.size() > kStageMaxRuns) {
        /* Join across the smallest gaps: every gap up to the one that leaves kStageMaxRuns. */
        gaps.clear();
        for (size_t i = 1; i < m.size(); ++i) gaps.push_back(m[i].first - m[i - 1].second);
        const size_t cut = m.size() - (size_t)kStageMaxRuns;   /* gaps to close, at least */
        std::nth_element(gaps.begin(), gaps.begin() + (ptrdiff_t)(cut - 1), gaps.end());
        const int64_t th = gaps[cut - 1];
        j.clear();
        for (const Run& x : m) {
            if (!j.empty() && x.first - j.back().second <= th) j.back().second = x.second;
            else j.push_back(x);
        }
        m.swap(j);
    }
    for (const Run& x : m)
        out->push_back(KVStageRun{ x.first * block_bytes, (x.second - x.first) * block_bytes });
}

void kvstream_step_runs(const KVManager& kv, const RadBatch* b, const std::vector<uint64_t>* seqs,
                        std::vector<std::vector<KVStageRun>>* runs) {
    runs->resize((size_t)std::max(0, (int)kv.n_groups()));
    const bool stages = b && kv_pass_view(b->phase, b->n_tok, b->n_seq, b->n_spec) == KVView::Stage;
    thread_local std::vector<const std::vector<int32_t>*> tables;
    for (int g = 0; g < kv.n_groups(); ++g) {
        std::vector<KVStageRun>& out = (*runs)[(size_t)g];
        out.clear();
        const RadKVStream* st = kv.stream_view(g);
        if (!st || st->block_bytes <= 0) continue;
        if (stages && seqs) {
            tables.clear();
            for (const uint64_t q : *seqs) tables.push_back(&kv.block_table(q, g));
            kvstream_runs(tables, st->block_bytes, &out);
            if (!out.empty()) continue;
        }
        const int64_t top = kv.held_top_blocks(g);
        if (top > 0) out.push_back(KVStageRun{ 0, top * st->block_bytes });
    }
}

void kvstream_bound_live(Ctx* c, const std::vector<std::vector<KVStageRun>>& runs) {
    if (!c) return;
    for (size_t g = 0; g < runs.size(); ++g) {
        KVPoolBinding* b = c->kv_binding((int)g);
        if (!b || !b->has_stage) continue;
        b->stage_runs = runs[g];
    }
}

namespace {

bool stage_src(Ctx* ctx, int group, const RadKVGroupBatch* kvb, int layer, StageSrc* o) {
    const KVPoolBinding* b = ctx->kv_binding(group);
    const RadKVStream* st = kvb ? kvb->stream : nullptr;
    if (!b || !st) return false;
    const int64_t li = ctx->kv_layer_index(group, layer);
    if (!st->host || st->block_bytes <= 0 || st->host_layer_stride <= 0 || li < 0) return false;
    const uint8_t* row = st->host + li * st->host_layer_stride;
    /* The stage holds one layer, and the mirror row is one layer of the same layout. */
    int64_t end = b->bytes;
    if (end <= 0 || end > st->host_layer_stride) end = st->host_layer_stride;
    o->src.clear(); o->dst.clear(); o->len.clear();
    o->bytes = 0;
    bool clamped = false;
    auto add = [&](int64_t off, int64_t n) {
        if (off >= end) { clamped = true; return; }
        if (n > end - off) clamped = true;
        n = std::min(n, end - off);
        if (n <= 0) return;
        o->src.push_back((uint64_t)(uintptr_t)(row + off));
        o->dst.push_back((uint64_t)(uintptr_t)((uint8_t*)b->base + off));
        o->len.push_back((uint64_t)n);
        o->bytes += n;
    };
    /* Only the step's ranges (stage.h, "Volume"); none set copies the row. */
    if (b->stage_runs.empty()) add(0, end);
    for (const KVStageRun& r : b->stage_runs) add(r.off, r.bytes);
    if (clamped) {
        /* Once, not per step: a run naming a block past the mirror row means pool and host
         * layer disagree on the layout, and the bytes past the clamp silently never stage --
         * attention then reads a row that is part copy and part stale. The clamp is the
         * memory-safe answer; this is the promise that it is never a silent one. */
        static std::atomic<bool> said{false};
        if (log_once(said))
            RAD_WARN("kvstream: group %d stage runs reach past the host layer's end (%lld of "
                     "%lld bytes): the stage drops what lies past it, and staged attention "
                     "reads stale bytes there (first of possibly many)",
                     group, (long long)end, (long long)st->host_layer_stride);
    }
    return o->bytes > 0;
}

/* Whether the card has the DMA queue the pipelined path needs. */
bool dma_stage(Ctx* c) {
    return rad_xp_supported(c->device()) != 0;
}

/* Arm the completion word in stream order and hand the list over. The arm (a 1 written by the
 * weight table's patch dispatch, runtime/wtab.h) is also what completes the list's ride, so the
 * list cannot write its 0 before the 1 the wait looks for. */
bool arm_and_submit(Ctx* c, StageState& st, int group, int layer, const StageSrc& s, void* mark) {
    uint32_t* word = nullptr;
    if (!st.pipe.done || rad_event_dma(st.pipe.done, c->stream(), &word) < 0) return false;
    WtabPatch arm;
    arm.n = 1;
    arm.dst[0] = (void**)(void*)word;
    arm.val[0] = (void*)(uintptr_t)1;
    /* The word reads pending from rad_event_dma on: a list that will not write its 0 leaves it
     * completed in stream order instead, or it would stay out of the signal pool for good. */
    auto abandon = [&] { (void)rad_event_dma_complete(st.pipe.done, c->stream()); return false; };
    if (wtab_patch(arm, c->stream()) < 0) return abandon();
    /* No yield: the compute stream waits on this copy, so yielding the link to a hold whose release
     * is behind that wait would deadlock (docs/KV-STREAMING.md §6.1). */
    if (rad_xp_list(c->device(), mark, (int)s.len.size(), s.src.data(), s.dst.data(), s.len.data(),
                    word, 0, RAD_XP_NO_YIELD) != RAD_OK)
        fatal("kv streaming: the DMA queue failed a list part way (%s); exiting for restart",
              rad_dev_last_error());
    st.pipe.inflight = layer;
    st.pipe.group    = group;
    st.pipe.mark     = mark;
    st.pipe.bytes    = s.bytes;
    st.pipe.ctx      = c;
    st.pipe.pass_id  = st.pass_id;
    if (trace_stage())
        RAD_INFO("kv streaming: handed over layer %d (%lld bytes), behind %lld", layer,
                 (long long)s.bytes, (long long)rad_xp_behind(c->device()));
    return true;
}

/* The copy on the compute stream: for a backend with no DMA queue, and when no ride is spare. */
int serial_stage(Ctx* c, const StageSrc& s) {
    RadStream st = c->stream();
    for (size_t i = 0; i < s.len.size(); ++i) {
        void* d = (void*)(uintptr_t)s.dst[i];
        const void* f = (const void*)(uintptr_t)s.src[i];
        const int64_t n = (int64_t)s.len[i];
        const int rc = ((n | (int64_t)s.dst[i] | (int64_t)s.src[i]) & 15) == 0
                           ? rad_memcpy_ranges_async(d, f, n, nullptr, 0, st)
                           : rad_memcpy_async(d, f, n, st);
        if (rc < 0) return rc;
    }
    return 0;
}

void count_stage(Ctx* c, StageState& st, int group, int layer, int64_t bytes) {
    st.last_layer = layer;
    st.last_group = group;
    st.pass.layers += 1;
    st.pass.bytes  += (uint64_t)bytes;
    if (trace_stage() && c->rank() == 0)
        RAD_INFO("kv streaming: stage layer %d (%lld bytes)", layer, (long long)bytes);
}

/* While recording, a host tape step that re-runs the arm and the submit at every play. */
int stage_issue_host(Ctx* c, int group, int layer, bool after) {
    if (c->recording())
        return c->tape_kv_stage(after, group, layer);
    return kvstage_run(c, group, layer, after);
}

}  /* namespace */

/* Before the layer's store: wait for the pipelined copy, or copy now. 1 when staged, 0 when the
 * group has no stage view. A failure fails the step and returns 1, so the caller stops rather
 * than read an unstaged layer. */
static int kvstage_wait(Ctx* c, int group, const RadKVGroupBatch* kvb, int layer) {
    if (!c || !kvb || !kvb->stream) return 0;
    const KVPoolBinding* b = c->kv_binding(group);
    if (!b || !b->has_stage || b->depth != 1) return 0;
    if (const StageState* st = stage_state(c, false)) {
        if (layer == st->last_layer && group == st->last_group) return 1;
    }
    return stage_issue_host(c, group, layer, false);
}

/* After every attention launch of `layer`: start the copy of the group's next layer, riding the
 * next dispatch on the compute stream. Nothing reads the stage again before the next layer's
 * wait. */
static int kvstage_next(Ctx* c, int group, int layer) {
    if (!c) return 0;
    const KVPoolBinding* b = c->kv_binding(group);
    if (!b || !b->has_stage || b->depth != 1) return 0;
    return stage_issue_host(c, group, layer, true);
}

int kvstage_run(Ctx* c, int group, int layer, bool after) {
    if (!c) return 0;
    const RadBatch* b = c->batch();
    const RadKVGroupBatch* kvb = nullptr;
    if (b)
        for (int i = 0; i < b->n_kv_groups; ++i)
            if ((int)b->kv[i].group == group) { kvb = &b->kv[i]; break; }
    if (!kvb || !kvb->stream) return 0;
    const KVPoolBinding* kb = c->kv_binding(group);
    if (!kb || !kb->has_stage || kb->depth != 1) return 0;

    StageState& st = *stage_state(c, true);
    if (!after) {
        /* Make `layer`'s row whole. A pipelined list was handed over at the layer before; its
         * wait is a barrier on the compute stream. */
        if (st.pipe.inflight >= 0 &&
            (st.pipe.inflight != layer || st.pipe.group != group ||
             st.pipe.ctx != c || st.pipe.pass_id != st.pass_id)) {
            /* A list for a layer this pass does not read (one an earlier pass started): it must
             * land before anything rewrites the buffer. */
            stage_pipe_drain(c, st, /*sync_stream=*/false);
        }
        if (st.pipe.inflight == layer && st.pipe.group == group &&
            st.pipe.ctx == c && st.pipe.pass_id == st.pass_id) {
            if (rad_event_wait(c->stream(), st.pipe.done) < 0) {
                if (st.pipe.mark) rad_ride_release(st.pipe.mark, nullptr, 0);
                st.pipe.clear();
                rad_step_fail(c, "kv streaming: the compute stream could not wait for the stage copy "
                                 "the DMA engine is filling; the layer's attention would read the "
                                 "previous layer's bytes");
                return 1;
            }
            const int64_t moved = st.pipe.bytes;
            if (st.pipe.mark) rad_ride_release(st.pipe.mark, nullptr, 0);
            st.pipe.clear();
            count_stage(c, st, group, layer, moved);
            return 1;
        }
        StageSrc& s = st.src;
        if (!stage_src(c, group, kvb, layer, &s)) {
            rad_step_fail(c, "kv streaming: a layer needs its prefill stage but the group has no host "
                             "mirror row for it, so the attention would read an unstaged layer");
            return 1;
        }
        /* Nothing pipelined (the pass's first layer): copy now and wait, in the layer's prologue. */
        if (dma_stage(c)) {
            if (!st.pipe.done && rad_event_create_local(&st.pipe.done) < 0) st.pipe.done = nullptr;
            void* mark = nullptr;
            if (st.pipe.done && rad_ride(c->stream(), &mark) == RAD_OK) {
                if (arm_and_submit(c, st, group, layer, s, mark)) {
                    const bool ok = rad_event_wait(c->stream(), st.pipe.done) >= 0;
                    if (st.pipe.mark) rad_ride_release(st.pipe.mark, nullptr, 0);
                    st.pipe.clear();
                    if (ok) {
                        count_stage(c, st, group, layer, s.bytes);
                        return 1;
                    }
                    rad_step_fail(c, "kv streaming: the compute stream could not wait for the stage copy "
                                     "the DMA engine is filling; the layer's attention would read the "
                                     "previous layer's bytes");
                    return 1;
                } else {
                    rad_ride_release(mark, nullptr, 0);
                }
            }
        }
        if (serial_stage(c, s) < 0) {
            rad_step_fail(c, "kv streaming: the prefill stage copy failed; the layer's attention "
                             "would read the previous layer's bytes");
            return 1;
        }
        count_stage(c, st, group, layer, s.bytes);
        return 1;
    }

    /* Do not overwrite an already in-flight stage list or leak its ride handle: if another
     * streamed group or duplicate call already has a list in flight for this Ctx, leave the
     * next layer to stage on demand at its kvstage_wait. */
    if (st.pipe.inflight >= 0) return 0;
    /* The group's next bound layer, if any. */
    int next = -1;
    const auto& ls = kb->layer_slot;
    for (int l = layer + 1; l < (int)ls.size(); ++l)
        if (c->kv_layer_index(group, l) >= 0) { next = l; break; }
    if (next < 0 || !dma_stage(c)) return 0;
    if (!st.pipe.done && rad_event_create_local(&st.pipe.done) < 0) st.pipe.done = nullptr;
    if (!st.pipe.done) return 0;
    StageSrc& s = st.src;
    if (!stage_src(c, group, kvb, next, &s)) return 0;
    /* No spare ride: the next layer's wait copies it on the compute stream. */
    void* mark = nullptr;
    if (rad_ride(c->stream(), &mark) != RAD_OK) {
        if (!st.warned_ride) {
            st.warned_ride = true;
            RAD_INFO("rank %d: kv streaming: no spare ride for the stage's DMA list, so its layer "
                     "copies serially", c->rank());
        }
        return 0;
    }
    if (!arm_and_submit(c, st, group, next, s, mark)) {
        rad_ride_release(mark, nullptr, 0);
        return 0;
    }
    return 0;
}

void kvstage_drain(Ctx* c) {
    if (!c) return;
    if (StageState* st = stage_state(c, false))
        stage_pipe_drain(c, *st, /*sync_stream=*/false);
}

void kvstage_shutdown(Ctx* c) {
    if (!c) return;
    std::unique_ptr<StageState> owned;
    {
        std::lock_guard<std::mutex> lk(g_stage_mu);
        auto it = g_stages.find(c);
        if (it == g_stages.end()) return;
        owned = std::move(it->second);
        g_stages.erase(it);
    }
    if (!owned) return;
    stage_pipe_drain(c, *owned, /*sync_stream=*/true);
    if (owned->pipe.done) {
        rad_event_destroy(owned->pipe.done);
        owned->pipe.done = nullptr;
    }
}

}  /* namespace rad */

extern "C" int rad_kv_stage_layer(RadCtx* c, rad_kvgroup group, const RadKVGroupBatch* kvb,
                                  int layer) {
    using namespace rad;
    if (!c || !kvb || !kvb->stream) return 0;
    return kvstage_wait(static_cast<Ctx*>(c), group, kvb, layer);
}

extern "C" int rad_kv_stage_next(RadCtx* c, rad_kvgroup group, int layer) {
    using namespace rad;
    if (!c) return 0;
    return kvstage_next(static_cast<Ctx*>(c), group, layer);
}
