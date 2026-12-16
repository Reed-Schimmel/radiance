/* geometry.h -- the prefill chunk geometry, computed from the resolved kernels.
 *
 * The attention block size comes from the resolved attention kernel (§7.2) and the linear-state
 * chunk length from every resolved kernel that marks a parameter RAD_PROLE_SEQ_CHUNK, so the
 * operator never has to supply a minimum --max-num-batched-tokens by hand (as vLLM requires for
 * hybrid models). If the budget is below what the geometry needs, startup prints the number and
 * refuses: a smaller budget means chunks never land on a checkpoint boundary and the linear
 * prefix hit rate is zero.
 */
#pragma once
#include "rad_core.h"

#include <string>
#include <vector>

namespace rad {

struct ChunkGeometry {
    /* Attention block size, the lcm across every paged KV group. libr4d's paged attention is
     * compiled for 16 only. */
    int64_t attn_block = 1;

    /* Tile length of a linear-state scan (64 for libr4d's gated delta net). Taken from the
     * declared geometry and kernel constraints of every op whose schema marks a parameter
     * RAD_PROLE_SEQ_CHUNK. */
    int64_t state_chunk = 1;

    /* lcm(attn_block, state_chunk); every non-final prefill chunk is a multiple of it, so no
     * kernel is handed a partial tile. */
    int64_t quantum = 1;

    /* Linear-state checkpoint interval (§7.3): the operator's request rounded up to a multiple
     * of `quantum`, so a split at the interval is a legal chunk split. Zero without linear state
     * (see window_ckpt for the exception). */
    int64_t checkpoint_interval = 0;

    /* How many intervals one prefill chunk may carry from an interval boundary past the first
     * (Config::prefill_span); 1 without an interval grid. plan_chunk is where it acts. */
    int64_t span = 1;

    /* The budget of every step a span does not take (prefill_shared_tok). A span is for a prefill
     * alone in its step (Scheduler::step); a step carrying anything else is planned at this
     * budget as a deployment without a span plans it, so the span's extra rows never lengthen a
     * step other requests wait on. */
    int64_t shared_tok = 0;

    /* The smallest --max-num-batched-tokens this geometry can be served with. */
    int64_t min_max_tok = 1;

    /* Smallest upper bound a kernel places on the chunk length, or 0. Used only to report a
     * contradiction with `quantum`, never to clamp. */
    int64_t max_chunk = 0;

    /* Every contributor by name, for the startup line and the refusal. */
    std::string why;

    /* Trunk has a sliding-window KV group (RAD_KV_WINDOW). Even alongside linear state (where
     * window_ckpt is false because snapshots still cut the chunk at a quantum boundary), a prefix
     * hit cannot resume without a checkpoint, so tail_checkpoint decouples its minimum prompt
     * length and step-gain floor from a large checkpoint_interval. */
    bool has_window = false;
    /* No linear state but a sliding window: checkpoints snapshot the window behind an
     * interval boundary or the prompt's tail (KVManager::has_window_snapshot). Intermediate
     * snapshots let an edited prompt resume below its divergence instead of from zero.
     * tip-only skips interval snapshots and keeps the original tail-only chunking. */
    bool window_ckpt = false;
    /* Window checkpoints at interval boundaries too, not only at the tail: every policy but
     * tip-only, which keeps the tail alone and so splits no chunk at the interval. */
    bool window_periodic = false;

    /* --prefix-resume exact (Config::prefix_exact): a prefix hit resumes only where a cold prefill
     * of the same prompt starts a chunk, so the tokens it recomputes are cut into the cold run's
     * chunks. A kernel may round a row differently at another chunk length (a split-K count chosen
     * from M, a small-M path); in the same chunks, on an idle server, the hit's output is the cold
     * run's bit for bit. The grid is where an idle server's prefill chunks start: 0, then
     * grid_origin + k * grid. Where chunks split at the interval and it fits the budget, `grid` is
     * the interval times the span the budget holds, from grid_origin = the interval when that span
     * is over 1. Otherwise `grid` is --max-num-batched-tokens rounded down to the quantum, and the
     * interval is rounded up to a multiple of it. Zero when not exact. */
    bool    exact = false;
    int64_t grid = 0;
    int64_t grid_origin = 0;

    /* --checkpoint-inside (Config::ckpt_inside_cuts): a prefill alone in its step keeps its
     * interval checkpoints inside its chunk, up to `inside` of them, instead of a chunk ending at
     * each, so the chunk can be --max-num-batched-tokens long and still leave a resume point every
     * interval. 0 where it does not apply (a span, window snapshots, no interval). Under exact the
     * grid is then the interval itself: every interval checkpoint is a resume point, which is the
     * cold run's partition only where the model's prefill is partition-invariant (the operator's
     * --checkpoint-inside on says so). */
    int64_t inside = 0;

    bool checkpoints() const { return checkpoint_interval > 0; }

    /* The deepest grid position at or below `pos`; `pos` itself when not exact. */
    int64_t grid_floor(int64_t pos) const {
        if (pos <= 0) return 0;
        if (!exact || grid <= 0) return pos;
        if (pos < grid_origin) return 0;
        return grid_origin + (pos - grid_origin) / grid * grid;
    }
    bool on_grid(int64_t pos) const { return grid_floor(pos) == pos; }
};

/* The budget of a step a span does not take (ChunkGeometry::shared_tok), from the configuration
 * alone: --max-num-batched-tokens less the span's extra intervals, at least one interval, and the
 * whole budget without a span. The engine states it to the plugin before declare
 * (RadBuildCtx::max_mixed_tok) and the scheduler plans by it, so the two agree. */
int64_t prefill_shared_tok(const Config& cfg);

/* ChunkGeometry::window_ckpt from the program and the configuration alone, without resolving or
 * reporting the geometry: a trunk's sliding window, no linear state, a prefix cache and an
 * interval. Bring-up asks it before the geometry is resolved (Engine::drafter_window_snap). */
bool window_snapshots(const Program& prog, const Config& cfg);

/* Resolve the geometry from the declared program and the operator's budgets.
 *
 * Returns RAD_E_INVAL when cfg.max_tok is too small (the required number is in
 * out->min_max_tok, the reason in out->why; the caller stops), and RAD_E_SHAPE when two kernels'
 * constraints contradict each other, which is a kernel-set bug. */
int chunk_geometry_resolve(const Program& prog, const Config& cfg, ChunkGeometry* out);

/* The step sizes (rows) of the activation arena's smaller levels, smallest first (Engine::probe_arena_levels):
 * 4x apart from `lo` up to the chunk (`max_tok`), or up to the span's shared budget when there is one,
 * plus the shared budget itself. Only the full plan, the top, holds the prefill stager's ring; every
 * level lends it, so a step is staged only if it is larger than the largest level (stager min_rows).
 * `raised` is a chunk the automatic rule chose above kAutoChunkBase: the levels then stop where the default
 * chunk's would, so a step the default stages (more than the default's top level) is staged too. */
std::vector<int64_t> arena_ladder(int64_t lo, int64_t max_tok, int64_t span_rows, bool raised);

/* Why the automatic chunk rule does not apply, as a phrase for one INFO line; empty when it may. */
struct AutoChunkGate {
    bool named_max = false;        /* --max-num-batched-tokens given */
    bool max_not_default = false;  /* max_tok is not the default, though not named */
    bool tp = false, deterministic = false, debug_graph = false, calib_or_kld = false, disk_tier = false;
    bool no_host_pool = false, lora = false, cvec = false, host_backend = false, span = false;
    bool kv_resident = false, placement = false, generator = false;
};
std::string autochunk_skip_reason(const AutoChunkGate& g);

/* ---- the prefill chunk chosen from the machine (Engine::auto_chunk) ----------------------------
 *
 * Where routed experts are read from host memory, a prefill chunk stages every non-resident expert
 * of a layer once whatever its length, so the link bills the chunk a fixed time and a longer chunk
 * spreads it over more tokens. The chunk is raised until the link no longer outlasts the compute,
 * under a cap and a share of the card for the activation arena. Constants are named here so the
 * one place states them. */
constexpr int64_t kAutoChunkBase       = 2048;            /* Config::max_tok's default */
constexpr int64_t kAutoChunkCap        = 8192;            /* the largest chunk the rule picks */
constexpr double  kAutoChunkLinkBps    = 12.0e9;          /* host-to-card rate assumed (PCIe 3 x16, measured 12.3) */
constexpr double  kAutoChunkComputeTokS = 4000.0;         /* prefill rate assumed when compute-bound (inferred) */
constexpr int64_t kAutoChunkArenaShare = 8;               /* the arena may take 1/N of the card */

struct AutoChunkIn {
    int64_t base_tok       = kAutoChunkBase;
    int64_t cap_tok        = kAutoChunkCap;
    int64_t quantum        = 1;     /* chunk geometry's quantum, 1 when not known */
    int64_t expert_bytes   = 0;     /* the rank's expert plane */
    int64_t resident_bytes = 0;     /* of it, what the card holds (the rest is read from host memory) */
    int64_t arena_base     = 0;     /* arena bytes declared at base_tok */
    int64_t arena_cap      = 0;     /* arena bytes declared at cap_tok */
    int64_t vram_capacity  = 0;
};

struct AutoChunkOut {
    int64_t tok = 0;                /* the chunk to serve; base_tok when nothing is raised */
    int64_t staged_bytes = 0;       /* experts read from host memory a chunk */
    int64_t wanted_tok = 0;         /* the chunk at which compute is taken to cover the link */
    int64_t arena_at_tok = 0;       /* the arena at `tok`, interpolated */
    bool    arena_limited = false;  /* the arena share, not the cap or the need, set `tok` */
    std::string why;
};

/* The rule: nothing off the card, or too little to matter, keeps base_tok. Otherwise the smallest
 * base_tok * 2^k whose compute time (tokens / kAutoChunkComputeTokS) covers the staging time
 * (staged bytes / kAutoChunkLinkBps), up to cap_tok, then stepped down while the interpolated arena
 * is over 1/kAutoChunkArenaShare of the card, rounded down to the quantum, never below base_tok. */
AutoChunkOut autochunk_choose(const AutoChunkIn& in);

}  /* namespace rad */
