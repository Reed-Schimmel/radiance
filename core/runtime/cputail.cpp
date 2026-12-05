/* cputail.cpp -- the CPU tail's host half: Ctx::ct_* and the worker pool. See cputail.h. */
#include "ctx.h"
#include "cputail_state.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "wtab.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cpuid.h>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#if !(defined(RAD_HAVE_HIP) && RAD_HAVE_HIP)
extern "C" int rad_ct_post_launch(int32_t*, int32_t*, int, int, void* const*, rad::CtPools,
                                  const int8_t*, const float*, int, int, int, int, int, int,
                                  rad::CtBox*, rad::CtCtl*, int, int, int, int, void*) {
    return -1;
}
extern "C" int rad_ct_merge_launch(rad::CtCtl*, const uint32_t*, const uint16_t*, uint16_t*, int,
                                   int, rad::CtStats*, const rad::CtBox*, float*,
                                   unsigned long long, int, void*) {
    return -1;
}
#endif

namespace rad {

namespace {

constexpr int kGuChunk = 32;     /* gate_up weight rows an item */
constexpr int kDnChunk = 64;     /* down weight rows an item */
constexpr uint32_t kNapCycles = 20000;   /* MWAITX timer, TSC cycles (~4 us) */

int env_int(const char* k, int dflt) {
    const char* v = std::getenv(k);
    return v && *v ? std::atoi(v) : dflt;
}

bool ct_have_mwaitx() {
    static const bool have = [] {
        unsigned a, b, c, d;
        return __get_cpuid(0x80000001u, &a, &b, &c, &d) && ((c >> 29) & 1u);
    }();
    return have;
}
__attribute__((target("mwaitx"))) void ct_arm(const volatile void* line) {
    _mm_monitorx(const_cast<void*>(line), 0, 0);
}
__attribute__((target("mwaitx"))) void ct_nap() { _mm_mwaitx(2, 0, kNapCycles); }

void futex_wait(std::atomic<uint32_t>* w, uint32_t v, long ms) {
    timespec ts{ ms / 1000, (ms % 1000) * 1000000L };
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAIT_PRIVATE, v, &ts, nullptr, 0);
}
void futex_wake_all(std::atomic<uint32_t>* w) {
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

/* Waits until done() or *stop; spins a while, then naps with MWAITX on `line` (a store there wakes
 * it). Every ~1 ms of naps it asks idle(), which may block the thread on a futex (and must return
 * promptly once work can come); the handoff stays a spin while steps are in flight. */
template <class Done, class Idle>
bool ct_wait(const volatile void* line, Done done, Idle idle, const std::atomic<bool>& stop) {
    for (int i = 0; i < 4000; ++i) {
        if (done()) return true;
        _mm_pause();
    }
    const bool nap = ct_have_mwaitx();
    for (uint32_t k = 1;; ++k) {
        if (nap) {
            ct_arm(line);
            if (done()) return true;
            ct_nap();
        } else {
            _mm_pause();
        }
        if (done()) return true;
        if ((k & 255u) == 0) {
            if (stop.load(std::memory_order_relaxed)) return false;
            idle();
            if (done()) return true;
        }
    }
}

inline float bfr(float f) { return rad_bf16_to_f32(rad_f32_to_bf16(f)); }

void fwht128(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
}

/* |codes| and the sign masks of one row of n int8 codes (n % 64 == 0). */
__attribute__((target("avx512f,avx512bw"))) void prep_row(const int8_t* q, int n, uint8_t* abs,
                                                          uint64_t* neg) {
    for (int i = 0; i < n; i += 64) {
        const __m512i v = _mm512_loadu_si512((const void*)(q + i));
        _mm512_storeu_si512((void*)(abs + i), _mm512_abs_epi8(v));
        neg[i / 64] = (uint64_t)_mm512_movepi8_mask(v);
    }
}

/* out[r] = sum over nb 128-blocks of dot(a_r, w) * asc_r[b >> ash] * wsc[b], for R rows. The int8
 * product is |a| (u8) against w with a's sign applied (VNNI's u8 x s8). */
template <int R>
__attribute__((target("avx512f,avx512bw,avx512vnni"))) inline void dot_rows(
    const int8_t* w, const uint16_t* ws, int nb, const uint8_t* const* ab, const uint64_t* const* ng,
    const float* const* asc, int ash, float* out) {
    __m512 f[R];
    for (int r = 0; r < R; ++r) f[r] = _mm512_setzero_ps();
    const __m512i z = _mm512_setzero_si512();
    for (int b = 0; b < nb; ++b) {
        const __m512i w0 = _mm512_loadu_si512((const void*)(w + b * 128));
        const __m512i w1 = _mm512_loadu_si512((const void*)(w + b * 128 + 64));
        const float wsc = rad_bf16_to_f32(ws[b]);
        for (int r = 0; r < R; ++r) {
            const __m512i a0 = _mm512_loadu_si512((const void*)(ab[r] + b * 128));
            const __m512i a1 = _mm512_loadu_si512((const void*)(ab[r] + b * 128 + 64));
            const __m512i s0 = _mm512_mask_sub_epi8(w0, (__mmask64)ng[r][2 * b], z, w0);
            const __m512i s1 = _mm512_mask_sub_epi8(w1, (__mmask64)ng[r][2 * b + 1], z, w1);
            __m512i acc = _mm512_dpbusd_epi32(z, a0, s0);
            acc = _mm512_dpbusd_epi32(acc, a1, s1);
            f[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(asc[r][b >> ash] * wsc),
                                   f[r]);
        }
    }
    for (int r = 0; r < R; ++r) out[r] = _mm512_reduce_add_ps(f[r]);
}

/* dot_rows over any number of rows, four at a time. */
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void dot_any(
    const int8_t* w, const uint16_t* ws, int nb, const uint8_t* const* ab, const uint64_t* const* ng,
    const float* const* asc, int ash, int nr, float* out) {
    int r = 0;
    for (; r + 4 <= nr; r += 4) dot_rows<4>(w, ws, nb, ab + r, ng + r, asc + r, ash, out + r);
    switch (nr - r) {
    case 3: dot_rows<3>(w, ws, nb, ab + r, ng + r, asc + r, ash, out + r); break;
    case 2: dot_rows<2>(w, ws, nb, ab + r, ng + r, asc + r, ash, out + r); break;
    case 1: dot_rows<1>(w, ws, nb, ab + r, ng + r, asc + r, ash, out + r); break;
    default: break;
    }
}

}  // namespace

/* The pool's main loop; `id` 0 waits for the mailbox. */
void ct_worker(CtState& x, int id) {
    char nm[16];
    std::snprintf(nm, sizeof nm, "rad-ct%d.%d", x.rank, id);
    pthread_setname_np(pthread_self(), nm);
    {
        /* Rank r's workers on the top cores of CCD r (cpus 8r .. 8r+7), leaving the bottom ones. */
        const int base = env_int("RADIANCE_CPU_TAIL_CPU0", -1);
        const int cpu = base >= 0 ? base + x.rank * x.nthr + id : x.rank * 8 + 8 - x.nthr + id;
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
            cpu_set_t s;
            CPU_ZERO(&s);
            CPU_SET(cpu, &s);
            pthread_setaffinity_np(pthread_self(), sizeof s, &s);
        }
    }
    uint32_t last = 0;
    uint64_t epoch = 0;
    const int n_thr = x.nthr;
    auto barrier = [&] {
        const uint64_t target = (++epoch) * (uint64_t)n_thr;
        x.bar.fetch_add(1, std::memory_order_acq_rel);
        while (x.bar.load(std::memory_order_acquire) < target) _mm_pause();
    };
    for (;;) {
        uint32_t seq = 0;
        uint64_t t0 = 0;
        if (id == 0) {
            volatile CtBox* b = x.box;
            auto idle = [&] {
                if (!x.eng_idle.load() || rad_mono_ns() - x.idle_since_ns.load() < x.idle_ns) return;
                /* Asleep until a step is issued; the 1 s timeout only re-checks the mailbox. */
                x.t0_sleeping.store(1);
                bool slept = false;
                for (;;) {
                    const uint32_t k = x.kick.load();
                    if (!x.eng_idle.load() || b->seq != last || x.stop.load()) break;
                    slept = true;
                    futex_wait(&x.kick, k, 1000);
                }
                x.t0_sleeping.store(0);
                if (slept) {
                    ++x.t0_sleeps;
                    if (b->seq != last) ++x.t0_late;
                }
            };
            if (!ct_wait(&b->seq, [&] { return b->seq != last; }, idle, x.stop)) return;
            t0 = rad_mono_ns();
            std::atomic_thread_fence(std::memory_order_acquire);
            seq = b->seq;
            /* The layer's work. */
            x.n_jobs = std::min<int>((int)b->n_jobs, kCtMaxJobs);
            x.rows = b->rows; x.top_k = b->top_k; x.layer = b->layer;
            x.n_embd = b->n_embd; x.a_group = b->a_group;
            const CtLayer& L = x.layers[(size_t)std::clamp(x.layer, 0, kCtMaxLayers - 1)];
            x.wq[0] = L.wq[0]; x.wq[1] = L.wq[1]; x.wmax = L.wmax;
            int ti = 0, ia = 0, ic = 0;
            for (int j = 0; j < x.n_jobs; ++j) {
                x.jobs[j] = const_cast<const CtJob&>(x.box->jobs[j]);
                const CtJob& jb = x.jobs[j];
                x.job_ti[j] = ti;
                x.item0[0][j] = ia;
                x.item0[2][j] = ic;
                ia += (int)((2 * x.wq[jb.cls & 1] + kGuChunk - 1) / kGuChunk);
                ic += (x.n_embd + kDnChunk - 1) / kDnChunk;
                for (int i = 0; i < jb.n && ti < kCtMaxSlots; ++i, ++ti) {
                    const int row = jb.row0 + i;
                    x.ti_row[ti] = row;
                    x.ti_job[ti] = j;
                    x.ti_tok[ti] = x.box->slot[row] / std::max(1, x.top_k);
                }
            }
            x.job_ti[x.n_jobs] = ti;
            x.item0[0][x.n_jobs] = ia;
            x.item0[2][x.n_jobs] = ic;
            x.n_tail = ti;
            /* The activation rows, once: |codes|, signs and scales. */
            const int nas = x.n_embd / x.a_group;
            for (int r = 0; r < x.rows; ++r) {
                prep_row(x.box->aq + (size_t)r * x.n_embd, x.n_embd,
                         x.a_abs.data() + (size_t)r * kCtMaxEmbd,
                         x.a_neg.data() + (size_t)r * (kCtMaxEmbd / 64));
                for (int s = 0; s < nas; ++s)
                    x.a_sc[(size_t)r * (kCtMaxEmbd / 128) + s] = x.box->as[(size_t)r * nas + s];
            }
            x.n_items[0] = ia; x.n_items[1] = ti; x.n_items[2] = ic;
            for (int p = 0; p < 3; ++p) x.base[p] = x.items[p].load(std::memory_order_relaxed);
            /* The test hook: one late answer, which the merge must survive. */
            if (x.stall_layer >= 0 && !x.stalled && x.rank == 0 && x.layer == x.stall_layer &&
                x.n_layers >= x.stall_after) {
                x.stalled = true;
                RAD_WARN("rank %d: cpu tail TEST STALL (RADIANCE_CPU_TAIL_TEST_STALL): the workers "
                         "sleep 2500 ms at layer %d, mailbox %u", x.rank, x.layer, seq);
                std::this_thread::sleep_for(std::chrono::milliseconds(2500));
            }
            x.last_go_ns.store(rad_mono_ns());
            x.go.store(seq, std::memory_order_seq_cst);
            if (x.sleepers.load(std::memory_order_seq_cst) > 0) futex_wake_all(&x.go);
        } else {
            auto idle = [&] {
                if (rad_mono_ns() - x.last_go_ns.load() < x.idle_ns) return;
                x.sleepers.fetch_add(1, std::memory_order_seq_cst);
                while (x.go.load(std::memory_order_seq_cst) == last && !x.stop.load())
                    futex_wait(&x.go, last, 1000);
                x.sleepers.fetch_sub(1, std::memory_order_seq_cst);
            };
            if (!ct_wait(&x.go, [&] { return x.go.load(std::memory_order_acquire) != last; }, idle,
                         x.stop))
                return;
            seq = x.go.load(std::memory_order_acquire);
        }
        last = seq;
        const int64_t wmax = x.wmax;
        const int n_embd = x.n_embd;
        const int ash = x.a_group == 256 ? 1 : 0;

        /* Phase A: gate_up, items of kGuChunk weight rows of one job. */
        for (;;) {
            const int64_t k = (int64_t)(x.items[0].fetch_add(1, std::memory_order_relaxed) - x.base[0]);
            if (k >= x.n_items[0]) break;
            int j = 0;
            while (j + 1 < x.n_jobs && x.item0[0][j + 1] <= k) ++j;
            const CtJob& jb = x.jobs[j];
            const int64_t fc = x.wq[jb.cls & 1];
            const int64_t n0 = (k - x.item0[0][j]) * kGuChunk;
            const int64_t n1 = std::min<int64_t>(n0 + kGuChunk, 2 * fc);
            const int nr = x.job_ti[j + 1] - x.job_ti[j];
            const uint8_t* ab[kCtMaxSlots];
            const uint64_t* ng[kCtMaxSlots];
            const float* asc[kCtMaxSlots];
            for (int r = 0; r < nr; ++r) {
                const int t = x.ti_tok[x.job_ti[j] + r];
                ab[r] = x.a_abs.data() + (size_t)t * kCtMaxEmbd;
                ng[r] = x.a_neg.data() + (size_t)t * (kCtMaxEmbd / 64);
                asc[r] = x.a_sc.data() + (size_t)t * (kCtMaxEmbd / 128);
            }
            const int8_t* W = (const int8_t*)(uintptr_t)jb.gu;
            const uint16_t* S = (const uint16_t*)(uintptr_t)jb.gus;
            const int nb = n_embd / 128;
            float out[kCtMaxSlots];
            for (int64_t n = n0; n < n1; ++n) {
                dot_any(W + n * n_embd, S + n * nb, nb, ab, ng, asc, ash, nr, out);
                const int64_t col = (n / fc) * wmax + (n % fc);
                for (int r = 0; r < nr; ++r)
                    x.gbuf[(size_t)(x.job_ti[j] + r) * (2 * kCtMaxFf) + col] = bfr(out[r]);
            }
        }
        barrier();

        /* Phase B: per tail row, silu(gate) * up, the rotation and the int8 quantiser. */
        for (;;) {
            const int64_t ti = (int64_t)(x.items[1].fetch_add(1, std::memory_order_relaxed) - x.base[1]);
            if (ti >= x.n_items[1]) break;
            const int64_t fc = x.wq[x.jobs[x.ti_job[ti]].cls & 1];
            const float* g = x.gbuf.data() + (size_t)ti * (2 * kCtMaxFf);
            float v[kCtMaxFf];
            for (int64_t i = 0; i < fc; ++i) {
                const float gt = g[i], up = g[wmax + i];
                v[i] = bfr(gt / (1.0f + std::exp(-gt)) * up);
            }
            int8_t q[kCtMaxFf];
            for (int64_t b0 = 0; b0 < fc; b0 += 128) {
                fwht128(v + b0);
                float amax = 0.f;
                for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(v[b0 + i]));
                const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f;
                const float inv = 1.0f / sc;
                for (int i = 0; i < 128; ++i) {
                    float c = v[b0 + i] * inv;
                    c = c > 127.f ? 127.f : (c < -127.f ? -127.f : c);
                    q[b0 + i] = (int8_t)std::nearbyint(c);
                }
                x.q_sc[(size_t)ti * (kCtMaxFf / 128) + b0 / 128] = sc;
            }
            prep_row(q, (int)fc, x.q_abs.data() + (size_t)ti * kCtMaxFf,
                     x.q_neg.data() + (size_t)ti * (kCtMaxFf / 64));
        }
        barrier();

        /* Phase C: down, items of kDnChunk weight rows of one job, bf16 rows into the plane. */
        for (;;) {
            const int64_t k = (int64_t)(x.items[2].fetch_add(1, std::memory_order_relaxed) - x.base[2]);
            if (k >= x.n_items[2]) break;
            int j = 0;
            while (j + 1 < x.n_jobs && x.item0[2][j + 1] <= k) ++j;
            const CtJob& jb = x.jobs[j];
            const int64_t fc = x.wq[jb.cls & 1];
            const int nb = (int)(fc / 128);
            const int64_t n0 = (k - x.item0[2][j]) * kDnChunk;
            const int64_t n1 = std::min<int64_t>(n0 + kDnChunk, n_embd);
            const int nr = x.job_ti[j + 1] - x.job_ti[j];
            const uint8_t* ab[kCtMaxSlots];
            const uint64_t* ng[kCtMaxSlots];
            const float* asc[kCtMaxSlots];
            for (int r = 0; r < nr; ++r) {
                const int ti = x.job_ti[j] + r;
                ab[r] = x.q_abs.data() + (size_t)ti * kCtMaxFf;
                ng[r] = x.q_neg.data() + (size_t)ti * (kCtMaxFf / 64);
                asc[r] = x.q_sc.data() + (size_t)ti * (kCtMaxFf / 128);
            }
            const int8_t* W = (const int8_t*)(uintptr_t)jb.dn;
            const uint16_t* S = (const uint16_t*)(uintptr_t)jb.dns;
            float out[kCtMaxSlots];
            for (int64_t n = n0; n < n1; ++n) {
                dot_any(W + n * fc, S + n * nb, nb, ab, ng, asc, 0, nr, out);
                for (int r = 0; r < nr; ++r)
                    x.plane[(size_t)x.ti_row[x.job_ti[j] + r] * n_embd + n] = rad_f32_to_bf16(out[r]);
            }
        }
        barrier();

        if (id == 0) {
            _mm_sfence();
            __atomic_store_n(x.done, seq, __ATOMIC_RELEASE);
            const uint64_t t1 = rad_mono_ns();
            ++x.n_layers;
            x.n_jobs_tot += (uint64_t)x.n_jobs;
            x.n_rows_tot += (uint64_t)x.n_tail;
            for (int j = 0; j < x.n_jobs; ++j) {
                const int64_t fc = x.wq[x.jobs[j].cls & 1];
                x.bytes_tot += (uint64_t)(2 * fc * n_embd + (int64_t)n_embd * fc) * 33 / 32;
            }
            x.busy_us += (double)(t1 - t0) * 1e-3;
            if (t1 - x.last_log_ns > 20000000000ull) {
                x.last_log_ns = t1;
                const double rel = x.hst->sum_r2 > 0 ? std::sqrt(x.hst->sum_d2 / x.hst->sum_r2) : 0;
                RAD_INFO("rank %d: cpu tail: %llu layers, %.2f experts and %.2f rows a layer, "
                         "%.1f us a layer, %.1f GB/s; merge timeouts %llu; idle sleeps %llu, "
                         "late wakes %llu%s",
                         x.rank, (unsigned long long)x.n_layers,
                         (double)x.n_jobs_tot / (double)x.n_layers,
                         (double)x.n_rows_tot / (double)x.n_layers, x.busy_us / (double)x.n_layers,
                         x.busy_us > 0 ? (double)x.bytes_tot / (x.busy_us * 1e3) : 0.0,
                         (unsigned long long)x.hst->timeouts, (unsigned long long)x.t0_sleeps,
                         (unsigned long long)x.t0_late, "");
                if (x.check)
                    RAD_INFO("rank %d: cpu tail check: %llu rows against the card, rel l2 %.3e, "
                             "max abs %.3e", x.rank, (unsigned long long)x.hst->checked_rows, rel,
                             x.hst->max_abs);
            }
        }
    }
}

void Ctx::ct_open(const uint64_t* lo, const uint64_t* hi, int n) {
    if (ct_ || device_is_host()) return;
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") ||
        !__builtin_cpu_supports("avx512vnni")) {
        RAD_WARN("rank %d: cpu tail off: the host has no AVX-512 VNNI", rank_);
        return;
    }
    auto x = std::make_unique<CtState>();
    x->rank = rank_;
    x->nthr = std::clamp(env_int("RADIANCE_CPU_TAIL_THREADS", 7), 1, 32);
    x->cap = std::clamp(env_int("RADIANCE_CPU_TAIL_MAX", kCtMaxJobs), 0, kCtMaxJobs);
    x->check = env_int("RADIANCE_CPU_TAIL_CHECK", 0) != 0;
    x->idle_ns = (uint64_t)std::max(1, env_int("RADIANCE_CPU_TAIL_IDLE_MS", 50)) * 1000000ull;
    x->stall_layer = env_int("RADIANCE_CPU_TAIL_TEST_STALL", -1);
    x->stall_after = (uint64_t)std::max(0, env_int("RADIANCE_CPU_TAIL_TEST_STALL_AFTER", 20000));
    /* The device wall clock is 100 MHz on RDNA 3/4. */
    x->limit = (unsigned long long)std::clamp(env_int("RADIANCE_CPU_TAIL_WATCHDOG_MS", 2000), 1, 5000) *
               100000ull;
    x->max_timeouts = std::max(1, env_int("RADIANCE_CPU_TAIL_MAX_TIMEOUTS", 3));
    for (int i = 0; i < n && x->pools.n < kCtMaxPools; ++i) {
        if (hi[i] <= lo[i]) continue;
        x->pools.lo[x->pools.n] = lo[i];
        x->pools.hi[x->pools.n] = hi[i];
        ++x->pools.n;
    }
    if (x->pools.n == 0) return;
    if (rad_dev_set(device_) < 0) return;
    x->box   = (CtBox*)rad_dev_alloc((int64_t)sizeof(CtBox), RAD_MEM_HOST_PINNED);
    x->done  = (uint32_t*)rad_dev_alloc(64, RAD_MEM_HOST_PINNED);
    x->plane = (uint16_t*)rad_dev_alloc((int64_t)kCtMaxSlots * kCtMaxEmbd * 2, RAD_MEM_HOST_PINNED);
    x->maps  = (void**)rad_dev_alloc((int64_t)kCtMaxLayers * kCtMaxNe * 4 * 8, RAD_MEM_HOST_PINNED);
    x->hst   = (CtStats*)rad_dev_alloc((int64_t)sizeof(CtStats), RAD_MEM_HOST_PINNED);
    x->ctl   = (CtCtl*)rad_dev_alloc((int64_t)sizeof(CtCtl), RAD_MEM_DEVICE);
    x->fb    = (float*)rad_dev_alloc((int64_t)kCtMaxSlots * 2 * kCtFbFf * 4, RAD_MEM_DEVICE);
    const bool ok = x->box && x->done && x->plane && x->maps && x->hst && x->ctl && x->fb &&
                    rad_dev_device_ptr(x->box) == (void*)x->box &&
                    rad_dev_device_ptr((void*)(uintptr_t)x->pools.lo[0]) ==
                        (void*)(uintptr_t)x->pools.lo[0] &&
                    rad_memset_async(x->ctl, 0, sizeof(CtCtl), stream_) >= 0 &&
                    rad_stream_sync(stream_) >= 0;
    if (!ok) {
        RAD_WARN("rank %d: cpu tail off: no pinned memory for it, or the card does not address "
                 "the host pool at its host address", rank_);
        ct_free(*x);
        return;
    }
    std::memset((void*)x->box, 0, sizeof(CtBox));
    std::memset(x->done, 0, 64);
    std::memset(x->plane, 0, (size_t)kCtMaxSlots * kCtMaxEmbd * 2);
    std::memset((void*)x->maps, 0, (size_t)kCtMaxLayers * kCtMaxNe * 4 * 8);
    std::memset((void*)x->hst, 0, sizeof(CtStats));
    x->layers.resize(kCtMaxLayers);
    x->a_abs.assign((size_t)kCtMaxRows * kCtMaxEmbd, 0);
    x->a_neg.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 64), 0);
    x->a_sc.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 128), 0.f);
    x->gbuf.assign((size_t)kCtMaxSlots * 2 * kCtMaxFf, 0.f);
    x->q_abs.assign((size_t)kCtMaxSlots * kCtMaxFf, 0);
    x->q_neg.assign((size_t)kCtMaxSlots * (kCtMaxFf / 64), 0);
    x->q_sc.assign((size_t)kCtMaxSlots * (kCtMaxFf / 128), 0.f);
    x->last_log_ns = rad_mono_ns();
    CtState* xs = x.get();
    RAD_INFO("rank %d: cpu tail armed (int8 rotated experts): %d workers once a layer binds, at "
             "most %d experts a layer%s, %d pool range(s), "
             "workers block after %llu ms idle, watchdog %llu ms then the card recomputes, off after "
             "%d timeouts%s",
             rank_, xs->nthr, xs->cap, xs->check ? ", CHECK mode (the card computes them too)" : "",
             xs->pools.n, (unsigned long long)(xs->idle_ns / 1000000ull),
             xs->limit / 100000ull, xs->max_timeouts,
             xs->stall_layer >= 0 ? fmt(", TEST STALL armed at layer %d after %llu layers",
                                        xs->stall_layer, (unsigned long long)xs->stall_after).c_str()
                                  : "");
    ct_ = std::move(x);
}

void Ctx::ct_free(CtState& x) {
    for (void* p : { (void*)x.box, (void*)x.done, (void*)x.plane, (void*)x.maps, (void*)x.hst })
        if (p) rad_dev_free(p, RAD_MEM_HOST_PINNED);
    if (x.ctl) rad_dev_free(x.ctl, RAD_MEM_DEVICE);
    if (x.fb) rad_dev_free(x.fb, RAD_MEM_DEVICE);
}

void Ctx::ct_close() {
    if (!ct_) return;
    CtState& x = *ct_;
    if (stream_) rad_stream_sync(stream_);
    if (lane1_) rad_stream_sync(lane1_);
    x.stop = true;
    x.kick.fetch_add(1);
    futex_wake_all(&x.kick);
    futex_wake_all(&x.go);   /* the sleepers see `stop`; `go` itself must not move */
    for (auto& t : x.thr)
        if (t.joinable()) t.join();
    if (x.n_layers) {
        const double rel = x.hst->sum_r2 > 0 ? std::sqrt(x.hst->sum_d2 / x.hst->sum_r2) : 0;
        RAD_INFO("rank %d: cpu tail: %llu layers, %.2f experts a layer, %.1f us a layer, merge "
                 "timeouts %llu; check rows %llu rel l2 %.3e max abs %.3e", x.rank,
                 (unsigned long long)x.n_layers, (double)x.n_jobs_tot / (double)x.n_layers,
                 x.busy_us / (double)x.n_layers, (unsigned long long)x.hst->timeouts,
                 (unsigned long long)x.hst->checked_rows, rel, x.hst->max_abs);
    }
    ct_free(x);
    ct_.reset();
}

/* The layer's map from expert place to its four table entries; false until every table is bound.
 * Host memory only, so it may run inside a recorded pass. */
bool Ctx::ct_bind(int layer, const RadCpuTail& d) {
    CtState& x = *ct_;
    void** map = x.maps + (size_t)layer * kCtMaxNe * 4;
    bool all = true;
    for (int64_t e = 0; e < d.n_reg; ++e) {
        void** ent[4] = {};
        bool usable = true;
        for (int k = 0; k < 4 && usable; ++k) {
            const rad_weight w = d.parts[e * 4 + k];
            if (!w || (size_t)w >= wmemb_head_.size() || wmemb_head_[w] < 0) { usable = false; break; }
            const WMemb& m = wmemb_[(size_t)wmemb_head_[w]];
            if (m.next >= 0) { usable = false; break; }
            const WeightTable& t = wtabs_[(size_t)m.slot];
            if (!t.dev || !t.checked) { all = false; usable = false; break; }
            ent[k] = (void**)t.dev + m.entry;
            std::vector<int32_t>& sl = x.layers[(size_t)layer].slots;
            if (std::find(sl.begin(), sl.end(), m.slot) == sl.end()) sl.push_back(m.slot);
        }
        for (int k = 0; k < 4; ++k)
            __atomic_store_n(&map[e * 4 + k], usable ? (void*)ent[k] : nullptr, __ATOMIC_RELAXED);
    }
    return all;
}

/* table_refresh's patch walk for ct_post, which runs ahead of the GEMM that owns the table: an
 * entry that has no pointer yet (a file-tier unit the stager has not staged) is written null, so
 * ct_post leaves that expert on the card, instead of failing the step; and the pending entries stay
 * pending, so the GEMM's own refresh after the stager patches them again. */
int Ctx::ct_refresh_live(WeightTable& t) {
    if (!t.checked || !t.dev) return RAD_OK;
    WtabPatch pt;
    auto one = [&](int64_t e) -> int {
        if (e < 0 || e >= t.n) return RAD_OK;
        void* p = resolve_weight((rad_weight)(t.first + e));   /* null: not staged yet */
        if (t.cur[(size_t)e] == p) return RAD_OK;
        t.cur[(size_t)e] = p;
        pt.dst[pt.n] = static_cast<void**>(t.dev) + e;
        pt.val[pt.n] = p;
        if (++pt.n == (uint32_t)kWtabPatch) {
            RAD_TRY(wtab_patch(pt, cur_stream()));
            ++n_wtab_patches_;
            pt.n = 0;
        }
        return RAD_OK;
    };
    if (t.full) {
        for (int64_t e = 0; e < t.n; ++e) RAD_TRY(one(e));
    } else {
        for (int32_t e : t.pend) RAD_TRY(one(e));
    }
    if (pt.n > 0) {
        ++n_wtab_patches_;
        RAD_TRY(wtab_patch(pt, cur_stream()));
    }
    return RAD_OK;
}

/* One weight table brought up to the mover's residency ahead of the post, recorded on a tape as a
 * kTapeCtTable step (the play refreshes the same table again). */
int Ctx::ct_refresh_slot(int32_t slot) {
    if (slot < 0 || (size_t)slot >= wtabs_.size()) return RAD_OK;
    WeightTable& t = wtabs_[(size_t)slot];
    if (rec_) {
        tape_cut();
        TapeStep st;
        st.kind = kTapeCtTable;
        st.lane = (uint8_t)lane_;
        st.opd = 1;
        st.a = slot;
        st.b = 0;
        rec_->steps.push_back(st);
        tape_pause(true);
    }
    int rc = RAD_OK;
    if (t.full || !t.pend.empty()) rc = ct_refresh_live(t);
    if (rec_) tape_pause(false);
    return rc;
}

int Ctx::ct_post(const RadCpuTail* d) {
    if (!ct_ || !d) return 0;
    CtState& x = *ct_;
    if (d->layer < 0 || d->layer >= kCtMaxLayers || d->rows <= 0 || d->rows > kCtMaxRows ||
        d->rows * d->top_k > kCtMaxSlots || d->n_reg <= 0 || d->n_reg > kCtMaxNe ||
        d->n_embd > kCtMaxEmbd || d->n_embd % 128 || (d->a_group != 128 && d->a_group != 256) ||
        d->wmax > kCtMaxFf || d->wq[0] % 128 || d->wq[1] % 128 || !d->parts ||
        d->n_embd > kCtFbEmbd || d->wmax > kCtFbFf || d->wq[0] > d->wmax || d->wq[1] > d->wmax)
        return 0;   /* outside what the merge's fallback serves: the layer stays on the card */
    CtLayer& L = x.layers[(size_t)d->layer];
    if (!L.seen) {
        L.wq[0] = d->wq[0]; L.wq[1] = d->wq[1]; L.wmax = d->wmax;
        L.seen = true;
    }
    if (!L.bound) {
        L.slots.clear();
        L.bound = ct_bind(d->layer, *d);
        if (!L.bound) {
            /* Before the GEMMs' first issue: the pass stays on the card, and no recording of it is
             * kept (the next issue refreshes and posts; see ct_unready_). */
            ct_unready_ = true;
            return 0;
        }
        if (!x.started) {
            x.started = true;
            CtState* xs = &x;
            for (int i = 0; i < xs->nthr; ++i) xs->thr.emplace_back([xs, i] { ct_worker(*xs, i); });
            RAD_INFO("rank %d: cpu tail: %d workers started at layer %d", rank_, xs->nthr,
                     d->layer);
        }
    }
    /* The card's entries as the mover has them now, not as the last pass left them (an expert
     * promoted out of the pool since may have its old slot refilled): a table is otherwise
     * refreshed only at its GEMM's issue, after this post. A host step on a tape (kTapeCtTable).
     * A file-tier entry not staged yet reads null: that expert stays on the card. */
    for (int32_t slot : L.slots) RAD_TRY(ct_refresh_slot(slot));
    int32_t* eoff = (int32_t*)buf_ptr(d->eoff);
    int32_t* sorted = (int32_t*)buf_ptr(d->sorted);
    const char* aq = (const char*)buf_ptr(d->aq);
    const char* as = (const char*)buf_ptr(d->as);
    if (!eoff || !sorted || !aq || !as) return 0;
    const int64_t n_as = d->n_embd / d->a_group;
    if (rad_ct_post_launch(eoff, sorted, (int)(d->rows * d->top_k), (int)d->n_reg,
                           (void* const*)(x.maps + (size_t)d->layer * kCtMaxNe * 4), x.pools,
                           (const int8_t*)(aq + d->r0 * d->n_embd),
                           (const float*)(as + d->r0 * n_as * 4), (int)d->rows, (int)d->n_embd,
                           (int)n_as, (int)d->top_k, x.cap, x.check, x.box, x.ctl, d->layer,
                           (int)d->wq[0], (int)d->wq[1], (int)d->wmax, (void*)cur_stream()))
        return RAD_E_DEVICE;
    return 1;
}

int Ctx::ct_merge(rad_buf edn, int64_t n_embd) {
    if (!ct_) return RAD_OK;
    CtState& x = *ct_;
    uint16_t* y = (uint16_t*)buf_ptr(edn);
    if (!y) return RAD_E_INVAL;
    if (rad_ct_merge_launch(x.ctl, x.done, x.plane, y, (int)n_embd, x.check, x.hst, x.box, x.fb,
                            x.limit, x.max_timeouts, (void*)cur_stream()))
        return RAD_E_DEVICE;
    return RAD_OK;
}

void Ctx::ct_kick() {
    CtState& x = *ct_;
    x.eng_idle.store(0);
    x.kick.fetch_add(1);
    if (x.t0_sleeping.load()) futex_wake_all(&x.kick);
}

void Ctx::ct_idle() {
    if (!ct_) return;
    CtState& x = *ct_;
    if (!x.eng_idle.load()) {
        x.idle_since_ns.store(rad_mono_ns());
        x.eng_idle.store(1);
    }
}

/* One rank switching its tail off switches every rank off, so all cards stay on the same path.
 * The rank whose merge hit the limit sets this; every other rank's ct_poll sees it and writes its own
 * sticky dead word in stream order, so its next ct_post leaves all experts on the card. */
static std::atomic<int> g_ct_any_dead{0};

/* After a step's collect: one WARN per merge that ran past the watchdog (the card recomputed its
 * jobs, the output is correct), one ERR when the tail switched itself off. */
void Ctx::ct_poll() {
    if (!ct_) return;
    CtState& x = *ct_;
    /* A step was just collected, so the one issued behind it is starting on the card: keep the
     * mailbox watched (a kick at issue alone can be older than idle_ns when the step ahead of it
     * ran long, e.g. a prefill chunk). */
    ct_kick();
    const unsigned long long t = __atomic_load_n(&x.hst->timeouts, __ATOMIC_ACQUIRE);
    if (t != x.told_timeouts) {
        RAD_WARN("rank %d: cpu tail: the merge at layer %d waited %.0f ms for the CPU workers (watchdog "
                 "%llu ms); the card recomputed its %u CPU experts, the step's output is unaffected "
                 "(event %llu of %d before the tail switches off%s)",
                 rank_, x.hst->err_layer, (double)x.hst->wait_ticks / 1e5, x.limit / 100000ull,
                 x.hst->fallback_jobs, t, x.max_timeouts,
                 t - x.told_timeouts > 1 ? fmt("; %llu events since the last step",
                                               t - x.told_timeouts).c_str() : "");
        x.told_timeouts = t;
    }
    if (!x.dead_told && __atomic_load_n(&x.hst->dead, __ATOMIC_ACQUIRE)) {
        x.dead_told = true;
        RAD_ERR("rank %d: cpu tail: %llu merge timeouts; the tail is off for the rest of the process "
                "(pure GPU path, requests unaffected)", rank_, t);
        g_ct_any_dead.store(1, std::memory_order_release);
    }
    if (!x.dead_told && g_ct_any_dead.load(std::memory_order_acquire)) {
        x.dead_told = true;
        if (rad_memset_async(&x.ctl->dead, 1, sizeof(uint32_t), stream_) < 0)
            RAD_ERR("rank %d: cpu tail: could not switch this rank off with the other (memset failed)", rank_);
        else
            RAD_ERR("rank %d: cpu tail: another rank switched its tail off; this rank is off too for the rest "
                    "of the process (pure GPU path, requests unaffected)", rank_);
    }
}

}  /* namespace rad */
