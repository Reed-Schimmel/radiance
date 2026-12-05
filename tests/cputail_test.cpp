/* cputail_test.cpp -- the CPU tail's worker pool (core/runtime/cputail.cpp) on the host: mailboxes
 * laid out as the post kernel writes them, answered by the real workers, every tail row against a
 * scalar reference of the arithmetic (gate_up per 128-block, bf16, silu x up, bf16, FWHT128, int8 a
 * 128-block, down, bf16). The pool sums its blocks in another order, so a bf16 rounding or an int8
 * code can differ at a tie: the rows agree to a relative L2 bound, not bit for bit. */
#include "rad_test.h"
#include "rad_internal.h"
#include "rad_plugin.h"
#include "../core/runtime/cputail_state.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <linux/futex.h>
#include <memory>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace rad;

namespace {

uint64_t g_seed = 0x2545F4914F6CDD1Dull;
uint32_t rnd() {
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_seed >> 33);
}
int8_t code() { return (int8_t)((int)(rnd() % 255u) - 127); }
float bfr(float f) { return rad_bf16_to_f32(rad_f32_to_bf16(f)); }

bool have_vnni() {
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vnni");
}

/* One expert's slice on a rank: gate_up [2 * fc, E] and down [E, fc], int8 codes with a bf16
 * scale per row and 128 of K. */
struct Expert {
    int64_t fc = 0, E = 0;
    std::vector<int8_t>   gu, dn;
    std::vector<uint16_t> gus, dns;
};
Expert make_expert(int64_t fc, int64_t E) {
    Expert x;
    x.fc = fc; x.E = E;
    x.gu.resize((size_t)(2 * fc * E));
    x.dn.resize((size_t)(E * fc));
    x.gus.resize((size_t)(2 * fc * (E / 128)));
    x.dns.resize((size_t)(E * (fc / 128)));
    for (auto& c : x.gu) c = code();
    for (auto& c : x.dn) c = code();
    for (auto& s : x.gus) s = rad_f32_to_bf16(0.0005f + 0.001f * (float)(rnd() % 1000u) / 1000.0f);
    for (auto& s : x.dns) s = rad_f32_to_bf16(0.0005f + 0.001f * (float)(rnd() % 1000u) / 1000.0f);
    return x;
}

/* The tail's arithmetic for one row of activation codes `a` (E int8, scales `as` a group of ag). */
void ref_row(const Expert& x, const int8_t* a, const float* as, int ag, float* out) {
    const int64_t E = x.E, fc = x.fc, nb = E / 128, nbk = fc / 128;
    std::vector<float> g((size_t)(2 * fc));
    for (int64_t n = 0; n < 2 * fc; ++n) {
        float acc = 0.f;
        for (int64_t b = 0; b < nb; ++b) {
            int32_t s = 0;
            for (int i = 0; i < 128; ++i)
                s += (int32_t)a[b * 128 + i] * (int32_t)x.gu[(size_t)(n * E + b * 128 + i)];
            acc += (float)s * (as[b * 128 / ag] * rad_bf16_to_f32(x.gus[(size_t)(n * nb + b)]));
        }
        g[(size_t)n] = bfr(acc);
    }
    std::vector<float> v((size_t)fc);
    for (int64_t i = 0; i < fc; ++i) {
        const float gt = g[(size_t)i], up = g[(size_t)(fc + i)];
        v[(size_t)i] = bfr(gt / (1.0f + std::exp(-gt)) * up);
    }
    std::vector<int8_t> q((size_t)fc);
    std::vector<float>  qs((size_t)nbk);
    for (int64_t b = 0; b < nbk; ++b) {
        float* p = v.data() + b * 128;
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const float l = p[j], r = p[j + h];
                    p[j] = l + r;
                    p[j + h] = l - r;
                }
        float amax = 0.f;
        for (int i = 0; i < 128; ++i) amax = std::max(amax, std::fabs(p[i]));
        const float sc = amax > 0.f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / sc;
        for (int i = 0; i < 128; ++i) {
            const float c = std::min(127.f, std::max(-127.f, p[i] * inv));
            q[(size_t)(b * 128 + i)] = (int8_t)std::nearbyint(c);
        }
        qs[(size_t)b] = sc;
    }
    for (int64_t n = 0; n < E; ++n) {
        float acc = 0.f;
        for (int64_t b = 0; b < nbk; ++b) {
            int32_t s = 0;
            for (int i = 0; i < 128; ++i)
                s += (int32_t)q[(size_t)(b * 128 + i)] * (int32_t)x.dn[(size_t)(n * fc + b * 128 + i)];
            acc += (float)s * (qs[(size_t)b] * rad_bf16_to_f32(x.dns[(size_t)(n * nbk + b)]));
        }
        out[n] = bfr(acc);
    }
}

void futex_wake(std::atomic<uint32_t>* w) {
    syscall(SYS_futex, (uint32_t*)w, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

/* A CtState as Ctx::ct_open lays it out, in ordinary host memory, and its workers. */
struct Pool {
    CtState x;
    std::unique_ptr<CtBox> box{ new CtBox() };
    alignas(64) uint32_t done[16] = {};
    std::vector<uint16_t> plane;
    CtStats st{};

    explicit Pool(int nthr) {
        x.rank = 0;
        x.nthr = nthr;
        x.box = box.get();
        x.done = done;
        plane.assign((size_t)kCtMaxSlots * kCtMaxEmbd, 0xFFFF);
        x.plane = plane.data();
        x.hst = &st;
        x.layers.resize(kCtMaxLayers);
        x.a_abs.assign((size_t)kCtMaxRows * kCtMaxEmbd, 0);
        x.a_neg.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 64), 0);
        x.a_sc.assign((size_t)kCtMaxRows * (kCtMaxEmbd / 128), 0.f);
        x.gbuf.assign((size_t)kCtMaxSlots * 2 * kCtMaxFf, 0.f);
        x.q_abs.assign((size_t)kCtMaxSlots * kCtMaxFf, 0);
        x.q_neg.assign((size_t)kCtMaxSlots * (kCtMaxFf / 64), 0);
        x.q_sc.assign((size_t)kCtMaxSlots * (kCtMaxFf / 128), 0.f);
        x.last_log_ns = rad_mono_ns();
        x.eng_idle.store(0);   /* as after Ctx::ct_kick: thread 0 polls */
    }
    void start() {
        CtState* xs = &x;
        for (int i = 0; i < x.nthr; ++i) x.thr.emplace_back([xs, i] { ct_worker(*xs, i); });
    }
    void stop() {
        x.stop = true;
        x.kick.fetch_add(1);
        futex_wake(&x.kick);
        futex_wake(&x.go);
        for (auto& t : x.thr)
            if (t.joinable()) t.join();
    }
    ~Pool() { stop(); }
    bool wait_done(uint32_t seq, int ms) {
        const auto t0 = std::chrono::steady_clock::now();
        while (__atomic_load_n(done, __ATOMIC_ACQUIRE) != seq)
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(ms)) return false;
        return true;
    }
};

/* One pass: `rows` tokens of top_k slots, the experts in `ex` taking the listed slots, laid out the
 * way the post kernel lays them out (each job's rows consecutive from row0, `slot` by row). */
struct Pass {
    int rows = 0, top_k = 0, a_group = 128;
    std::vector<int8_t> aq;     /* [rows][E] */
    std::vector<float>  as;     /* [rows][E / a_group] */
    struct Job { int ex; int cls; std::vector<int> slots; };
    std::vector<Job> jobs;
};

/* Posts the pass into the box under `seq`, waits for the pool, and checks every tail row. */
void run_pass(Pool& p, const Pass& ps, const std::vector<Expert>& ex, int layer, uint32_t seq,
              double* rel_out) {
    const int64_t E = ex[0].E;
    CtBox* b = p.box.get();
    int row = 0;
    b->n_jobs = (int32_t)ps.jobs.size();
    for (size_t j = 0; j < ps.jobs.size(); ++j) {
        const Pass::Job& jb = ps.jobs[j];
        const Expert& e = ex[(size_t)jb.ex];
        CtJob& o = b->jobs[j];
        o.gu = (uint64_t)(uintptr_t)e.gu.data();
        o.gus = (uint64_t)(uintptr_t)e.gus.data();
        o.dn = (uint64_t)(uintptr_t)e.dn.data();
        o.dns = (uint64_t)(uintptr_t)e.dns.data();
        o.cls = jb.cls; o.row0 = row; o.n = (int32_t)jb.slots.size(); o.pad = 0;
        for (int s : jb.slots) b->slot[row++] = s;
    }
    b->rows = ps.rows; b->top_k = ps.top_k; b->layer = layer;
    b->n_embd = (int32_t)E; b->a_group = ps.a_group; b->check = 0;
    std::memcpy(b->aq, ps.aq.data(), ps.aq.size());
    std::memcpy(b->as, ps.as.data(), ps.as.size() * sizeof(float));
    std::fill(p.plane.begin(), p.plane.end(), (uint16_t)0xFFFF);
    __atomic_store_n(&b->seq, seq, __ATOMIC_RELEASE);
    REQUIRE(p.wait_done(seq, 5000));

    const int nas = (int)(E / ps.a_group);
    double d2 = 0, r2 = 0;
    std::vector<float> want((size_t)E);
    row = 0;
    for (const Pass::Job& jb : ps.jobs)
        for (int s : jb.slots) {
            const int t = s / ps.top_k;
            ref_row(ex[(size_t)jb.ex], ps.aq.data() + (size_t)t * E, ps.as.data() + (size_t)t * nas,
                    ps.a_group, want.data());
            for (int64_t n = 0; n < E; ++n) {
                const double g = rad_bf16_to_f32(p.plane[(size_t)(row * E + n)]), w = want[(size_t)n];
                d2 += (g - w) * (g - w);
                r2 += w * w;
            }
            ++row;
        }
    /* Rows past the tail's are not written. */
    for (size_t i = (size_t)(row * E); i < (size_t)((row + 1) * E); ++i)
        CHECK_EQ(p.plane[i], (uint16_t)0xFFFF);
    *rel_out = r2 > 0 ? std::sqrt(d2 / r2) : 0.0;
}

Pass make_pass(int rows, int top_k, int64_t E, int a_group, int n_ex) {
    Pass ps;
    ps.rows = rows; ps.top_k = top_k; ps.a_group = a_group;
    ps.aq.resize((size_t)(rows * E));
    for (auto& c : ps.aq) c = code();
    ps.as.resize((size_t)(rows * (E / a_group)));
    for (auto& s : ps.as) s = 0.005f + 0.01f * (float)(rnd() % 1000u) / 1000.0f;
    /* Slot (t, j) to expert (t * 7 + j * 3) % n_ex, every expert that gets a slot one job. */
    std::vector<std::vector<int>> by((size_t)n_ex);
    for (int t = 0; t < rows; ++t)
        for (int j = 0; j < top_k; ++j) by[(size_t)((t * 7 + j * 3) % n_ex)].push_back(t * top_k + j);
    for (int e = 0; e < n_ex; ++e)
        if (!by[(size_t)e].empty()) ps.jobs.push_back({ e, e & 1, by[(size_t)e] });
    return ps;
}

}  // namespace

TEST(the_pool_answers_every_mailbox_with_the_tails_rows) {
    if (!have_vnni()) SKIP("the host has no AVX-512 VNNI");
    /* Two parity classes of different widths (128 and 256 of an expert on this rank), 256 wide,
     * activation scales a group of 128 and of 256, from one token to the 16-token bound. */
    const int64_t E = 256;
    std::vector<Expert> ex;
    for (int e = 0; e < 6; ++e) ex.push_back(make_expert(e & 1 ? 256 : 128, E));
    Pool p(3);
    const int layer = 5;
    p.x.layers[(size_t)layer].wq[0] = 128;
    p.x.layers[(size_t)layer].wq[1] = 256;
    p.x.layers[(size_t)layer].wmax = 256;
    p.start();
    uint32_t seq = 0;
    struct Case { int rows, top_k, a_group; };
    for (const Case cs : { Case{ 1, 4, 128 }, Case{ 4, 4, 256 }, Case{ 16, 2, 128 },
                           Case{ 3, 6, 128 } }) {
        const Pass ps = make_pass(cs.rows, cs.top_k, E, cs.a_group, (int)ex.size());
        double rel = 1;
        run_pass(p, ps, ex, layer, ++seq, &rel);
        std::printf("  %d token(s) x top-%d, a_group %d: %zu jobs, rel l2 %.3e\n", cs.rows, cs.top_k,
                    cs.a_group, ps.jobs.size(), rel);
        CHECK(rel < 1e-2);
    }
    p.stop();   /* joined: thread 0's counters are settled */
    CHECK_EQ(p.x.n_layers, (uint64_t)seq);
}

TEST(an_idle_pool_sleeps_and_a_kick_wakes_it) {
    if (!have_vnni()) SKIP("the host has no AVX-512 VNNI");
    const int64_t E = 128;
    std::vector<Expert> ex = { make_expert(128, E), make_expert(128, E) };
    Pool p(2);
    p.x.idle_ns = 2000000ull;   /* 2 ms */
    const int layer = 0;
    p.x.layers[0].wq[0] = p.x.layers[0].wq[1] = p.x.layers[0].wmax = 128;
    p.start();
    const Pass ps = make_pass(2, 2, E, 128, 2);
    double rel = 1;
    run_pass(p, ps, ex, layer, 1, &rel);
    CHECK(rel < 1e-2);
    /* The step loop's idle branch (Ctx::ct_idle): thread 0 blocks on its futex. */
    p.x.idle_since_ns.store(0);
    p.x.eng_idle.store(1);
    const auto t0 = std::chrono::steady_clock::now();
    while (!p.x.t0_sleeping.load() &&
           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(3))
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    REQUIRE(p.x.t0_sleeping.load() == 1);
    /* A step is issued (Ctx::ct_kick), then its mailbox. */
    p.x.eng_idle.store(0);
    p.x.kick.fetch_add(1);
    futex_wake(&p.x.kick);
    const auto t1 = std::chrono::steady_clock::now();
    run_pass(p, ps, ex, layer, 2, &rel);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    p.stop();   /* joined: thread 0's counters are settled */
    std::printf("  woke and answered in %.2f ms after %llu sleep(s)\n", ms,
                (unsigned long long)p.x.t0_sleeps);
    CHECK(rel < 1e-2);
    CHECK(p.x.t0_sleeps >= 1);
    CHECK(ms < 500.0);
}

RAD_TEST_MAIN()
