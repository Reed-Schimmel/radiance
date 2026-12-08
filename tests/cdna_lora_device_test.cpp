/* cdna_lora_device_test.cpp -- libcdna's runtime-LoRA rows on a gfx908 card.
 *
 *   cdna_lora_device_test libcdna.so libref.so
 *
 * rad-kbench never reaches lora_shrink / lora_expand / lora_expand_mm (no recorded fixture carries
 * them), so this is their check. Two parts, both seeded, no data files:
 *
 *   1. tests/r4d_emu/lora_cases.h's matrix -- the one lora_ops_test holds libref and libavx to and
 *      r4d_emu holds libr4d to: M in {1, 3, 17, 64, 130}, R in {16, 32, 48}, K and N in {64, 256,
 *      1000}, bf16 / E4M3 activations with a 128-column scale stream (and f16, f32, E5M2, i8 once),
 *      bf16 / f32 / f16 y, column-slice strides, slots mixing -1, -5, 0..3 and S. Shrink is held to
 *      the double-precision sums within the f32 accumulation bound, expand to libref's bytes, and
 *      both to the base-row contract by bytes (a sentinel NaN left in t, y left as it was, -0
 *      included). The bf16 cases with K a multiple of 32 run libcdna's MFMA shrink, the rest its
 *      scalar kernel.
 *   2. lora_expand_mm (the generators' expand, t rounded to bf16, the sum in any order), which the
 *      matrix's tolerance does not describe: against double sums of bf16(t) * B within one rounding
 *      of y plus the accumulation bound, base rows by bytes. N 3072 runs the MFMA tile at every R
 *      (8 to 64: a rank that ends inside a 32-wide chunk, its t and B rows packed at R so a read
 *      past R would take the next row's values), the other shapes the scalar kernel.
 *
 * Every operand is copied to the card before the launch and the output copied back, so the
 * matrix's host-side checks run unchanged. Exit 77 (skipped) without a gfx908 card; with other
 * cards visible too, the test re-runs itself pinned to the gfx908 one (ROCR_VISIBLE_DEVICES).
 */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "r4d_emu/lora_cases.h"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <unistd.h>
#include <random>
#include <string>
#include <vector>

namespace {

struct Lib {
    lora_cases::LaunchFn shrink = nullptr, expand = nullptr, expand_mm = nullptr;
};

Lib open_lib(const char* path) {
    Lib L;
    void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); return L; }
    auto open = (int (*)(void))dlsym(h, "rad_plugin_open");
    if (open && open() < 0) { std::fprintf(stderr, "%s: rad_plugin_open refused\n", path); return L; }
    auto cnt = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    if (!cnt || !at) return L;
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* k = at(i);
        if (!k || !k->op) continue;
        if (!std::strcmp(k->op, "lora_shrink")) L.shrink = k->launch;
        if (!std::strcmp(k->op, "lora_expand")) L.expand = k->launch;
        if (!std::strcmp(k->op, "lora_expand_mm")) L.expand_mm = k->launch;
    }
    return L;
}

lora_cases::LaunchFn g_shrink, g_expand, g_expand_mm;
int g_device_errors = 0;

size_t extent_bytes(const RadTensor& t) {
    int64_t last = 0;
    for (uint32_t d = 0; d < t.rank; ++d) last += (t.shape[d] - 1) * t.stride[d];
    return (size_t)(last + 1) * lora_cases::esize(t.dtype);
}

/* Every present operand to the card, the launch, operand `out` back. */
int on_device(lora_cases::LaunchFn fn, const RadArgs* a, int out) {
    RadArgs d = *a;
    std::vector<RadTensor> t(a->t, a->t + a->n_t);
    std::vector<void*> dev((size_t)a->n_t, nullptr);
    int rc = RAD_OK;
    for (int i = 0; i < a->n_t && rc == RAD_OK; ++i) {
        if (!t[(size_t)i].data) continue;
        const size_t nb = extent_bytes(t[(size_t)i]);
        if (hipMalloc(&dev[(size_t)i], nb) != hipSuccess ||
            hipMemcpy(dev[(size_t)i], t[(size_t)i].data, nb, hipMemcpyHostToDevice) != hipSuccess)
            rc = RAD_E_DEVICE;
        t[(size_t)i].data = dev[(size_t)i];
    }
    if (rc == RAD_OK) {
        d.t = t.data();
        rc = fn(&d, nullptr);
        if (hipDeviceSynchronize() != hipSuccess) rc = RAD_E_DEVICE;
        if (rc == RAD_OK &&
            hipMemcpy(a->t[out].data, dev[(size_t)out], extent_bytes(a->t[out]),
                      hipMemcpyDeviceToHost) != hipSuccess)
            rc = RAD_E_DEVICE;
    }
    for (void* p : dev)
        if (p) (void)hipFree(p);
    if (rc == RAD_E_DEVICE) ++g_device_errors;
    return rc;
}
int dev_shrink(const RadArgs* a, RadStream) { return on_device(g_shrink, a, 4); }
int dev_expand(const RadArgs* a, RadStream) { return on_device(g_expand, a, 4); }
int dev_expand_mm(const RadArgs* a, RadStream) { return on_device(g_expand_mm, a, 4); }

/* Part 2: lora_expand_mm against double sums of bf16(t) * B. Returns the failing cases. */
int expand_mm_cases(double* worst_out) {
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int cases = 0, bad = 0;
    double worst_all = 0;
    const uint32_t ydts[] = { RAD_BF16, RAD_F32, RAD_F16 };
    const int Ms[] = { 1, 7, 130, 300 }, Ns[] = { 64, 1000, 3072 }, Rs[] = { 8, 16, 24, 32, 48, 64 };
    for (int M : Ms) for (int N : Ns) for (int R : Rs) for (uint32_t ydt : ydts) {
        const int S = lora_cases::kS;
        std::vector<float> tv((size_t)M * R), sc((size_t)S * N);
        std::vector<uint16_t> lb((size_t)S * N * R);
        std::vector<int32_t> slot((size_t)M);
        for (auto& x : tv) x = nd(rng);
        for (auto& x : sc) x = 0.5f + 0.1f * nd(rng);
        for (auto& x : lb) x = rad_f32_to_bf16(0.05f * nd(rng));
        for (int m = 0; m < M; ++m) slot[(size_t)m] = lora_cases::slot_of(m, 3);
        const size_t es = lora_cases::esize(ydt);
        std::vector<uint8_t> y0((size_t)M * N * es);
        for (size_t i = 0; i < (size_t)M * N; ++i)
            lora_cases::put(ydt, y0.data(), i, i % 5 ? nd(rng) : -0.0f);
        std::vector<uint8_t> yd = y0;
        RadTensor t[5];
        t[0] = lora_cases::mk(tv.data(), RAD_F32, { M, R }, { R, 1 });
        t[1] = lora_cases::mk(slot.data(), RAD_I32, { M }, { 1 });
        t[2] = lora_cases::mk(lb.data(), RAD_BF16, { S, N, R }, { (int64_t)N * R, R, 1 });
        t[3] = lora_cases::mk(sc.data(), RAD_F32, { S, N }, { N, 1 });
        t[4] = lora_cases::mk(yd.data(), ydt, { M, N }, { N, 1 });
        const char* dn = ydt == RAD_BF16 ? "bf16" : ydt == RAD_F32 ? "f32" : "f16";
        lora_cases::Params P;
        P.i("M", M); P.i("N", N); P.i("R", R); P.i("S", S); P.s("dtype", dn);
        RadArgs a{};
        a.t = t; a.n_t = 5; a.p = P.p.data(); a.n_p = (int)P.p.size(); a.world_size = 1;
        const int rc = dev_expand_mm(&a, nullptr);
        ++cases;
        size_t nbad = 0;
        double worst = 0;
        /* y's own rounding (relative, and below f16's normal range its fixed 2^-24 spacing) plus
         * the f32 accumulation over R terms */
        const double ulp = ydt == RAD_F32 ? 6e-8 : ydt == RAD_BF16 ? 3.91e-3 : 4.9e-4;
        const double sub = ydt == RAD_F16 ? 5.97e-8 : 0.0;
        for (int m = 0; m < M && rc == RAD_OK; ++m) {
            const int sl = slot[(size_t)m];
            for (int n = 0; n < N; ++n) {
                const size_t i = (size_t)m * N + n;
                if (lora_cases::base(sl)) {
                    if (std::memcmp(y0.data() + i * es, yd.data() + i * es, es)) ++nbad;
                    continue;
                }
                double acc = 0, mag = 0;
                for (int j = 0; j < R; ++j) {
                    const double tb = rad_bf16_to_f32(rad_f32_to_bf16(tv[(size_t)m * R + j]));
                    const double b = rad_bf16_to_f32(lb[((size_t)sl * N + n) * R + j]);
                    acc += tb * b;
                    mag += std::fabs(tb * b);
                }
                const double scv = sc[(size_t)sl * N + n];
                const double want = lora_cases::get(ydt, y0.data(), i) + scv * acc;
                const double got = lora_cases::get(ydt, yd.data(), i);
                const double tol = ulp * std::fabs(want) + sub + (R + 2) * 6e-8 * std::fabs(scv) * mag + 1e-30;
                const double r = std::fabs(got - want) / tol;
                worst = std::max(worst, r);
                if (!(r <= 1.0)) ++nbad;
            }
        }
        if (rc != RAD_OK || nbad) {
            ++bad;
            std::printf("  FAIL lora_expand_mm M %d N %d R %d %s: rc %d, %zu element(s) out\n", M, N, R,
                        dn, rc, nbad);
        }
        worst_all = std::max(worst_all, worst);
    }
    std::printf("  lora_expand_mm: %d cases, %d failing; worst |err|/tol %.3f\n", cases, bad, worst_all);
    *worst_out = worst_all;
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s libcdna.so libref.so\n", argv[0]);
        return 2;
    }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev < 1) {
        std::printf("no card visible: skipped\n");
        return 77;
    }
    int dev = -1;
    for (int i = 0; i < ndev && dev < 0; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) == hipSuccess && !std::strncmp(prop.gcnArchName, "gfx908", 6))
            dev = i;
    }
    if (dev < 0) {
        std::printf("no gfx908 card among the %d visible: skipped\n", ndev);
        return 77;
    }
    /* libcdna carries gfx908 code only, and launching it in a process that also sees another card
     * fails inside the runtime, as the server needs ROCR_VISIBLE_DEVICES for a mixed machine. So
     * with other cards visible the test runs itself again with only the gfx908 one, once. */
    if (ndev > 1 && !std::getenv("RAD_CDNA_TEST_PINNED")) {
        const std::string vis = std::to_string(dev);
        setenv("ROCR_VISIBLE_DEVICES", vis.c_str(), 1);
        setenv("RAD_CDNA_TEST_PINNED", "1", 1);
        std::fflush(stdout);
        execv("/proc/self/exe", argv);
        std::fprintf(stderr, "re-exec with ROCR_VISIBLE_DEVICES=%s failed\n", vis.c_str());
        return 1;
    }
    if (hipSetDevice(dev) != hipSuccess) { std::fprintf(stderr, "hipSetDevice(%d) failed\n", dev); return 1; }

    const Lib cd = open_lib(argv[1]), ref = open_lib(argv[2]);
    if (!cd.shrink || !cd.expand || !cd.expand_mm) {
        std::fprintf(stderr, "%s: a lora row is missing\n", argv[1]);
        return 1;
    }
    if (!ref.shrink || !ref.expand) {
        std::fprintf(stderr, "%s: libref's lora rows are missing\n", argv[2]);
        return 1;
    }
    g_shrink = cd.shrink;
    g_expand = cd.expand;
    g_expand_mm = cd.expand_mm;

    int fails = 0;
    {
        /* libref first, so libcdna's lora_expand is compared with its bytes (ref_bytes). */
        std::vector<lora_cases::Impl> impls = {
            { "libref", ref.shrink, ref.expand, false, nullptr },
            { "libcdna", dev_shrink, dev_expand, true, nullptr },
        };
        lora_cases::Tally T;
        lora_cases::run_matrix(T, impls, 11);
        std::printf("  lora_shrink + lora_expand: %d implementation-cases, %d failure(s); worst "
                    "|err|/tol shrink %.3f, expand %.3f\n",
                    T.cases, T.fails, T.worst_shrink, T.worst_expand);
        if (T.cases <= 0) ++fails;
        fails += T.fails;
    }
    double worst = 0;
    fails += expand_mm_cases(&worst);
    if (g_device_errors) std::printf("  %d device call(s) failed\n", g_device_errors);
    std::printf(fails || g_device_errors ? "FAIL\n" : "ok\n");
    return fails || g_device_errors ? 1 : 0;
}
