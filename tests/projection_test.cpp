/* projection_test.cpp -- the per-request switch that feeds the control vector.
 *
 * Two halves, both host-side:
 *
 *   1. the derivation (core/sched/derive.cpp, `projection_on_rows`) that turns the step's requests
 *      into the int32 row mask the projection op reads. Getting this wrong is silent in both
 *      directions: a mask that is never set serves the stock model to a client that asked for the
 *      vector, and one that is always set applies it to every request, including those that
 *      explicitly turned it off. Mixed steps are the case that matters (two conversations in one
 *      step, one projected), and that is what these cases build.
 *
 *   2. the reference operation's arithmetic (libref/ref_hc.cpp, `hc_project`), called through the
 *      plugin the way the engine calls it, checked against the operation the vector's package
 *      documents: h -= scale * (h . v) v per hyper-connection stream, and an untouched row where
 *      the mask is 0.
 *
 * The kernel parity check (libavx against libref) is libavx/avx_cases.cpp, fed to rad-avx-check;
 * libr4d's device kernel has no in-tree parity case yet (the rad-kbench fixture is still missing).
 * This file pins the meaning.
 */
#include "rad_test.h"

#include "rad_core.h"
#include "cvec.h"
#include "sched/derive.h"

#include "../arch/common/rad_arch.h"
#include "plugin_loader.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

/* A step of `n_seq` sequences of `tokens_each` tokens, each with its own request, and the two
 * arrays a derivation reads. */
struct Step {
    std::vector<rad::Request>  reqs;
    std::vector<rad::StepEntry> entries;
    std::vector<int32_t>       cu;
    rad::StepPlan              plan;

    Step(int n_seq, int tokens_each) {
        reqs.resize((size_t) n_seq);
        entries.resize((size_t) n_seq);
        cu.push_back(0);
        for (int i = 0; i < n_seq; ++i) {
            entries[(size_t) i].req = &reqs[(size_t) i];
            entries[(size_t) i].n_tokens = tokens_each;
            cu.push_back(cu.back() + tokens_each);
        }
        plan.e = entries;
        plan.n_tok = cu.back();
    }
};

int run_derive(const Step& s, int32_t* out, int64_t cap, int64_t* n_out) {
    const int idx = rad::derive_index("projection_on_rows");
    if (idx < 0) return -999;
    rad::DeriveInput in;
    in.plan = &s.plan;
    in.cu_seqlens = s.cu.data();
    in.n_tok = s.plan.n_tok;
    in.n_seq = (int64_t) s.plan.e.size();
    return rad::derive_row(idx)->fn(in, out, cap, n_out);
}

/* libref's kernel table, dlopen'd from the build's radiance home (ctest sets RADIANCE_HOME), the
 * same way ref_test reaches it. */
const RadKernelInfo* libref_kernel(const char* op) {
    static KernelPlugin plug;
    if (!plug.handle) {
        const std::string home = ::home();
        for (const std::string& p : { home + "/kernels/libref.so",
                                      std::string("build/radiance_home/kernels/libref.so"),
                                      std::string("./libref.so") }) {
            if (plug.open(p.c_str(), false)) break;
        }
        if (!plug.handle) return nullptr;
    }
    return plug.find_if([op](const RadKernelInfo* k) {
        return k->op && std::strcmp(k->op, op) == 0;
    });
}

/* A kernel row of a host library, by the library's file name; null when it was not built. */
const RadKernelInfo* host_kernel(const char* lib, const char* op) {
    static std::map<std::string, std::unique_ptr<KernelPlugin>> cache;
    auto& entry = cache[lib];
    if (!entry) {
        auto p = std::make_unique<KernelPlugin>();
        if (p->open((::home() + "/kernels/" + lib).c_str(), false)) entry = std::move(p);
    }
    if (!entry) return nullptr;
    return entry->find_if([op](const RadKernelInfo* k) {
        return k->op && std::strcmp(k->op, op) == 0;
    });
}

/* One hc_project launch as an arch issues it: `v` is one layer's direction in the table, the
 * block's start plus layer * n. */
int launch_project(const RadKernelInfo* k, std::vector<float>& h, const float* v,
                   const std::vector<int32_t>& on, int64_t n, int64_t hc, double scale,
                   int64_t v_stride = 1) {
    const int64_t rows = (int64_t) on.size();
    RadTensor t[3]{};
    t[0].data = h.data(); t[0].dtype = RAD_F32; t[0].rank = 2;
    t[0].shape[0] = rows; t[0].shape[1] = hc * n;
    t[0].stride[0] = hc * n; t[0].stride[1] = 1;
    t[1].data = const_cast<float*>(v); t[1].dtype = RAD_F32; t[1].rank = 1;
    t[1].shape[0] = n; t[1].stride[0] = v_stride;
    t[2].data = const_cast<int32_t*>(on.data()); t[2].dtype = RAD_I32; t[2].rank = 1;
    t[2].shape[0] = rows; t[2].stride[0] = 1;
    const RadParam ps[] = {
        RAD_RANGE("M", 1, rows), RAD_INT("n", n), RAD_INT("hc", hc),
        RAD_F64("scale", scale), RAD_STR("dtype", "f32"),
    };
    RadArgs a{};
    a.t = t; a.n_t = 3;
    a.p = ps; a.n_p = (int)(sizeof(ps) / sizeof(ps[0]));
    return k->launch(&a, nullptr);
}

std::vector<float> some_values(size_t count, double seed) {
    std::vector<float> x(count);
    for (size_t i = 0; i < count; ++i)
        x[i] = (float) (0.3 * std::sin(seed + 0.37 * (double) i) + 0.01);
    return x;
}

void normalise(float* v, int64_t n) {
    double ss = 0.0;
    for (int64_t i = 0; i < n; ++i) ss += (double) v[i] * v[i];
    for (int64_t i = 0; i < n; ++i) v[i] = (float) (v[i] / std::sqrt(ss));
}

/* A batch of unprojected, first-slot and last-slot rows over a table of N blocks, at every layer
 * up to the table's last, against f64. The elements past the table are NaN: an offset applied
 * twice or to the wrong block reaches them or another slot's direction. `rows * hc * n` is over
 * libavx's parallel threshold, where a direction shared between threads would show. */
void check_slots(const RadKernelInfo* k) {
    const int64_t N = 3, L = 3, n = 64, hc = 2, rows = 600, block = L * n;
    std::vector<float> table = some_values((size_t) (N * block), 1.0);
    for (int64_t s = 0; s < N; ++s)
        for (int64_t l = 0; l < L; ++l) normalise(table.data() + s * block + l * n, n);
    table.resize((size_t) (N * block + block), std::numeric_limits<float>::quiet_NaN());

    std::vector<int32_t> on((size_t) rows);
    for (int64_t r = 0; r < rows; ++r) {
        const int slot = (int) ((r * 7) % (N + 1)) - 1;          /* -1: off */
        on[(size_t) r] = slot < 0 ? 0 : (int32_t) (1 + slot * block);
    }
    for (int64_t l = 0; l < L; ++l) {
        const std::vector<float> before = some_values((size_t) (rows * hc * n), 2.0 + (double) l);
        std::vector<float> h = before;
        CHECK_OK(launch_project(k, h, table.data() + l * n, on, n, hc, 1.0));
        int wrong = 0;
        for (int64_t r = 0; r < rows; ++r)
            for (int64_t c = 0; c < hc; ++c) {
                const size_t at = (size_t) ((r * hc + c) * n);
                if (!on[(size_t) r]) {
                    wrong += std::memcmp(&h[at], &before[at], (size_t) n * sizeof(float)) != 0;
                    continue;
                }
                const float* v = table.data() + (on[(size_t) r] - 1) + l * n;
                double dot = 0.0;
                for (int64_t i = 0; i < n; ++i) dot += (double) before[at + (size_t) i] * v[i];
                for (int64_t i = 0; i < n; ++i) {
                    const double want = (double) before[at + (size_t) i] - dot * (double) v[i];
                    wrong += !(std::fabs((double) h[at + (size_t) i] - want) <= 1e-5);
                }
            }
        CHECK_EQ(wrong, 0);

        /* A first-slot row computes, bit for bit, what a single vector's launch computes. */
        std::vector<float> alone = before;
        const std::vector<float> one(table.begin() + (std::ptrdiff_t) (l * n),
                                     table.begin() + (std::ptrdiff_t) ((l + 1) * n));
        CHECK_OK(launch_project(k, alone, one.data(), std::vector<int32_t>((size_t) rows, 1), n,
                                hc, 1.0));
        for (int64_t r = 0; r < rows; ++r)
            if (on[(size_t) r] == 1)
                CHECK_EQ(std::memcmp(&h[(size_t) (r * hc * n)], &alone[(size_t) (r * hc * n)],
                                     (size_t) (hc * n) * sizeof(float)), 0);
    }
}

}  // namespace

TEST(the_mask_names_each_requests_slot) {
    Step s(3, 2);
    for (rad::Request& r : s.reqs) r.sp.use_control_vector = true;
    s.reqs[0].cvec_offset = 0;
    s.reqs[1].cvec_offset = 3 * 48 * 2560;
    s.reqs[2].cvec_offset = 48 * 2560;
    s.reqs[2].sp.use_control_vector = false;       /* an offset alone projects nothing */
    int32_t mask[6] = {};
    int64_t n = 0;
    CHECK_OK(run_derive(s, mask, 6, &n));
    const int32_t want[6] = { 1, 1, 1 + 3 * 48 * 2560, 1 + 3 * 48 * 2560, 0, 0 };
    for (int i = 0; i < 6; ++i) CHECK_EQ(mask[i], want[i]);
}

TEST(libref_projects_each_row_along_its_own_slot) {
    const RadKernelInfo* k = host_kernel("libref.so", "hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libref.so with an hc_project kernel");
    CHECK(k->capabilities & RAD_KERNEL_CAP_CVEC_ROW_OFFSET);
    check_slots(k);
}

TEST(libavx_projects_each_row_along_its_own_slot) {
    const RadKernelInfo* k = host_kernel("libavx.so", "hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libavx.so with an hc_project kernel");
    CHECK(k->capabilities & RAD_KERNEL_CAP_CVEC_ROW_OFFSET);
    check_slots(k);
}

/* A slot's folded rows at scale 1 against the single vector's unit direction at its scale. */
TEST(a_folded_slot_removes_what_the_single_vector_removes) {
    const RadKernelInfo* k = host_kernel("libref.so", "hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libref.so with an hc_project kernel");
    const int64_t n = 32, L = 3, hc = 2, rows = 4;
    for (const float strength : { 0.5f, 1.0f, 3.0f }) {
        rad::ControlVector cv;
        cv.n_embd = n;
        cv.n_layers = L;
        cv.first = 1;
        cv.last = 2;
        cv.user_scale = strength;
        cv.dir = some_values((size_t) (L * n), 5.0);
        for (int64_t l = 0; l < L; ++l) normalise(cv.dir.data() + l * n, n);
        cv.norms = { 0.0f, 0.8f, 1.7f };
        cv.scales = { 0.0f, 0.8f * strength, 1.7f * strength };
        /* Against a table another vector declared, so the rows carry a quotient. */
        const std::vector<float> base = { 0.0f, 0.3f, 2.5f };
        std::vector<float> folded;
        std::string why;
        CHECK_OK(rad::control_vector_fold(cv, &folded, &why, &base));
        for (int64_t l = 1; l < L; ++l) {
            std::vector<float> single = some_values((size_t) (rows * hc * n), 9.0);
            std::vector<float> slot = single;
            const std::vector<int32_t> on((size_t) rows, 1);
            CHECK_OK(launch_project(k, single, cv.dir.data() + l * n, on, n, hc,
                                    (double) cv.scales[(size_t) l]));
            CHECK_OK(launch_project(k, slot, folded.data() + l * n, on, n, hc,
                                    (double) base[(size_t) l]));
            for (size_t i = 0; i < slot.size(); ++i) CHECK_NEAR(slot[i], single[i], 1e-5);
        }
    }
}

/* The default slot against the single vector it was loaded from, bit for bit: the table declares
 * that vector's scales, so its rows are the unit directions themselves, and a layer outside its
 * range, which the single vector issues no projection for, is left exactly as it was. */
static void check_default_slot_is_the_single_vector(const RadKernelInfo* k) {
    const int64_t n = 96, L = 5, hc = 3, rows = 128;
    rad::ControlVector cv;
    cv.n_embd = n;
    cv.n_layers = L;
    cv.first = 2;
    cv.last = 3;
    cv.user_scale = 0.7f;
    cv.dir = some_values((size_t) (L * n), 5.0);
    for (int64_t l = 0; l < L; ++l) normalise(cv.dir.data() + l * n, n);
    cv.norms = { 0.0f, 1.3f, 0.8137f, 1.7093f, 2.1f };
    cv.scales.assign((size_t) L, 0.0f);
    for (int l = cv.first; l <= cv.last; ++l)
        cv.scales[(size_t) l] = cv.norms[(size_t) l] * cv.user_scale;
    const std::vector<float> base = rad::control_vector_base_scales(cv);
    CHECK_EQ(base[0], 0.0f);
    CHECK_EQ(base[1], 1.0f);
    std::vector<float> folded;
    std::string why;
    CHECK_OK(rad::control_vector_fold(cv, &folded, &why, &base));
    const std::vector<int32_t> on((size_t) rows, 1);
    for (int64_t l = 1; l < L; ++l) {
        std::vector<float> single = some_values((size_t) (rows * hc * n), 9.0 + (double) l);
        std::vector<float> slot = single;
        if (cv.covers(l)) {
            CHECK_EQ(std::memcmp(folded.data() + l * n, cv.dir.data() + l * n,
                                 (size_t) n * sizeof(float)), 0);
            CHECK_OK(launch_project(k, single, cv.dir.data() + l * n, on, n, hc,
                                    (double) cv.scales[(size_t) l]));
        }
        CHECK_OK(launch_project(k, slot, folded.data() + l * n, on, n, hc,
                                (double) base[(size_t) l]));
        CHECK_EQ(std::memcmp(slot.data(), single.data(), slot.size() * sizeof(float)), 0);
    }
}

TEST(libref_runs_the_default_slot_as_the_single_vector) {
    const RadKernelInfo* k = host_kernel("libref.so", "hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libref.so with an hc_project kernel");
    check_default_slot_is_the_single_vector(k);
}

TEST(libavx_runs_the_default_slot_as_the_single_vector) {
    const RadKernelInfo* k = host_kernel("libavx.so", "hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libavx.so with an hc_project kernel");
    check_default_slot_is_the_single_vector(k);
}

/* A direction that is not contiguous is still taken for the switch 1, as before offsets; a row
 * that names another block of it is refused. */
TEST(libavx_takes_a_strided_direction_only_without_an_offset) {
    const RadKernelInfo* k = host_kernel("libavx.so", "hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libavx.so with an hc_project kernel");
    const int64_t n = 32, hc = 2, rows = 3;
    std::vector<float> v = some_values((size_t) n, 4.0);
    normalise(v.data(), n);
    std::vector<float> wide((size_t) (2 * n), std::numeric_limits<float>::quiet_NaN());
    for (int64_t i = 0; i < n; ++i) wide[(size_t) (2 * i)] = v[(size_t) i];
    std::vector<float> h = some_values((size_t) (rows * hc * n), 9.0);
    std::vector<float> strided = h;
    CHECK_OK(launch_project(k, h, v.data(), { 1, 0, 1 }, n, hc, 1.0));
    CHECK_OK(launch_project(k, strided, wide.data(), { 1, 0, 1 }, n, hc, 1.0, 2));
    CHECK_EQ(std::memcmp(h.data(), strided.data(), h.size() * sizeof(float)), 0);
    CHECK_EQ(launch_project(k, strided, wide.data(), { 1, 0, 1 + (int32_t) n }, n, hc, 1.0, 2),
             (int) RAD_E_UNSUPPORTED);
}

TEST(the_mask_follows_each_requests_own_choice) {
    Step s(2, 3);
    s.reqs[0].sp.use_control_vector = true;    /* this conversation asked for the vector */
    s.reqs[1].sp.use_control_vector = false;   /* this one did not */

    int32_t mask[8] = { -1, -1, -1, -1, -1, -1, -1, -1 };
    int64_t n = 0;
    CHECK_OK(run_derive(s, mask, 8, &n));
    CHECK_EQ(n, (int64_t) 6);
    CHECK_EQ(mask[0], 1);
    CHECK_EQ(mask[2], 1);
    /* The second sequence's rows: untouched. A mixed step is what a naive "any request in the
     * step asked for it" would get wrong. */
    CHECK_EQ(mask[3], 0);
    CHECK_EQ(mask[5], 0);
}

TEST(the_mask_is_all_zero_when_no_request_asked) {
    Step s(3, 2);
    int32_t mask[8] = { 9, 9, 9, 9, 9, 9, 9, 9 };
    int64_t n = 0;
    CHECK_OK(run_derive(s, mask, 8, &n));
    CHECK_EQ(n, (int64_t) 6);
    for (int i = 0; i < 6; ++i) CHECK_EQ(mask[i], 0);
}

TEST(the_derivation_refuses_a_buffer_too_small) {
    Step s(2, 4);
    int32_t mask[4] = {};
    int64_t n = 0;
    CHECK(run_derive(s, mask, 4, &n) < 0);   /* 8 rows in 4 slots */
}

TEST(the_reference_projection_removes_the_direction_per_stream) {
    /* Directly the operation the package's README states, on a synthetic stream: after one
     * application every stream's component along v is (1 - scale) times what it was, and with a
     * unit direction at the stored scale 1 it is exactly zero, i.e. h -= (h.v) v. Run at two
     * widths: a gated stream (hc 2) and a single plain one (hc 1 -- inkling2's bf16 residual,
     * where the stream loop is one pass). */
    const int64_t n = 8, rows = 2;
    for (const int64_t hc : { (int64_t) 2, (int64_t) 1 }) {
    std::vector<float> h((size_t) (rows * hc * n));
    std::vector<float> v((size_t) n);
    std::vector<int32_t> on{ 1, 0 };
    for (int64_t i = 0; i < n; ++i) v[(size_t) i] = (i % 2) ? 0.6f : 0.8f;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t c = 0; c < hc; ++c)
            for (int64_t i = 0; i < n; ++i)
                h[(size_t) ((r * hc + c) * n + i)] = (float) (0.1 * (r + 1) + 0.05 * (double) c +
                                                             0.01 * (double) i);

    /* The expected result, computed here independently of the kernel. */
    std::vector<float> want = h;
    for (int64_t c = 0; c < hc; ++c) {
        double dot = 0.0;
        for (int64_t i = 0; i < n; ++i) dot += (double) h[(size_t) ((0 * hc + c) * n + i)] * v[(size_t) i];
        for (int64_t i = 0; i < n; ++i)
            want[(size_t) ((0 * hc + c) * n + i)] =
                (float) ((double) h[(size_t) ((0 * hc + c) * n + i)] - dot * (double) v[(size_t) i]);
    }

    /* Call libref's own launch, the way the engine does: through the plugin's kernel table. */
    const RadKernelInfo* k = libref_kernel("hc_project");
    if (!k || !k->launch) {
        ARTIFACT_MISSING("libref.so with an hc_project kernel");
    }

    RadTensor t[3]{};
    t[0].data = h.data(); t[0].dtype = RAD_F32; t[0].rank = 2;
    t[0].shape[0] = rows; t[0].shape[1] = hc * n;
    t[0].stride[0] = hc * n; t[0].stride[1] = 1;
    t[1].data = v.data(); t[1].dtype = RAD_F32; t[1].rank = 1;
    t[1].shape[0] = n; t[1].stride[0] = 1;
    t[2].data = on.data(); t[2].dtype = RAD_I32; t[2].rank = 1;
    t[2].shape[0] = rows; t[2].stride[0] = 1;

    const RadParam ps[] = {
        RAD_RANGE("M", 1, (int64_t) rows),
        RAD_INT("n", n),
        RAD_INT("hc", hc),
        RAD_F64("scale", 1.0),
        RAD_STR("dtype", "f32"),
    };
    RadArgs a{};
    a.t = t; a.n_t = 3;
    a.p = ps; a.n_p = (int)(sizeof(ps) / sizeof(ps[0]));

    const int rc = k->launch(&a, nullptr);
    CHECK_OK(rc);

    for (size_t i = 0; i < h.size(); ++i) CHECK_NEAR(h[i], want[i], 1e-5);

    /* The row with a zero mask is untouched, bit for bit: that is what makes an unprojected
     * request identical to a deployment with no vector loaded. */
    for (int64_t c = 0; c < hc; ++c)
        for (int64_t i = 0; i < n; ++i) {
            const size_t k = (size_t) ((1 * hc + c) * n + i);
            CHECK_EQ(std::memcmp(&h[k], &want[k], sizeof(float)), 0);
        }
    }
}

static void check_additive_and_single_stream(const RadKernelInfo* k) {
    CHECK((k->capabilities & RAD_KERNEL_CAP_CVEC_ADD) != 0);
    for (int64_t hc : { (int64_t) 1, (int64_t) 4 }) {
        const int64_t n = 64, N = 3, L = 2, block = L * n, l = 1, rows = 5;
        std::vector<float> table((size_t) (N * block + block),
                                 std::numeric_limits<float>::quiet_NaN());
        for (int64_t s = 0; s < N * L; ++s) {
            std::vector<float> row = some_values((size_t) n, 1.0 + (double) s);
            normalise(row.data(), n);
            std::copy(row.begin(), row.end(), table.begin() + s * n);
        }
        /* Mix off (0), project slot 0 (+1), additive slot 1 (-(1+block)), additive slot 2
         * (-(1+2*block)), project slot 2 (+(1+2*block)) in one launch. */
        const std::vector<int32_t> on{
            0, 1, -(int32_t)(1 + block), -(int32_t)(1 + 2 * block), (int32_t)(1 + 2 * block)
        };
        const double sc = 0.75;
        std::vector<float> h = some_values((size_t) (rows * hc * n), 3.0);
        std::vector<float> want = h;
        for (int64_t r = 0; r < rows; ++r) {
            const int32_t sw = on[(size_t) r];
            if (sw == 0) continue;
            const int64_t off = sw < 0 ? -(int64_t) sw - 1 : (int64_t) sw - 1;
            const float* d = table.data() + l * n + off;
            for (int64_t c = 0; c < hc; ++c) {
                float* hr = want.data() + (r * hc + c) * n;
                if (sw < 0) {
                    for (int64_t i = 0; i < n; ++i) hr[i] = (float) ((double) hr[i] + sc * d[i]);
                } else {
                    double dot = 0.0;
                    for (int64_t i = 0; i < n; ++i) dot += (double) hr[i] * d[i];
                    for (int64_t i = 0; i < n; ++i)
                        hr[i] = (float) ((double) hr[i] - dot * sc * d[i]);
                }
            }
        }
        CHECK_OK(launch_project(k, h, table.data() + l * n, on, n, hc, sc));
        for (size_t i = 0; i < h.size(); ++i) CHECK_NEAR(h[i], want[i], 1e-5);
        /* Row 0 is off: untouched bit for bit. */
        CHECK_EQ(std::memcmp(h.data(), want.data(), (size_t) (hc * n) * sizeof(float)), 0);
    }
}

TEST(libref_supports_additive_mixed_batch_and_single_stream) {
    const RadKernelInfo* k = libref_kernel("hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libref.so with an hc_project kernel");
    check_additive_and_single_stream(k);
}

TEST(libavx_supports_additive_mixed_batch_and_single_stream) {
    const RadKernelInfo* k = host_kernel("libavx.so", "hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libavx.so with an hc_project kernel");
    check_additive_and_single_stream(k);
}

TEST(the_mask_encodes_additive_requests_as_negative_offsets) {
    Step s(3, 2);
    s.reqs[0].sp.use_control_vector = true;
    s.reqs[0].cvec_offset = 64;
    s.reqs[0].cvec_add = false;
    s.reqs[1].sp.use_control_vector = true;
    s.reqs[1].cvec_offset = 128;
    s.reqs[1].cvec_add = true;
    s.reqs[2].sp.use_control_vector = false;

    int32_t mask[8] = {};
    int64_t n = 0;
    CHECK_OK(run_derive(s, mask, 8, &n));
    CHECK_EQ(n, (int64_t) 6);
    CHECK_EQ(mask[0], 65);
    CHECK_EQ(mask[1], 65);
    CHECK_EQ(mask[2], -129);
    CHECK_EQ(mask[3], -129);
    CHECK_EQ(mask[4], 0);
    CHECK_EQ(mask[5], 0);
}

TEST(the_mask_encodes_two_slot_stack_in_two_rows_and_preserves_single_row_fallback) {
    Step s(3, 2);
    /* Seq 0: stock (off). */
    s.reqs[0].sp.use_control_vector = false;
    /* Seq 1: single-slot project at offset 64. */
    s.reqs[1].sp.use_control_vector = true;
    s.reqs[1].cvec_offset = 64;
    s.reqs[1].cvec_add = false;
    /* Seq 2: two-slot stack: pass 1 project at offset 0, pass 2 add at offset 128. */
    s.reqs[2].sp.use_control_vector = true;
    s.reqs[2].cvec_offset = 0;
    s.reqs[2].cvec_add = false;
    s.reqs[2].cvec_on2 = true;
    s.reqs[2].cvec_offset2 = 128;
    s.reqs[2].cvec_add2 = true;

    int32_t mask[16];
    std::fill_n(mask, 16, 777);
    int64_t n = 0;
    CHECK_EQ(run_derive(s, mask, 6, &n), (int) RAD_E_FULL);
    CHECK_EQ(run_derive(s, mask, 15, &n), (int) RAD_E_FULL);
    CHECK_OK(run_derive(s, mask, 16, &n));
    CHECK_EQ(n, (int64_t) (8 + 6));
    /* Pass 1 (row 0, stride 8): stock, proj@64, proj@0. */
    CHECK_EQ(mask[0], 0);
    CHECK_EQ(mask[1], 0);
    CHECK_EQ(mask[2], 65);
    CHECK_EQ(mask[3], 65);
    CHECK_EQ(mask[4], 1);
    CHECK_EQ(mask[5], 1);
    /* Padding in [n_tok, stride) is zeroed so H2D copies no uninitialised words. */
    CHECK_EQ(mask[6], 0);
    CHECK_EQ(mask[7], 0);
    /* Pass 2 (row 1, at offset 8): stock, 0 (1-slot only), add@128. */
    CHECK_EQ(mask[8], 0);
    CHECK_EQ(mask[9], 0);
    CHECK_EQ(mask[10], 0);
    CHECK_EQ(mask[11], 0);
    CHECK_EQ(mask[12], -129);
    CHECK_EQ(mask[13], -129);

    /* Applying pass 1 then pass 2 on libref matches sequential project -> add per row. */
    const RadKernelInfo* k = libref_kernel("hc_project");
    if (!k || !k->launch) ARTIFACT_MISSING("libref.so with an hc_project kernel");
    const int64_t n_embd = 16, n_layers = 4, block = n_layers * n_embd, l = 2, hc = 1;
    const float sc = 0.5f;
    std::vector<float> table(3 * block, 0.0f);
    for (int slot = 0; slot < 3; ++slot)
        for (int64_t i = 0; i < n_embd; ++i)
            table[(size_t) (slot * block + l * n_embd + i)] =
                0.15f * std::sin((float) (slot * 17 + i * 3 + 1));
    std::vector<float> h(6 * n_embd);
    for (size_t i = 0; i < h.size(); ++i) h[i] = 0.4f * std::cos((float) (i * 5 + 2));
    std::vector<float> want = h;
    std::vector<int32_t> on1(mask, mask + 6);
    std::vector<int32_t> on2(mask + 8, mask + 14);
    for (int pass = 0; pass < 2; ++pass) {
        const auto& on = pass == 0 ? on1 : on2;
        for (int64_t r = 0; r < 6; ++r) {
            if (on[(size_t) r] == 0) continue;
            const bool is_add = on[(size_t) r] < 0;
            const int64_t off = (is_add ? -on[(size_t) r] : on[(size_t) r]) - 1;
            const float* d = table.data() + l * n_embd + off;
            float* hr = want.data() + r * n_embd;
            if (is_add) {
                for (int64_t i = 0; i < n_embd; ++i) hr[i] = (float) ((double) hr[i] + sc * d[i]);
            } else {
                double dot = 0.0;
                for (int64_t i = 0; i < n_embd; ++i) dot += (double) hr[i] * d[i];
                for (int64_t i = 0; i < n_embd; ++i)
                    hr[i] = (float) ((double) hr[i] - dot * sc * d[i]);
            }
        }
    }
    CHECK_OK(launch_project(k, h, table.data() + l * n_embd, on1, n_embd, hc, sc));
    CHECK_OK(launch_project(k, h, table.data() + l * n_embd, on2, n_embd, hc, sc));
    for (size_t i = 0; i < h.size(); ++i) CHECK_NEAR(h[i], want[i], 1e-5);
    /* Stock rows 0..1 are untouched bit for bit. */
    CHECK_EQ(std::memcmp(h.data(), want.data(), (size_t) (2 * n_embd) * sizeof(float)), 0);
}

TEST(tree_speculation_cast_phase_follows_draft_parent_ancestors) {
    /* Verify CAST phase tracking under tree speculation walks e.draft_parent rather than flat
     * 0..k-1: a </think> token on branch 1 (node 1) must transition node 2 (child of node 1) to
     * answer phase 4, while sibling node 3 (child of root 0) stays in think phase 2. */
    Step s(1, 4);
    rad::Request& r = s.reqs[0];
    r.sp.use_control_vector = true;
    r.sp.reasoning.open = 100;
    r.sp.reasoning.close = 101;
    r.sp.reasoning.starts_open = true;
    r.prompt = { 1, 2, 3, 4 };
    r.output = { 10 };

    const int32_t draft[3] = { 101, 20, 30 };       /* node 1=</think>, node 2=ans, node 3=think */
    const int32_t parents[3] = { 0, 1, 0 };         /* 0 -> 1 -> 2, and 0 -> 3 */
    s.plan.e[0].is_prefill = false;
    s.plan.e[0].dev = false;
    s.plan.e[0].ctx_len = 4;                        /* prompt_len */
    s.plan.e[0].n_tokens = 4;
    s.plan.e[0].n_spec = 3;
    s.plan.e[0].draft = draft;
    s.plan.e[0].n_draft = 3;
    s.plan.e[0].draft_parent = parents;
    s.plan.spec_is_tree = true;

    rad::CvecCastState st;
    rad::cvec_set_cast_mode(&st, true, /*think_after=*/24, /*has_router=*/true);

    const int idx = rad::derive_index("projection_on_rows");
    REQUIRE(idx >= 0);
    rad::DeriveInput in;
    in.plan = &s.plan;
    in.cu_seqlens = s.cu.data();
    in.n_tok = 4;
    in.n_seq = 1;
    in.cvec_cast = &st;

    int32_t mask[4] = {};
    int64_t n = 0;
    CHECK_OK(rad::derive_row(idx)->fn(in, mask, 4, &n));
    CHECK_EQ(n, (int64_t)4);
    CHECK_EQ(mask[0] & 0xF, 2);   /* root 0: thinking */
    CHECK_EQ(mask[1] & 0xF, 4);   /* node 1: </think> -> answer phase 4 */
    CHECK_EQ(mask[2] & 0xF, 4);   /* node 2 (child of node 1): answer phase 4 */
    CHECK_EQ(mask[3] & 0xF, 2);   /* node 3 (child of root 0): still thinking phase 2! */
}

RAD_TEST_MAIN()
