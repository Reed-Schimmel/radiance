/* lora_ops_test.cpp -- lora_shrink and lora_expand in libref and libavx, over one case matrix.
 *
 * The matrix and the checks are tests/r4d_emu/lora_cases.h's, the same ones the r4d emulator test
 * holds libr4d's kernels to: M in {1, 3, 17, 64, 130}, R in {16, 32, 48}, S = 4, K and N in
 * {64, 256, 1000}, `a` bf16 or E4M3 with a 128-column scale stream (and f16, f32, E5M2, i8 once),
 * `y` bf16, f32 (and f16), `a`/`y` as column slices, slots mixing -1, -5, 0..3 and S. Each library
 * is held separately to the same double-precision sums -- so libref and libavx agree with each
 * other to twice the bound -- and to the base-row contract by bytes: shrink leaves a sentinel NaN
 * in a base row of `t`, expand leaves a base row of `y` exactly as it was, -0 included.
 *
 * avx_check already compares libavx with libref at every ISA level on drawn geometries; what this
 * adds is the hand-built part a draw cannot reach: the -1 and -5 spellings of a base row (a draw
 * never produces a negative slot), the sentinel and -0 bytes, and wide row strides on `a`, its
 * scale and `y`. libavx is run at every level this machine executes.
 */
#include "rad_test.h"
#include "rad_abi.h"
#include "plugin_loader.h"
#include "r4d_emu/lora_cases.h"

#include <cstdlib>
#include <string>
#include <vector>

namespace {

struct Lib {
    KernelPlugin plug;
    lora_cases::LaunchFn shrink = nullptr, expand = nullptr;
    int (*isa_force)(int) = nullptr;
    const char* (*isa_name)(int) = nullptr;

    void open(const char* so) {
        std::vector<std::string> paths;
        if (const char* home = std::getenv("RADIANCE_HOME"))
            paths.push_back(std::string(home) + "/kernels/" + so);
        paths.push_back(std::string("radiance_home/kernels/") + so);
        paths.push_back(std::string("build/radiance_home/kernels/") + so);
        for (auto& p : paths)
            if (plug.open(p.c_str(), false)) break;
        if (!plug.handle) return;
        /* As the loader does: libavx builds its fp8 decode table here, and a launch before it reads
         * every scalar-path fp8 code as 0. */
        auto open_fn = plug.sym<int (*)(void)>("rad_plugin_open");
        if (open_fn && open_fn() < 0) return;
        isa_force = plug.sym<int (*)(int)>("avx_isa_force");
        isa_name = plug.sym<const char* (*)(int)>("avx_isa_name");
        if (const auto* k = plug.find_if([](const RadKernelInfo* r) {
                return r->op && !std::strcmp(r->op, "lora_shrink");
            }))
            shrink = k->launch;
        if (const auto* k = plug.find_if([](const RadKernelInfo* r) {
                return r->op && !std::strcmp(r->op, "lora_expand");
            }))
            expand = k->launch;
    }
};

}  /* namespace */

TEST(lora_libref_and_libavx_over_the_matrix) {
    Lib ref, avx;
    ref.open("libref.so");
    REQUIRE(ref.shrink != nullptr);
    REQUIRE(ref.expand != nullptr);
    avx.open("libavx.so");
    REQUIRE(avx.shrink != nullptr);
    REQUIRE(avx.expand != nullptr);
    /* Every ISA level the machine executes; a level the CPU lacks is clamped by avx_isa_force and
     * then not counted, as avx_check does. Without the symbol, the level libavx picked itself. */
    const int levels = avx.isa_force ? 4 : 1;
    for (int lvl = 0; lvl < levels; ++lvl) {
        if (avx.isa_force && avx.isa_force(lvl) != lvl) continue;
        std::vector<lora_cases::Impl> impls = {
            { "libref", ref.shrink, ref.expand, false },
            { "libavx", avx.shrink, avx.expand, false },
        };
        lora_cases::Tally T;
        lora_cases::run_matrix(T, impls, 11 + (unsigned)lvl);
        std::fprintf(stderr, "    libavx at %s: %d implementation-cases, %d failure(s); worst "
                     "|err|/tol shrink %.3f, expand %.3f\n",
                     avx.isa_name ? avx.isa_name(lvl) : "its own level", T.cases, T.fails,
                     T.worst_shrink, T.worst_expand);
        CHECK(T.cases > 0);
        CHECK_EQ(T.fails, 0);
    }
    if (avx.isa_force) avx.isa_force(3);           /* back to the highest the machine allows */
}

TEST(lora_shrink_r_scale_optional_and_per_rank) {
    Lib ref, avx;
    ref.open("libref.so");
    avx.open("libavx.so");
    REQUIRE(ref.shrink != nullptr);
    REQUIRE(avx.shrink != nullptr);

    constexpr int64_t M = 10, K = 32, R = 8, S = 2;
    std::vector<uint16_t> x((size_t)(M * K));
    std::vector<uint16_t> la((size_t)(S * R * K));
    std::vector<int32_t> sl = { 0, -1, 1, 0, 1, -5, 0, 1, 0, 1 };
    std::vector<float> rs = {
        0.5f, 0.0f, -1.25f, 2.0f, 1.0f, 0.25f, 0.0f, -0.5f,   /* slot 0 */
        -0.75f, 1.5f, 0.0f, 0.0f, 0.3f, 0.9f, -1.0f, 0.0f     /* slot 1 */
    };
    for (size_t i = 0; i < x.size(); ++i)  x[i]  = rad_f32_to_bf16(0.1f * (float)((int)(i % 13) - 6));
    for (size_t i = 0; i < la.size(); ++i) la[i] = rad_f32_to_bf16(0.08f * (float)((int)(i % 11) - 5));

    auto run_one = [&](lora_cases::LaunchFn fn, bool pass_6, bool valid_rs, std::vector<float>* out) {
        out->assign((size_t)(M * R), -999.0f);
        RadParam ps[5] = {
            RAD_INT("M", M), RAD_INT("K", K), RAD_INT("R", R), RAD_INT("S", S), RAD_STR("dtype", "bf16")
        };
        RadTensor ts[6]{};
        ts[0].data = x.data(); ts[0].dtype = RAD_BF16; ts[0].rank = 2;
        ts[0].shape[0] = M; ts[0].shape[1] = K; ts[0].stride[0] = K; ts[0].stride[1] = 1;
        ts[1].dtype = RAD_DT_INVALID;   /* absent a_scale */
        ts[2].data = sl.data(); ts[2].dtype = RAD_I32; ts[2].rank = 1;
        ts[2].shape[0] = M; ts[2].stride[0] = 1;
        ts[3].data = la.data(); ts[3].dtype = RAD_BF16; ts[3].rank = 3;
        ts[3].shape[0] = S; ts[3].shape[1] = R; ts[3].shape[2] = K;
        ts[3].stride[0] = R * K; ts[3].stride[1] = K; ts[3].stride[2] = 1;
        ts[4].data = out->data(); ts[4].dtype = RAD_F32; ts[4].rank = 2;
        ts[4].shape[0] = M; ts[4].shape[1] = R; ts[4].stride[0] = R; ts[4].stride[1] = 1;
        if (valid_rs) {
            ts[5].data = rs.data(); ts[5].dtype = RAD_F32; ts[5].rank = 2;
            ts[5].shape[0] = S; ts[5].shape[1] = R; ts[5].stride[0] = R; ts[5].stride[1] = 1;
        } else {
            ts[5].dtype = RAD_DT_INVALID;
        }
        RadArgs a{};
        a.p = ps; a.n_p = 5; a.t = ts; a.n_t = pass_6 ? 6 : 5;
        REQUIRE_EQ(fn(&a, nullptr), RAD_OK);
    };

    for (auto fn : { ref.shrink, avx.shrink }) {
        std::vector<float> t5, t6_null, t6_scaled;
        run_one(fn, false, false, &t5);
        run_one(fn, true,  false, &t6_null);
        run_one(fn, true,  true,  &t6_scaled);
        /* 5-operand call and 6-operand call with absent r_scale must be bit-identical. */
        CHECK(t5 == t6_null);
        for (int64_t m = 0; m < M; ++m) {
            const int32_t s = sl[(size_t)m];
            for (int64_t j = 0; j < R; ++j) {
                const size_t idx = (size_t)(m * R + j);
                if (s < 0 || s >= S) {
                    CHECK_EQ(t6_scaled[idx], -999.0f);  /* base row untouched */
                } else if (rs[(size_t)(s * R + j)] == 0.0f) {
                    CHECK_EQ(t6_scaled[idx], 0.0f);     /* exact zero */
                } else {
                    const float expected = t5[idx] * rs[(size_t)(s * R + j)];
                    CHECK_NEAR(t6_scaled[idx], expected, 1e-5f);
                }
            }
        }
    }
}

RAD_TEST_MAIN()
