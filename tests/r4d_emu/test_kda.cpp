/* tests/r4d_emu: kda_update (r4d_kda.hip) on the host SIMT emulator, held to libref's kda_update
 * (from $RADIANCE_HOME, which ctest sets) over the output and the whole state buffer, in all four
 * modes: prefill per candidate and anchored, verify per candidate and anchored (after the replay
 * of the accepted prefix). Cold starts, an unseated sequence, an empty sequence and an unwritten
 * slot are mixed in, so a byte the reference leaves alone must stay as it was. The kernel's lane
 * reductions sum in another order than libref's loops: f32 state within 2e-5 + 2e-5 |x|, bf16
 * output within one rounding step. The same cases run with the state at f16 too (the state cache's
 * other width): the kernel is held to libref's f16 within a few f16 ulps, and f16 against f32 is
 * measured as the deployment's loss, never claimed bit-identical. */
#include "rad_abi.h"
#include "gen_plugin.h"
#include "rad_plugin.h"
#include "emu_backend.h"
#include "emu_test_util.h"
#include "../plugin_loader.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using emu_test::tens;
static uint16_t f2b(float f) { return rad_f32_to_bf16(f); }

/* libref's kda_update, through the plugin's own exports, or null. */
static RadLaunchFn load_libref() {
    const char* home = std::getenv("RADIANCE_HOME");
    if (!home || !*home) return nullptr;
    static KernelPlugin plug;
    if (!plug.handle && !plug.open_named("libref", false)) return nullptr;
    auto open = plug.sym<int (*)(void)>("rad_plugin_open"); /* as the loader does */
    if (open && open() < 0) return nullptr;
    const RadKernelInfo* k = plug.find_if([](const RadKernelInfo* r) {
        return r->op && !std::strcmp(r->op, "kda_update");
    });
    return k ? k->launch : nullptr;
}

static float bf16_value(uint16_t b) { return rad_bf16_to_f32(b); }

struct Case {
    const char* name;
    const char* mode;
    bool anchor;
    int64_t width;
    std::vector<int> cu, idx, accepted, init;
    std::vector<std::pair<int64_t, float>> counts;
};

int main() {
    const RadLaunchFn reference = load_libref();
    if (!reference) {
        std::printf("FAIL libref's kda_update not loadable (set RADIANCE_HOME)\n");
        return 1;
    }
    std::mt19937 rng(41);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    const int64_t H = 2, D = 128, slots = 16, tokens = 9;
    std::vector<float> state0((size_t)(slots * H * D * D)), alog((size_t)H), bias((size_t)(H * D));
    for (auto& v : state0) v = u(rng);
    for (auto& v : alog) v = 0.5f * u(rng);
    for (auto& v : bias) v = u(rng);
    std::vector<uint16_t> in[5];
    for (int i = 0; i < 5; ++i) {
        in[i].resize((size_t)(tokens * H * (i == 4 ? 1 : D)));
        for (auto& v : in[i]) v = f2b((i >= 3 ? 2.f : 1.f) * u(rng));
    }
    const std::vector<Case> cases = {
        { "prefill, per candidate",
          "prefill",
          false,
          1,
          { 0, 4, 4, 9 },
          { 3, 4, -1 },
          { 1, 1, 1 },
          { 0, 1, 1 },
          {} },
        { "prefill, anchored",
          "prefill",
          true,
          2,
          { 0, 5, 9 },
          { 1, 2, 3, 4 },
          { 1, 1 },
          { 1, 0 },
          {} },
        { "verify, per candidate",
          "verify",
          false,
          4,
          { 0, 4, 7, 9 },
          { 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, -1 },
          { 3, 2, 1 },
          { 1, 0, 1 },
          {} },
        { "verify, anchored",
          "verify",
          true,
          4,
          { 0, 4, 7, 9 },
          { 1, 9, 5, 9, 2, 9, 6, 9, 3, 9, 7, 9 },
          { 3, 2, 1 },
          { 1, 1, 0 },
          { { 5, 4.f }, { 6, 3.f }, { 7, 0.f } } },
    };
    /* The state cache's width. f32 is the default; f16 is --state-cache-dtype f16, where every
     * store rounds the live state (it is lossy, unlike the f32 default). The kernel is held to
     * libref at the same width, and the two widths are compared to each other so the loss is
     * measured, not assumed. */
    struct Buf {
        uint32_t dt = RAD_F32;
        std::vector<float> f;
        std::vector<uint16_t> h;
        void init(const std::vector<float>& src) {
            if (dt == RAD_F16) {
                h.resize(src.size());
                for (size_t i = 0; i < src.size(); ++i)
                    rad_store_f32(h.data(), RAD_F16, (int64_t)i, src[i]);
            } else {
                f = src;
            }
        }
        void* data() { return dt == RAD_F16 ? (void*)h.data() : (void*)f.data(); }
        size_t size() const { return dt == RAD_F16 ? h.size() : f.size(); }
        float at(size_t i) const {
            return dt == RAD_F16 ? rad_load_f32(h.data(), RAD_F16, (int64_t)i) : f[i];
        }
    };
    int fails = 0, checks = 0;
    for (const Case& c : cases) {
        std::vector<float> start = state0;
        for (const auto& sc : c.counts)
            for (int64_t h = 0; h < H; ++h) start[(size_t)((sc.first * H + h) * D * D)] = sc.second;
        const int64_t seqs = (int64_t)c.cu.size() - 1;
        std::vector<int> idx = c.idx, cu = c.cu, acc = c.accepted, init = c.init;
        auto run = [&](RadLaunchFn launch, uint32_t width, Buf& state,
                       std::vector<uint16_t>& out) {
            out.assign((size_t)(tokens * H * D), 0x7777);
            state.dt = width;
            state.init(start);
            RadTensor t[13] = { tens(in[0].data(), RAD_BF16, { tokens, H, D }),
                                tens(in[1].data(), RAD_BF16, { tokens, H, D }),
                                tens(in[2].data(), RAD_BF16, { tokens, H, D }),
                                tens(in[3].data(), RAD_BF16, { tokens, H, D }),
                                tens(in[4].data(), RAD_BF16, { tokens, H }),
                                tens(alog.data(), RAD_F32, { H }),
                                tens(bias.data(), RAD_F32, { H * D }),
                                tens(state.data(), width, { slots, H, D, D }),
                                tens(idx.data(), RAD_I32, { seqs, c.width }),
                                tens(cu.data(), RAD_I32, { seqs + 1 }),
                                tens(acc.data(), RAD_I32, { seqs }),
                                tens(init.data(), RAD_I32, { seqs }),
                                tens(out.data(), RAD_BF16, { tokens, H, D }) };
            RadParam p[10]{};
            p[0] = { "heads", RAD_P_INT, H };
            p[1] = { "head_k", RAD_P_INT, D };
            p[2] = { "head_v", RAD_P_INT, D };
            p[3].key = "lower_bound";
            p[3].kind = RAD_P_F64;
            p[3].dval = -5;
            p[4].key = "scale";
            p[4].kind = RAD_P_F64;
            p[4].dval = 1.0 / std::sqrt(128.0);
            p[5].key = "l2_eps";
            p[5].kind = RAD_P_F64;
            p[5].dval = 1e-6;
            p[6].key = "mode";
            p[6].kind = RAD_P_STR;
            p[6].sval = c.mode;
            p[7].key = "state_form";
            p[7].kind = RAD_P_STR;
            p[7].sval = c.anchor ? "anchor" : "per_candidate";
            p[8].key = "dtype";
            p[8].kind = RAD_P_STR;
            p[8].sval = "bf16";
            p[9] = { "state_fp16", RAD_P_INT, width == RAD_F16 ? 1 : 0 };
            RadArgs a{};
            a.t = t;
            a.n_t = 13;
            a.p = p;
            a.n_p = 10;
            return launch(&a, nullptr);
        };
        /* One implementation against libref at the same width. The f16 state is rounded by both,
         * so a difference at a rounding boundary is one f16 ulp (~4.9e-4 relative), not the f32
         * path's 2e-5: 3e-3 covers a few boundaries without hiding a real divergence. */
        for (uint32_t width : { (uint32_t)RAD_F32, (uint32_t)RAD_F16 }) {
            ++checks;
            Buf ref(width), got(width);
            std::vector<uint16_t> ref_out, out;
            if (run(reference, width, ref, ref_out) != RAD_OK ||
                run(gen_rad_kda_update, width, got, out) != RAD_OK) {
                std::printf("FAIL %s (%s): refused\n", c.name, width == RAD_F16 ? "f16" : "f32");
                ++fails;
                continue;
            }
            bool written = false;
            for (size_t i = 0; i < ref_out.size(); ++i) written = written || ref_out[i] != 0x7777;
            size_t bad = 0;
            double out_err = 0, state_err = 0;
            for (size_t i = 0; i < out.size(); ++i) {
                if (out[i] == ref_out[i]) continue;
                const float x = bf16_value(out[i]), y = bf16_value(ref_out[i]);
                const double e = std::fabs((double)x - y);
                out_err = std::max(out_err, e);
                /* The state's f16 rounding reaches a near-zero output row as an absolute
                 * difference, not a relative one: allow 2e-3 beside the bf16 step. */
                const double slack = width == RAD_F16 ? 2e-3 : 0.0;
                if (!std::isfinite(x) || ref_out[i] == 0x7777 || out[i] == 0x7777 ||
                    e > slack + 1e-6 + 0.008 * std::fabs(y))
                    ++bad;
            }
            for (size_t i = 0; i < got.size(); ++i) {
                const float x = got.at(i), y = ref.at(i);
                if (x == y) continue;
                const double e = std::fabs((double)x - y);
                state_err = std::max(state_err, e);
                const double tol = width == RAD_F16 ? 2e-5 + 3e-3 * std::fabs(y)
                                                    : 2e-5 + 2e-5 * std::fabs(y);
                if (!std::isfinite(x) || e > tol) ++bad;
            }
            std::printf("%-24s %s output max %.3g, state max %.3g%s\n", c.name,
                        width == RAD_F16 ? "f16" : "f32", out_err, state_err,
                        !written ? "  NO OUTPUT" : bad ? "  FAIL" : "");
            if (!written || bad) ++fails;
        }
        /* f16 against f32, the deployment's loss: the state is rounded every write, so the two
         * agree only to about one f16 ulp per write and the bf16 output to a few of its own. */
        {
            ++checks;
            Buf s32(RAD_F32), s16(RAD_F16);
            std::vector<uint16_t> o32, o16;
            if (run(gen_rad_kda_update, RAD_F32, s32, o32) != RAD_OK ||
                run(gen_rad_kda_update, RAD_F16, s16, o16) != RAD_OK) {
                std::printf("FAIL %s: refused at one width\n", c.name);
                ++fails;
            } else {
                double smax = 0, srms = 0, omax = 0;
                size_t sbad = 0, obad = 0;
                for (size_t i = 0; i < s32.size(); ++i) {
                    const double e = std::fabs((double)s16.at(i) - s32.at(i));
                    smax = std::max(smax, e);
                    srms += e * e;
                    if (!std::isfinite((double)s16.at(i)) ||
                        e > 2e-3 + 1e-2 * std::fabs(s32.at(i)))
                        ++sbad;
                }
                srms = std::sqrt(srms / (double)s32.size());
                for (size_t i = 0; i < o16.size(); ++i) {
                    const double e = (double)std::fabs((double)bf16_value(o16[i]) -
                                                       bf16_value(o32[i]));
                    omax = std::max(omax, e);
                    if (o16[i] == 0x7777 || e > 2e-3 + 0.02 * std::fabs(bf16_value(o32[i])))
                        ++obad;
                }
                /* One f16 ulp is 4.9e-4 relative an element and is laid down at every write, so
                 * the two widths are never bit-identical. Over this fixture the f16 state agrees
                 * with f32 to ~2e-4 rms and ~1.5% on the worst element (the recurrence amplifies a
                 * few ulps across the replay); the gate is 2e-3 + 1% a element and 1e-3 rms. */
                const bool bad = sbad || obad || srms > 1e-3;
                std::printf("%-24s f16 vs f32: state max %.3g rms %.3g, output max %.3g%s\n",
                            c.name, smax, srms, omax, bad ? "  FAIL" : "");
                if (bad) ++fails;
            }
        }
    }
    std::printf("kda_update against libref: %d of %d within bounds\n", checks - fails, checks);
    return fails ? 1 : 0;
}
