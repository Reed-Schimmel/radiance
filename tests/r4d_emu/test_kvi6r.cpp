/* tests/r4d_emu/test_kvi6r.cpp -- the rotated int6 cache's reader on the device code, through the
 * SIMT emulator: plugin/glm's MLA row (glm_mla.hip).
 *
 * The reader's transforms are held to the codec directly: a wave holds latent 512 as two 256-wide
 * halves, sixteen values a lane, and rot_half/unrot_half must equal rad_kv_i4r_fwd/inv on each
 * half under every RADIANCE_KV_I4R_ROTATE mask (0, K only, V only, both) -- the mask whose two
 * bits make one wave hold a rotated block and a plain one, so the transform must not diverge it.
 *
 * The MLA row is held to an f64 softmax over the rows the host codec decodes, at GLM's geometry:
 * latent 512, blocks of 4, one 256-wide half a scale, a 1-token decode and multi-row prefills,
 * split history and unsplit, and a head count the four-wave block does not divide. The store that
 * writes the rows is libr4d's kv_store_i6r (r4d_model_bf16.hip), covered by libr4d's selftest.
 */
#include "rad_abi.h"
#include "rad_kv_i4r.h"
#include "r4d_kv_i4r.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" int rad_glm_mla_i6r_launch(const RadArgs*, RadStream);
extern "C" int64_t rad_glm_mla_i6r_scratch(const RadArgs*);

namespace {

constexpr int D = 512, H6 = D / 2, ROW6 = H6 * 6 / 4 + 4, BS = 4;
constexpr float kScale = 0.0625f;

RadTensor tens(void* p, uint32_t dt, std::vector<int64_t> shape) {
    RadTensor t{};
    t.data = p;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int64_t st = 1;
    for (int i = (int)shape.size() - 1; i >= 0; --i) {
        t.shape[i] = shape[i];
        t.stride[i] = st;
        st *= shape[i];
    }
    return t;
}

/* RadArgs' parameter list, with the strings kept alive beside it. `keys`/`vals` reserve up front:
 * a reallocation would move the characters a RadParam points at. */
struct Params {
    std::vector<RadParam> p;
    std::vector<std::string> keys, vals;
    Params() {
        keys.reserve(32);
        vals.reserve(8);
    }
    void i(const char* k, long long v) {
        keys.emplace_back(k);
        RadParam x{};
        x.key = keys.back().c_str();
        x.kind = RAD_P_INT;
        x.ival = v;
        p.push_back(x);
    }
    void f(const char* k, double v) {
        keys.emplace_back(k);
        RadParam x{};
        x.key = keys.back().c_str();
        x.kind = RAD_P_F64;
        x.dval = v;
        p.push_back(x);
    }
    void s(const char* k, const char* v) {
        keys.emplace_back(k);
        vals.emplace_back(v);
        RadParam x{};
        x.key = keys.back().c_str();
        x.kind = RAD_P_STR;
        x.sval = vals.back().c_str();
        p.push_back(x);
    }
};

/* ---- the transforms, at every ablation mask -------------------------------------------- */

/* Latent 512 as the reader holds it: lanes 0-15 the first rotated half, 16-31 the second, sixteen
 * contiguous values a lane. `inv` runs R^T; `rot` is the two-bit mask, applied per half. */
__global__ void rot_probe(const float* x, float* y, int inv, int rot) {
    const int lane = threadIdx.x & 31;
    const int rh = (rot >> (lane >> 4)) & 1;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = x[lane * 16 + j];
    if (inv) r4d_i4r::unrot_half<16, 16>(v, lane, 0.0625f, rot, rh);
    else     r4d_i4r::rot_half<16, 16>(v, lane, 0.0625f, rot, rh);
#pragma unroll
    for (int j = 0; j < 16; ++j) y[lane * 16 + j] = v[j];
}

int transforms(std::mt19937& rng) {
    std::normal_distribution<float> nrm(0.f, 1.f);
    int fails = 0;
    /* A generic row and a head with a large DC term, where the sign table matters: H alone would
     * put the whole constant into one coefficient. */
    for (const bool dc : { false, true }) {
        std::vector<float> x((size_t)D);
        for (int i = 0; i < D; ++i) x[(size_t)i] = nrm(rng) + (dc ? 7.0f : 0.0f);
        for (const int inv : { 0, 1 })
            for (int rot = 0; rot < 4; ++rot) {
                std::vector<float> y((size_t)D, 0.f);
                (void)R4D_EMIT(nullptr, rot_probe, dim3(1), dim3(32), 0, x.data(), y.data(), inv,
                               rot);
                double worst = 0;
                for (int half = 0; half < 2; ++half) {
                    std::vector<float> want(x.begin() + half * H6, x.begin() + (half + 1) * H6);
                    if ((rot >> half) & 1) {
                        if (inv) rad_kv_i4r_inv(want.data(), H6);
                        else     rad_kv_i4r_fwd(want.data(), H6);
                    }
                    for (int i = 0; i < H6; ++i)
                        worst = std::max(worst, (double)std::fabs(y[(size_t)(half * H6 + i)] -
                                                                  want[(size_t)i]));
                }
                if (worst > 2e-6) {
                    std::printf("  transforms%s: inv %d rot %d differs by %.3e\n",
                                dc ? " (DC)" : "", inv, rot, worst);
                    ++fails;
                }
            }
    }
    return fails;
}

/* ---- the MLA row, against an f64 softmax over the decoded rows -------------------------- */

int attn_case(int M, int heads, int B, bool scratch, std::mt19937& rng) {
    const int pages = B + 1;
    std::normal_distribution<float> nrm(0.f, 1.f);
    /* Every page's tokens as a latent, written through the codec (so the reader sees the store's
     * bytes, not the f32 latent). */
    std::vector<float> lat((size_t)pages * BS * D);
    for (auto& e : lat) e = nrm(rng);
    std::vector<uint8_t> cache((size_t)pages * BS * ROW6);
    for (int pg = 0; pg < pages; ++pg)
        for (int t = 0; t < BS; ++t) {
            uint8_t* row = cache.data() + ((size_t)pg * BS + t) * ROW6;
            const float* x = lat.data() + ((size_t)pg * BS + t) * D;
            rad_kvr_put_rot(row, H6, 6, 0, x, 1);
            rad_kvr_put_rot(row, H6, 6, 1, x + H6, 1);
        }
    std::vector<uint16_t> qb((size_t)M * heads * D), out((size_t)M * heads * D, 0xffff);
    for (auto& e : qb) e = rad_f32_to_bf16(nrm(rng) * 0.5f);
    /* Row r's table: its blocks, one absent entry and one page past the cache. */
    std::vector<int32_t> bt((size_t)M * B, -1), len(M, 0);
    for (int r = 0; r < M; ++r)
        for (int b = 0; b < B; ++b) {
            if (b == B - 2 && B > 3) continue;                    /* absent */
            bt[(size_t)r * B + b] = b == B - 1 ? pages + 2 : (b * 5 + r * 3) % pages;
        }
    for (int r = 0; r < M; ++r) len[(size_t)r] = std::min(B * BS, (B - 1) * BS + 1 + r % BS);
    Params ps;
    ps.i("M", M);
    ps.i("latent_dim", D);
    ps.i("heads", heads);
    ps.i("blocks", B);
    ps.i("block_size", BS);
    ps.f("scale", kScale);
    ps.s("dtype", "bf16");
    ps.s("kv_dtype", "i6r");
    std::vector<RadTensor> t = {
        tens(qb.data(), RAD_BF16, { M, heads, D }),
        tens(cache.data(), RAD_I6R, { pages, 1, BS, ROW6 }),
        tens(bt.data(), RAD_I32, { M, B }),
        tens(len.data(), RAD_I32, { M }),
        tens(out.data(), RAD_BF16, { M, heads, D }),
    };
    RadArgs a{};
    a.t = t.data();
    a.n_t = (int)t.size();
    a.p = ps.p.data();
    a.n_p = (int)ps.p.size();
    std::vector<uint8_t> sc;
    if (scratch) {
        const int64_t need = rad_glm_mla_i6r_scratch(&a);
        sc.assign((size_t)need + 16, 0);
        a.scratch = sc.data() + ((16 - ((uintptr_t)sc.data() & 15)) & 15);
        a.scratch_bytes = need;
    }
    const int rc = rad_glm_mla_i6r_launch(&a, nullptr);
    if (rc != RAD_OK) {
        std::printf("  mla M %d heads %d B %d%s: launch returned %d\n", M, heads, B,
                    scratch ? " split" : "", rc);
        return 1;
    }
    /* The oracle: every visible token's latent decoded by the host codec, in the model's basis. */
    std::vector<float> dec((size_t)B * BS * D, 0.f), sc_(B * BS, 0.f);
    std::vector<double> acc((size_t)D);
    int fails = 0;
    for (int r = 0; r < M; ++r) {
        const int live = std::min(std::max((int)len[(size_t)r], 0), B * BS);
        for (int j = 0; j < live; ++j) {
            const int pg = bt[(size_t)r * B + j / BS];
            if (pg < 0 || pg >= pages) continue;
            const uint8_t* krow = cache.data() + ((size_t)pg * BS + j % BS) * ROW6;
            rad_kvr_get(krow, H6, 6, 0, dec.data() + (size_t)j * D);
            rad_kvr_get(krow, H6, 6, 1, dec.data() + (size_t)j * D + H6);
        }
        for (int h = 0; h < heads; ++h) {
            const uint16_t* qh = qb.data() + (size_t)(r * heads + h) * D;
            double mx = -INFINITY;
            for (int j = 0; j < live; ++j) {
                const int pg = bt[(size_t)r * B + j / BS];
                if (pg < 0 || pg >= pages) { sc_[(size_t)j] = -INFINITY; continue; }
                double s = 0;
                for (int c = 0; c < D; ++c)
                    s += (double)rad_bf16_to_f32(qh[c]) * dec[(size_t)j * D + c];
                sc_[(size_t)j] = (float)(s * kScale);
                mx = std::max(mx, (double)sc_[(size_t)j]);
            }
            std::fill(acc.begin(), acc.end(), 0.0);
            double den = 0;
            for (int j = 0; j < live; ++j) {
                if (!std::isfinite(sc_[(size_t)j])) continue;
                const int pg = bt[(size_t)r * B + j / BS];
                if (pg < 0 || pg >= pages) continue;
                const double w = std::exp((double)sc_[(size_t)j] - mx);
                den += w;
                for (int c = 0; c < D; ++c) acc[(size_t)c] += w * dec[(size_t)j * D + c];
            }
            for (int c = 0; c < D; ++c) {
                const double want = den > 0 ? acc[(size_t)c] / den : 0.0;
                const double got = rad_bf16_to_f32(out[(size_t)((r * heads + h) * D + c)]);
                if (!std::isfinite(got) || std::fabs(got - want) > 1e-4 + 0.01 * std::fabs(want)) {
                    if (fails < 3)
                        std::printf("  mla M %d heads %d B %d%s: out[%d,%d,%d] %.6f want %.6f\n",
                                    M, heads, B, scratch ? " split" : "", r, h, c, got, want);
                    ++fails;
                }
            }
        }
    }
    return fails ? 1 : 0;
}

}  /* namespace */

int main(int argc, char** argv) {
    const char* filter = argc > 1 ? argv[1] : nullptr;
    std::mt19937 rng(20261129u);
    int fails = 0;
    if (!filter || std::strstr("transforms", filter)) fails += transforms(rng);
    if (!filter || std::strstr("mla", filter)) {
        fails += attn_case(1, 16, 3, true, rng);    /* 16 jobs: the history splits over 16 waves */
        fails += attn_case(1, 16, 3, false, rng);   /* the same, unsplit */
        fails += attn_case(9, 3, 17, true, rng);    /* heads the four-wave block does not divide */
        fails += attn_case(4, 64, 2, true, rng);    /* 64 heads, no split */
        fails += attn_case(2, 8, 9, false, rng);
    }
    std::printf("%d failure(s)\n", fails);
    return fails ? 1 : 0;
}
