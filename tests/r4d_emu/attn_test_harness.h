/* attn_test_harness.h -- shared paged-attention SIMT emulator harness and f64 reference
 * (port of libref's ref_attn_paged) for tests/r4d_emu/test_attn.cpp and
 * tests/halo_emu/test_paged.cpp. */
#pragma once

#include "rad_abi.h"
#include "rad_plugin.h"
#include "emu_test_util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern int emu_grids;
extern int emu_last_block;   /* threads a block of the last grid: 512 is the WMMA kernel */

namespace attn_test {

enum class KvFmt { BF16, I8, FP8 };

using Fn = int (*)(const RadArgs*, RadStream);
using ScratchFn = int64_t (*)(const RadArgs*);

struct Case {
    std::string name;
    int hd = 0, gqa = 0, kvh = 0;
    KvFmt kv_fmt = KvFmt::BF16;
    bool causal = true, ragged = false, descale = false;
    int window = 0;
    std::vector<int> qlen, ctx;          /* per sequence */
    int missing_block = -1;              /* sequence 0's block index to mark -1, or -1 */
    long long max_ctx = 0;               /* 0: not passed unless always_pass_max_ctx */
    int64_t scratch = 0;                 /* 0: no scratch */
    int qpitch_extra = 0;                /* q as a column slice of a wider buffer */
    int expect_wmma = -1;                /* 1: must take the WMMA kernel, 0: must not, -1: either */
    bool ahead = false;                  /* non-causal, the window bounds the keys behind only */
    bool sink = false;                   /* attn_paged_sink: a sink logit a query head */
    int q_len_cap = 0;                   /* > 0: clamp q_len param to this row bound */
    bool always_pass_max_ctx = false;    /* pass maxb * 16 when max_ctx == 0 */
    double vscale = 1.0;                 /* absolute error floor multiplier */
    int entry = 0;                       /* 0: the window unit, 1: the prefill unit (h256 gqa1) */
    int alpha = 0;                       /* 0: nrm() data, 1: the card selftest's 2001-value alphabet */
};

inline int run(const Case& c, Fn fn, std::mt19937& rng, ScratchFn scratch_hook = nullptr) {
    using emu_test::tens;
    auto nrm = [&]() {
        static std::normal_distribution<float> d(0.f, 1.f);
        return d(rng);
    };
    auto gen = [&]() { return c.alpha ? (float)((int)(rng() % 2001) - 1000) / 250.0f : nrm(); };
    const bool is_i8 = c.kv_fmt == KvFmt::I8;
    const bool is_fp8 = c.kv_fmt == KvFmt::FP8;
    const int n_seq = (int)c.qlen.size(), HD = c.hd, kvh = c.kvh, qh = kvh * c.gqa;
    int rows = 0;
    for (int q : c.qlen) rows += q;
    /* blocks: each sequence gets ceil(ctx/16) blocks at shuffled ids */
    int maxb = 0;
    for (int x : c.ctx) maxb = std::max(maxb, (x + 15) / 16);
    maxb += 1;  /* a spare column: the table is wider than any sequence needs */
    const int nblocks = n_seq * maxb + 3;
    std::vector<int> ids(nblocks);
    for (int i = 0; i < nblocks; ++i) ids[i] = i;
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<int> bt(n_seq * maxb, -1);
    int nx = 0;
    for (int s = 0; s < n_seq; ++s)
        for (int b = 0; b < (c.ctx[s] + 15) / 16; ++b) bt[s * maxb + b] = ids[nx++];
    if (c.missing_block >= 0) bt[c.missing_block] = -1;
    /* the cache, filled everywhere -- including slots past each context, with NaN in some, so a
     * kernel that reads a masked key's V without guarding is caught */
    const int64_t slot = 2 * HD, nel = (int64_t)nblocks * kvh * 16 * slot;
    std::vector<float> kvf(nel);
    std::vector<uint16_t> kvb(is_fp8 ? 0 : (size_t)nel);
    std::vector<uint8_t> kv8(is_fp8 ? (size_t)nel : 0);
    if (is_fp8) {
        for (int64_t i = 0; i < nel; ++i) {
            kv8[i] = rad_f32_to_fp8e4m3(nrm() * 4.f);
            kvf[i] = rad_fp8e4m3_to_f32(kv8[i]);
        }
    } else {
        for (int64_t i = 0; i < nel; ++i) {
            kvb[i] = rad_f32_to_bf16(gen());
            kvf[i] = rad_bf16_to_f32(kvb[i]);
        }
    }
    /* The int8 cache's bytes, as kv_store_i8 lays a slot out: K codes, V codes, K's f16 scale, V's.
     * Each slot's two rows get their own magnitude, so a kernel that used one scale for another
     * key's codes is caught; kvf holds code times scale, what the reference reads. */
    const int64_t slot8 = 2 * HD + 4;
    std::vector<uint8_t> kvi(is_i8 ? (size_t)((int64_t)nblocks * kvh * 16 * slot8) : 0);
    if (is_i8)
        for (int64_t r = 0; r < (int64_t)nblocks * kvh * 16; ++r)
            for (int half = 0; half < 2; ++half) {
                const float mag = 0.25f + (float)(rng() % 64) / 8.0f;
                std::vector<float> v((size_t)HD);
                float am = 0.0f;
                for (int d = 0; d < HD; ++d) {
                    v[(size_t)d] = nrm() * mag;
                    am = std::max(am, std::fabs(v[(size_t)d]));
                }
                const _Float16 s16 = (_Float16)(am / 127.0f);
                const float sc = (float)s16;
                for (int d = 0; d < HD; ++d) {
                    const float q = sc > 0.0f ? std::rint(v[(size_t)d] / sc) : 0.0f;
                    const int8_t code = (int8_t)std::fmin(std::fmax(q, -127.0f), 127.0f);
                    kvi[(size_t)(r * slot8 + half * HD + d)] = (uint8_t)code;
                    kvf[(size_t)(r * slot + half * HD + d)] = (float)code * sc;
                }
                std::memcpy(&kvi[(size_t)(r * slot8 + 2 * HD + 2 * half)], &s16, 2);
            }
    /* poison: every slot at or past a sequence's context in its last block, and every block no
     * table names */
    std::vector<char> named(nblocks, 0);
    for (int s = 0; s < n_seq; ++s)
        for (int b = 0; b < maxb; ++b)
            if (bt[s * maxb + b] >= 0) named[bt[s * maxb + b]] = 1;
    /* An int8 slot is poisoned through its scales (an f16 NaN each), which every element of it is
     * multiplied by. */
    auto poison = [&](int64_t i) {
        if (is_i8) {
            const int64_t r = i / slot;
            const uint16_t nan16 = 0x7e00;
            std::memcpy(&kvi[(size_t)(r * slot8 + 2 * HD)], &nan16, 2);
            std::memcpy(&kvi[(size_t)(r * slot8 + 2 * HD + 2)], &nan16, 2);
        } else if (is_fp8) {
            kv8[i] = 0x7f;
        } else {
            kvb[i] = 0x7fc0;
        }
        kvf[i] = NAN;
    };
    for (int blk = 0; blk < nblocks; ++blk)
        if (!named[blk])
            for (int64_t i = 0; i < kvh * 16 * slot; ++i) poison((int64_t)blk * kvh * 16 * slot + i);
    for (int s = 0; s < n_seq; ++s) {
        const int last = (c.ctx[s] - 1) / 16, blk = bt[s * maxb + last];
        if (blk < 0) continue;
        for (int o = c.ctx[s] % 16 ? c.ctx[s] % 16 : 16; o < 16; ++o)
            for (int h = 0; h < kvh; ++h)
                for (int d = 0; d < slot; ++d) poison((((int64_t)blk * kvh + h) * 16 + o) * slot + d);
    }
    const int qcols = qh * HD + c.qpitch_extra;
    std::vector<uint16_t> qb((size_t)rows * qcols);
    std::vector<float> qf(qb.size());
    for (size_t i = 0; i < qb.size(); ++i) {
        qb[i] = rad_f32_to_bf16(gen());
        qf[i] = rad_bf16_to_f32(qb[i]);
    }
    std::vector<int> su(c.ctx), cu(n_seq + 1, 0);
    for (int s = 0; s < n_seq; ++s) cu[s + 1] = cu[s] + c.qlen[s];
    std::vector<float> kd(n_seq * kvh, 1.f), vd(n_seq * kvh, 1.f);
    if (c.descale)
        for (auto* v : {&kd, &vd})
            for (auto& x : *v) x = 0.5f + (float)(rng() % 100) / 100.f;
    std::vector<uint16_t> out((size_t)rows * qh * HD, 0xffff);
    std::vector<char> scratch(c.scratch + 64);
    char* sp = scratch.data() + ((16 - ((uintptr_t)scratch.data() & 15)) & 15);

    /* Sinks spread around the scores' scale, a few far above them (the sink takes the maximum) and
     * one far below (it vanishes). */
    std::vector<float> sinks(c.sink ? (size_t)qh : 0);
    if (c.sink)
        for (int h = 0; h < qh; ++h)
            sinks[h] = h % 5 == 3 ? 6.f + nrm() : h % 7 == 6 ? -40.f : 1.5f * nrm();
    RadTensor t[9];
    t[0] = tens(qb.data(), RAD_BF16, {rows, qh * HD});
    t[0].stride[0] = qcols;
    t[1] = is_i8   ? tens(kvi.data(), RAD_I8, {nblocks, kvh, 16, slot8})
         : is_fp8  ? tens(kv8.data(), RAD_F8E4M3, {nblocks, kvh, 16, slot})
                   : tens(kvb.data(), RAD_BF16, {nblocks, kvh, 16, slot});
    t[2] = tens(bt.data(), RAD_I32, {n_seq, maxb});
    t[3] = tens(su.data(), RAD_I32, {n_seq});
    t[4] = c.descale ? tens(kd.data(), RAD_F32, {n_seq, kvh}) : RadTensor{};
    t[5] = c.descale ? tens(vd.data(), RAD_F32, {n_seq, kvh}) : RadTensor{};
    t[6] = c.ragged ? tens(cu.data(), RAD_I32, {n_seq + 1}) : RadTensor{};
    t[7] = tens(out.data(), RAD_BF16, {rows, qh, HD});
    if (c.sink) {
        t[8] = t[7];
        t[7] = tens(sinks.data(), RAD_F32, {qh});
    }
    int qmax = 0;
    for (int q : c.qlen) qmax = std::max(qmax, q);
    emu_test::Params p;
    const int q_len_param = c.q_len_cap > 0 ? std::min(qmax + 3, c.q_len_cap) : qmax + 3;
    p.i("q_len", q_len_param);  /* the band bound, above the step's max */
    p.i("head_dim", HD);
    p.i("gqa", c.gqa);
    p.i("block_size", 16);
    p.i("causal", c.causal && !c.ahead);
    p.i("window", c.window);
    p.str("q_dtype", "bf16");
    p.str("kv_dtype", is_i8 ? "i8" : is_fp8 ? "fp8_e4m3" : "bf16");
    const double scale = 1.0 / std::sqrt((double)HD) * 1.3;   /* not the default: the param must be read */
    p.f("scale", scale);
    p.i("n_head", qh);
    p.i("max_seqs", n_seq);
    if (c.max_ctx)
        p.i("max_ctx", c.max_ctx);
    else if (c.always_pass_max_ctx)
        p.i("max_ctx", (long long)maxb * 16);
    RadArgs a{};
    a.t = t;
    a.n_t = c.sink ? 9 : 8;
    a.p = p.p.data();
    a.n_p = (int)p.p.size();
    std::vector<char> hook_scratch;
    if (scratch_hook) {
        const int64_t need = scratch_hook(&a);
        if (need < 0) {
            std::printf("%-44s scratch hook refused: %lld\n", c.name.c_str(), (long long)need);
            return 1;
        }
        hook_scratch.assign((size_t)need + 64, 0);
        a.scratch = hook_scratch.data() + ((16 - ((uintptr_t)hook_scratch.data() & 15)) & 15);
        a.scratch_bytes = need;
    } else {
        a.scratch = c.scratch ? sp : nullptr;
        a.scratch_bytes = c.scratch;
    }
    if (!fn) {
        std::printf("%-44s no entry point for this geometry\n", c.name.c_str());
        return 1;
    }
    const int g0 = emu_grids;
    const int rc = fn(&a, nullptr);
    const int launches = emu_grids - g0;
    if (rc != RAD_OK) {
        std::printf("%-44s launch returned %d\n", c.name.c_str(), rc);
        return 1;
    }

    /* the reference */
    double max_err = 0, max_ref = 0, se = 0, sr = 0;
    long bad = 0, nan_out = 0;
    for (int s = 0; s < n_seq; ++s)
        for (int i = 0; i < c.qlen[s]; ++i)
            for (int h = 0; h < qh; ++h) {
                const int tok = cu[s] + i, kh = h / c.gqa, pos = c.ctx[s] - c.qlen[s] + i;
                auto visible = [&](int j) {
                    if (c.causal ? j > pos : j >= c.ctx[s]) return false;
                    if (c.window > 0) {
                        const int d = pos - j;
                        if (c.causal ? d >= c.window : (d >= c.window || (!c.ahead && d <= -c.window)))
                            return false;
                    }
                    return bt[s * maxb + j / 16] >= 0;
                };
                std::vector<double> sc(c.ctx[s], -INFINITY);
                double mx = -INFINITY;
                for (int j = 0; j < c.ctx[s]; ++j) {
                    if (!visible(j)) continue;
                    const int64_t kb = (((int64_t)bt[s * maxb + j / 16] * kvh + kh) * 16 + j % 16) * slot;
                    double dot = 0;
                    for (int d = 0; d < HD; ++d)
                        dot += (double)qf[(size_t)tok * qcols + h * HD + d] * kvf[kb + d] * kd[s * kvh + kh];
                    sc[j] = dot * scale;
                    mx = std::max(mx, sc[j]);
                }
                std::vector<double> acc(HD, 0.0);
                double sum = 0;
                const bool any = mx > -INFINITY;
                if (c.sink && any) mx = std::max(mx, (double)sinks[h]);
                if (any)
                    for (int j = 0; j < c.ctx[s]; ++j) {
                        if (sc[j] == -INFINITY) continue;
                        const double w = std::exp(sc[j] - mx);
                        sum += w;
                        const int64_t kb = (((int64_t)bt[s * maxb + j / 16] * kvh + kh) * 16 + j % 16) * slot;
                        for (int d = 0; d < HD; ++d) acc[d] += w * kvf[kb + HD + d] * vd[s * kvh + kh];
                    }
                if (c.sink && any) sum += std::exp((double)sinks[h] - mx);
                for (int d = 0; d < HD; ++d) {
                    const double ref = sum > 0 ? acc[d] / sum : 0.0;
                    const float got = rad_bf16_to_f32(out[((size_t)tok * qh + h) * HD + d]);
                    if (std::isnan(got)) {
                        ++nan_out;
                        continue;
                    }
                    const double e = std::fabs(got - ref);
                    max_err = std::max(max_err, e);
                    max_ref = std::max(max_ref, std::fabs(ref));
                    se += e * e;
                    sr += ref * ref;
                    if (e > 1e-2 * std::max(c.vscale, std::fabs(ref)) + 4e-3 * std::fabs(ref)) ++bad;
                }
            }
    const double rel = std::sqrt(se / std::max(sr, 1e-30));
    const bool ok = bad == 0 && nan_out == 0 && rel < 5e-3;
    std::printf("%-44s rows %4d %s rel_l2 %.2e  max_abs %.2e  bad %ld  nan %ld  %s\n", c.name.c_str(), rows,
                launches > 1 ? "split" : emu_last_block == 512 ? "wmma " : "     ", rel, max_err, bad, nan_out,
                ok ? "PASS" : "FAIL");
    if (c.expect_wmma >= 0 && (emu_last_block == 512) != (c.expect_wmma == 1)) {
        std::printf("%-44s took the %s kernel, expected the %s one\n", c.name.c_str(),
                    emu_last_block == 512 ? "WMMA" : "scalar", c.expect_wmma ? "WMMA" : "scalar");
        return 1;
    }
    return ok ? 0 : 1;
}

}  /* namespace attn_test */
