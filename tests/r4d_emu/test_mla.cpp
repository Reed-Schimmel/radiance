/* Drives the MLA matrix row (r4d_mla.hip / halo_mla.hip, attend_matrix) through the SIMT emulator and checks
 * every output element against an f64 softmax over each row's own table. The cases put the paired
 * tile (eight heads of two neighbouring rows) on the tables it meets in serving: a prefill chunk
 * whose rows share one table, and rows past the DSA budget, where each row selects its own top
 * blocks and neighbours share most blocks but rarely a table position. The conflict counters
 * (RADIANCE_MLA_CONFLICT_STATS) show which of the two the pairing saw. Both pairings run on the
 * same operands: the union at the case's table width, the positional pairing on the table
 * widened past the union's lists (kUnionBlocks, 520 entries) with absent entries no row reaches.
 * The rows row (attend_rows, 64 heads of one row a workgroup) runs on its own cases, and a mixed
 * TP step runs both ways, split by heads over the matrix row and by rows over the rows row. */
#include "rad_abi.h"
#include "rad_plugin.h"
#include "emu_backend.h"
#include "emu_test_util.h"

#include <algorithm>
#include <cmath>
#if !defined(RAD_EMU_BACKEND_HALO)
#include <cstdint>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

extern "C" void EMU_SYM(mla_matrix_pin_form)(int form);
extern "C" void EMU_SYM(mla_matrix_stats)(unsigned long long* out);
extern "C" void EMU_SYM(mla_rows_pin_form)(int form);

namespace {

constexpr int D = 512, BS = 4, kUnionBlocks = 520;

enum class Fill { prefill, topk, ragged, repeat };

struct Case {
    std::string name;
    int rows, heads, blocks;
    Fill fill;
    int swaps = 0;            /* topk: blocks exchanged between neighbouring rows */
    int context = 0;          /* topk: tokens of the sequence the rows end */
    bool scratch = false;     /* lets the launcher split the history */
    int form = 0;             /* EMU_SYM(mla_matrix_pin_form) */
    int expect_second = -1;   /* positional pairing: 0 no second pass, 1 some, -1 either */
    /* Unsplit only: with scratch the widened table gives the positional run more splits. */
    bool bitwise_a = true; /* the union's request r equals the positional pairing's bit for bit */
    bool bitwise_all = false; /* both requests do (the tables agree position by position) */
    bool union_falls_back = false; /* the table is wider than the union's lists */
};

/* Tables as qsa_select emits them past its budget: for the queries at positions context-rows ..
 * context-1 of one sequence, each row the top blocks-1 of its complete blocks, the strictly higher
 * ones in block order and a short tie run after them, then the partial page. Row r's choice is row
 * r-1's with `swaps` members exchanged for non-members. Pages are a fixed shuffle of the blocks. */
void topk_tables(int rows, int blocks, int context, int swaps, std::mt19937& rng,
                 std::vector<int>& bt, std::vector<int>& len, int& pages) {
    const int topk = blocks - 1, universe = context / BS + 1, ties = std::min(4, topk);
    pages = universe;
    std::vector<int> page(universe);
    for (int i = 0; i < universe; ++i) page[i] = i;
    std::shuffle(page.begin(), page.end(), rng);
    std::vector<char> in(universe, 0);
    std::vector<int> members;
    auto tie_rank = [](int b) { return (uint32_t)b * 2654435761u ^ 0x9e3779b9u; };
    bt.assign((size_t)rows * blocks, -1);
    len.assign(rows, 0);
    for (int r = 0; r < rows; ++r) {
        const int p = context - rows + r, n = (p + 1) / BS;
        if (n <= topk) {
            for (int b = 0; b < n; ++b)
                if (!in[b]) {
                    in[b] = 1;
                    members.push_back(b);
                }
        } else {
            while ((int)members.size() < topk) {
                const int b = (int)(rng() % (unsigned)n);
                if (!in[b]) {
                    in[b] = 1;
                    members.push_back(b);
                }
            }
            for (int s = 0; s < swaps; ++s) {
                int add;
                do add = (int)(rng() % (unsigned)n);
                while (in[add]);
                const size_t drop = rng() % members.size();
                in[members[drop]] = 0;
                members[drop] = add;
                in[add] = 1;
            }
        }
        std::vector<int> order(members);
        std::sort(order.begin(), order.end());
        if (n > topk) {
            std::vector<int> tied(order);
            std::sort(tied.begin(), tied.end(),
                      [&](int a, int b) { return tie_rank(a) < tie_rank(b); });
            tied.resize(ties);
            std::sort(tied.begin(), tied.end());
            order.erase(std::remove_if(
                            order.begin(), order.end(),
                            [&](int b) { return std::binary_search(tied.begin(), tied.end(), b); }),
                        order.end());
            order.insert(order.end(), tied.begin(), tied.end());
        }
        int out = 0;
        for (int b : order) bt[(size_t)r * blocks + out++] = page[b];
        if ((p + 1) % BS) bt[(size_t)r * blocks + out++] = page[n];
        len[r] = out ? (out - 1) * BS + p % BS + 1 : 0;
    }
}

/* The case's page tables and visible lengths; returns the pages the cache holds. */
int fill_tables(const Case& c, std::mt19937& rng, std::vector<int>& bt, std::vector<int>& len) {
    const int M = c.rows, B = c.blocks;
    int pages = 0;
    if (c.fill == Fill::topk) {
        topk_tables(M, B, c.context, c.swaps, rng, bt, len, pages);
    } else if (c.fill == Fill::prefill) {
        /* one sequence, its rows the last M positions of the capacity, one table */
        pages = B + 1;
        bt.assign((size_t)M * B, -1);
        len.assign(M, 0);
        for (int r = 0; r < M; ++r) {
            for (int b = 0; b < B; ++b) bt[(size_t)r * B + b] = (b * 7 + 3) % pages;
            len[r] = B * BS - M + r + 1;
        }
    } else if (c.fill == Fill::repeat) {
        /* every page twice in a row's table and shifted by one entry from row to row, so a page
         * repeats within a table and between the pair */
        pages = M + B;
        bt.assign((size_t)M * B, -1);
        len.assign(M, 0);
        for (int r = 0; r < M; ++r) {
            for (int b = 0; b < B; ++b) bt[(size_t)r * B + b] = ((b + r) / 2 * 5) % pages;
            len[r] = B * BS - r % 3;
        }
    } else {
        /* every row its own scattered table, with holes and out-of-range pages */
        pages = M * B;
        bt.assign((size_t)M * B, -1);
        len.assign(M, 0);
        for (int r = 0; r < M; ++r) {
            for (int b = 0; b < B; ++b)
                bt[(size_t)r * B + b] = b % 17 == 3   ? -1
                                        : b % 19 == 5 ? pages + 3
                                                      : (b * 7 + r * 11) % pages;
            len[r] = r % 5 == 4 ? 0 : B * BS - 1 - r % 7;
        }
    }
    return pages;
}

using emu_test::tens;

/* An f64 softmax over each row's own table. */
std::vector<double> reference(int M, int H, int B, int pages, const std::vector<int>& bt,
                              const std::vector<int>& len, const std::vector<uint16_t>& qb,
                              const std::vector<uint16_t>& kvb, double scale) {
    std::vector<double> want((size_t)M * H * D);
    std::vector<double> sc;
    for (int r = 0; r < M; ++r)
        for (int h = 0; h < H; ++h) {
            const int live = std::min(std::max(len[r], 0), B * BS);
            sc.assign(live, -INFINITY);
            double mx = -INFINITY;
            auto row_of = [&](int j) -> const uint16_t* {
                const int pg = bt[(size_t)r * B + j / BS];
                return pg >= 0 && pg < pages ? &kvb[((size_t)pg * BS + j % BS) * D] : nullptr;
            };
            const uint16_t* qr = &qb[((size_t)r * H + h) * D];
            for (int j = 0; j < live; ++j) {
                const uint16_t* k = row_of(j);
                if (!k) continue;
                double dot = 0;
                for (int d = 0; d < D; ++d)
                    dot += (double)rad_bf16_to_f32(qr[d]) * rad_bf16_to_f32(k[d]);
                sc[j] = dot * scale;
                mx = std::max(mx, sc[j]);
            }
            std::vector<double> acc(D, 0.0);
            double sum = 0;
            for (int j = 0; j < live; ++j) {
                if (sc[j] == -INFINITY) continue;
                const double w = std::exp(sc[j] - mx);
                sum += w;
                const uint16_t* k = row_of(j);
                for (int d = 0; d < D; ++d) acc[d] += w * rad_bf16_to_f32(k[d]);
            }
            for (int d = 0; d < D; ++d)
                want[((size_t)r * H + h) * D + d] = sum > 0 ? acc[d] / sum : 0.0;
        }
    return want;
}

int run(const Case& c, std::mt19937& rng) {
    const int M = c.rows, H = c.heads, B = c.blocks;
    std::vector<int> bt, len;
    const int pages = fill_tables(c, rng, bt, len);
    std::normal_distribution<float> nrm(0.f, 1.f);
    std::vector<uint16_t> qb((size_t)M * H * D), kvb((size_t)pages * BS * D);
    for (auto& v : qb) v = rad_f32_to_bf16(0.25f * nrm(rng));
    for (auto& v : kvb) v = rad_f32_to_bf16(nrm(rng));
    std::vector<uint16_t> out((size_t)M * H * D, 0xffff);

    RadTensor t[5] = { tens(qb.data(), RAD_BF16, { M, H, D }),
                       tens(kvb.data(), RAD_BF16, { pages, 1, BS, D }),
                       tens(bt.data(), RAD_I32, { M, B }), tens(len.data(), RAD_I32, { M }),
                       tens(out.data(), RAD_BF16, { M, H, D }) };
    std::vector<RadParam> p;
    auto pi = [&](const char* k, long long v) {
        RadParam x{};
        x.key = k;
        x.kind = RAD_P_INT;
        x.ival = v;
        p.push_back(x);
    };
    auto pf = [&](const char* k, double v) {
        RadParam x{};
        x.key = k;
        x.kind = RAD_P_F64;
        x.dval = v;
        p.push_back(x);
    };
    pi("M", M);
    pi("latent_dim", D);
    pi("heads", H);
    pi("blocks", B);
    pi("block_size", BS);
    const double scale = 0.0625;
    pf("scale", scale);
    RadArgs a{};
    a.t = t;
    a.n_t = 5;
    a.p = p.data();
    a.n_p = (int)p.size();
    std::vector<char> scratch;
    if (c.scratch) {
        const int64_t need = EMU_RAD(mla_attn_matrix_scratch)(&a);
        scratch.assign((size_t)need + 16, 0);
        a.scratch = scratch.data() + ((16 - ((uintptr_t)scratch.data() & 15)) & 15);
        a.scratch_bytes = need;
    }

    const std::vector<double> want = reference(M, H, B, pages, bt, len, qb, kvb, scale);

    /* Both pairings on the same operands: the positional one, on the table widened past the
     * union's lists, and at the case's own width the launcher's choice, the union, which must
     * never take a second pass. A tile of 16 heads has no pairing and runs once. */
    const bool paired = H % 16 == 8;
    const int wide = std::max(B, kUnionBlocks + 1);
    std::vector<int> bt_wide((size_t)M * wide, -1);
    for (int r = 0; r < M; ++r)
        std::copy(bt.begin() + (size_t)r * B, bt.begin() + (size_t)(r + 1) * B,
                  bt_wide.begin() + (size_t)r * wide);
    std::vector<uint16_t> by_pos;
    int fails = 0;
    for (const char* pairing : { "pos", "union" }) {
        const bool by_page = !std::strcmp(pairing, "union");
        if (!paired && by_page) break;
        const bool widened = paired && !by_page;
        t[2] = widened ? tens(bt_wide.data(), RAD_I32, { M, wide })
                       : tens(bt.data(), RAD_I32, { M, B });
        p[3].ival = widened ? wide : B;
        std::fill(out.begin(), out.end(), 0xffff);
        unsigned long long stats[3];
        EMU_SYM(mla_matrix_stats)(stats);
        EMU_SYM(mla_matrix_pin_form)(c.form);
        const int rc = EMU_RAD(mla_attn_matrix)(&a, nullptr);
        EMU_SYM(mla_matrix_pin_form)(0);
        EMU_SYM(mla_matrix_stats)(stats);
        if (rc != RAD_OK) {
            std::printf("%-40s %-5s launch returned %d\n", c.name.c_str(), pairing, rc);
            ++fails;
            continue;
        }
        double max_err = 0;
        long bad = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            const float got = rad_bf16_to_f32(out[i]);
            const double e = std::fabs(got - want[i]);
            if (!std::isfinite(got) || e > 1e-5 + 0.008 * std::fabs(want[i])) ++bad;
            if (std::isfinite(got)) max_err = std::max(max_err, e);
        }
        bool ok = bad == 0;
        std::string note;
        if (!by_page) {
            by_pos = out;
            if (c.expect_second >= 0 && (stats[1] > 0) != (c.expect_second == 1)) {
                note +=
                    c.expect_second ? "  (expected a second pass)" : "  (expected no second pass)";
                ok = false;
            }
        } else {
            if ((stats[1] > 0) != c.union_falls_back) {
                note += c.union_falls_back ? "  (expected the positional fallback)"
                                           : "  (the union took a second pass)";
                ok = false;
            }
            /* Request r of each pair walks its own table in its own order, as the positional
             * pairing does, so at one split it must agree to the bit; r+1 sums in another order. */
            size_t first_diff_a = 0, diff_b = 0;
            double max_ab = 0;
            for (int r = 0; r < M; ++r)
                for (size_t i = (size_t)r * H * D; i < (size_t)(r + 1) * H * D; ++i) {
                    if (out[i] == by_pos[i]) continue;
                    if (r % 2 == 0)
                        ++first_diff_a;
                    else
                        ++diff_b;
                    max_ab = std::max(max_ab, (double)std::fabs(rad_bf16_to_f32(out[i]) -
                                                                rad_bf16_to_f32(by_pos[i])));
                }
            char buf[160];
            std::snprintf(buf, sizeof buf, "  vs pos: %zu/%zu differ (r/r+1), max abs %.2e",
                          first_diff_a, diff_b, max_ab);
            note += buf;
            if (c.bitwise_a && !c.scratch && first_diff_a) {
                note += "  (request r differs)";
                ok = false;
            }
            if (c.bitwise_all && !c.scratch && diff_b) {
                note += "  (request r+1 differs)";
                ok = false;
            }
        }
        std::printf("%-40s %-5s M %3d H %2d blocks %3d  passes %5llu raster %5llu second %5llu  "
                    "max_abs %.2e  bad %ld%s  %s\n",
                    c.name.c_str(), pairing, M, H, B, stats[0], stats[2], stats[1], max_err, bad,
                    note.c_str(), ok ? "PASS" : "FAIL");
        fails += !ok;
    }
    return fails;
}

/* The rows row (attend_rows): one query row and 64 heads a workgroup, as GLM's prefill runs MLA
 * split by rows. Each form against the f64 softmax and the forms bit for bit against each other
 * (the element-wise key load; 32 heads a workgroup, whose heads sum alike); unsplit, a run of the
 * rows against the same rows of the whole batch, since a rank computing its run must produce the
 * bytes the batch would. */
int run_rows(const Case& c, std::mt19937& rng) {
    const int M = c.rows, H = c.heads, B = c.blocks;
    std::vector<int> bt, len;
    const int pages = fill_tables(c, rng, bt, len);
    std::normal_distribution<float> nrm(0.f, 1.f);
    std::vector<uint16_t> qb((size_t)M * H * D), kvb((size_t)pages * BS * D);
    for (auto& v : qb) v = rad_f32_to_bf16(0.25f * nrm(rng));
    for (auto& v : kvb) v = rad_f32_to_bf16(nrm(rng));
    const double scale = 0.0625;
    const std::vector<double> want = reference(M, H, B, pages, bt, len, qb, kvb, scale);
    std::vector<char> scratch;
    auto launch = [&](int first, int rows, int form, std::vector<uint16_t>& out) {
        const size_t q0 = (size_t)first * H * D;
        RadTensor t[5] = { tens(qb.data() + q0, RAD_BF16, { rows, H, D }),
                           tens(kvb.data(), RAD_BF16, { pages, 1, BS, D }),
                           tens(bt.data() + (size_t)first * B, RAD_I32, { rows, B }),
                           tens(len.data() + first, RAD_I32, { rows }),
                           tens(out.data() + q0, RAD_BF16, { rows, H, D }) };
        RadParam p[6]{};
        const char* keys[5] = { "M", "latent_dim", "heads", "blocks", "block_size" };
        const long long vals[5] = { rows, D, H, B, BS };
        for (int i = 0; i < 5; ++i) {
            p[i].key = keys[i];
            p[i].kind = RAD_P_INT;
            p[i].ival = vals[i];
        }
        p[5].key = "scale";
        p[5].kind = RAD_P_F64;
        p[5].dval = scale;
        RadArgs a{};
        a.t = t;
        a.n_t = 5;
        a.p = p;
        a.n_p = 6;
        if (c.scratch) {
            const int64_t need = EMU_RAD(mla_attn_matrix_scratch)(&a);
            scratch.assign((size_t)need + 16, 0);
            a.scratch = scratch.data() + ((16 - ((uintptr_t)scratch.data() & 15)) & 15);
            a.scratch_bytes = need;
        }
        if (form < 0) return EMU_RAD(mla_attn_matrix)(&a, nullptr);
        EMU_SYM(mla_rows_pin_form)(form);
        const int rc = EMU_RAD(mla_attn_rows)(&a, nullptr);
        EMU_SYM(mla_rows_pin_form)(0);
        return rc;
    };
    int fails = 0;
    std::vector<uint16_t> rule;
    for (int form : { 3, 1, 2, 0 }) {
        std::vector<uint16_t> out((size_t)M * H * D, 0xffff);
        const int rc = launch(0, M, form, out);
        if (rc != RAD_OK) {
            std::printf("%-40s form %d launch returned %d  FAIL\n", c.name.c_str(), form, rc);
            ++fails;
            continue;
        }
        double max_err = 0;
        long bad = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            const float got = rad_bf16_to_f32(out[i]);
            const double e = std::fabs(got - want[i]);
            if (!std::isfinite(got) || e > 1e-5 + 0.008 * std::fabs(want[i])) ++bad;
            if (std::isfinite(got)) max_err = std::max(max_err, e);
        }
        bool ok = bad == 0;
        std::string note;
        /* A split follows the workgroup count, which 32 heads a workgroup doubles; under 32 rows
         * the rule is the matrix row's kernel. */
        if (form == 3)
            rule = out;
        else if (form == 0 && M < 32) {
            std::vector<uint16_t> matrix((size_t)M * H * D, 0xffff);
            const int mrc = launch(0, M, -1, matrix);
            if (mrc != RAD_OK || matrix != out) {
                note = "  (the rule under 32 rows is not the matrix row)";
                ok = false;
            }
        } else if ((form == 1 || !c.scratch) && out != rule) {
            note = "  (differs from form 3)";
            ok = false;
        }
        std::printf("%-40s form %d M %3d H %2d blocks %3d  max_abs %.2e  bad %ld%s  %s\n",
                    c.name.c_str(), form, M, H, B, max_err, bad, note.c_str(), ok ? "PASS" : "FAIL");
        fails += !ok;
    }
    if (!c.scratch && M >= 3 && !rule.empty()) {
        std::vector<uint16_t> out((size_t)M * H * D, 0xffff);
        const int rc = launch(1, M - 2, 3, out);
        bool same = rc == RAD_OK, untouched = true;
        for (int r = 0; r < M; ++r)
            for (size_t i = (size_t)r * H * D; i < (size_t)(r + 1) * H * D; ++i) {
                if (r == 0 || r == M - 1)
                    untouched = untouched && out[i] == 0xffff;
                else
                    same = same && out[i] == rule[i];
            }
        std::printf("%-40s rows 1..%d alone: %s, rows outside %s  %s\n", c.name.c_str(), M - 2,
                    same ? "bit-identical to the batch" : "DIFFER from the batch",
                    untouched ? "untouched" : "WRITTEN", same && untouched ? "PASS" : "FAIL");
        fails += !(same && untouched);
    }
    return fails;
}

/* A TP step's attention both ways on one operand set: by heads, each of `world` ranks running
 * the matrix row on its heads of every row (views into the whole [T, 64, 512]), and by rows, each
 * rank the rows row on its run of ceil(T / world) rows with every head, the last run short. The
 * step mixes what a step batch carries, decode rows first: single-row decodes on scattered tables,
 * a verify window of four rows on one table, then a prefill continuing past the DSA budget and a
 * fresh prompt's first chunk. Both forms against the f64 softmax; how far apart they are is
 * printed. */
int run_split(const char* name, int world, int fresh_rows, std::mt19937& rng) {
    constexpr int H = 64, B = 65;
    std::vector<int> bt, len;
    int pages = 0;
    auto append = [&](const std::vector<int>& t, const std::vector<int>& l, int segment_pages) {
        for (int v : t) bt.push_back(v >= 0 ? v + pages : v);
        len.insert(len.end(), l.begin(), l.end());
        pages += segment_pages;
    };
    {   /* three decodes, each its own table with holes */
        std::vector<int> t((size_t)3 * B), l(3);
        for (int r = 0; r < 3; ++r) {
            for (int b = 0; b < B; ++b) t[(size_t)r * B + b] = b % 13 == 5 ? -1 : (b * 5 + r * 17) % (3 * B);
            l[r] = B * BS - 1 - 3 * r;
        }
        append(t, l, 3 * B);
    }
    {   /* a verify window: four rows of one sequence on one table */
        std::vector<int> t((size_t)4 * B), l(4);
        for (int r = 0; r < 4; ++r) {
            for (int b = 0; b < B; ++b) t[(size_t)r * B + b] = (b * 3 + 1) % B;
            l[r] = B * BS - 4 + r + 1;
        }
        append(t, l, B);
    }
    {   /* a prefill past the DSA budget: every row its own top blocks */
        std::vector<int> t, l;
        int segment = 0;
        topk_tables(23, B, 1200, 4, rng, t, l, segment);
        append(t, l, segment);
    }
    {   /* a fresh prompt's chunk: causal on one table, rows starting at position 0 */
        std::vector<int> t((size_t)fresh_rows * B, -1), l(fresh_rows);
        for (int r = 0; r < fresh_rows; ++r) {
            for (int b = 0; b <= r / BS && b < B; ++b) t[(size_t)r * B + b] = b;
            l[r] = r + 1;
        }
        append(t, l, B);
    }
    const int T = (int)len.size();
    std::normal_distribution<float> nrm(0.f, 1.f);
    std::vector<uint16_t> qb((size_t)T * H * D), kvb((size_t)pages * BS * D);
    for (auto& v : qb) v = rad_f32_to_bf16(0.25f * nrm(rng));
    for (auto& v : kvb) v = rad_f32_to_bf16(nrm(rng));
    const double scale = 0.0625;
    const std::vector<double> want = reference(T, H, B, pages, bt, len, qb, kvb, scale);
    auto launch = [&](bool by_rows, int first, int rows, int h0, int heads,
                      std::vector<uint16_t>& out) {
        const size_t at = ((size_t)first * H + h0) * D;
        RadTensor t[5] = { tens(qb.data() + at, RAD_BF16, { rows, heads, D }),
                           tens(kvb.data(), RAD_BF16, { pages, 1, BS, D }),
                           tens(bt.data() + (size_t)first * B, RAD_I32, { rows, B }),
                           tens(len.data() + first, RAD_I32, { rows }),
                           tens(out.data() + at, RAD_BF16, { rows, heads, D }) };
        t[0].stride[0] = t[4].stride[0] = (int64_t)H * D;
        RadParam p[6]{};
        const char* keys[5] = { "M", "latent_dim", "heads", "blocks", "block_size" };
        const long long vals[5] = { rows, D, heads, B, BS };
        for (int i = 0; i < 5; ++i) {
            p[i].key = keys[i];
            p[i].kind = RAD_P_INT;
            p[i].ival = vals[i];
        }
        p[5].key = "scale";
        p[5].kind = RAD_P_F64;
        p[5].dval = scale;
        RadArgs a{};
        a.t = t;
        a.n_t = 5;
        a.p = p;
        a.n_p = 6;
        if (!by_rows) return EMU_RAD(mla_attn_matrix)(&a, nullptr);
        /* Runs this short take the matrix kernel by rule; the rows kernel is what is under test. */
        EMU_SYM(mla_rows_pin_form)(3);
        const int rc = EMU_RAD(mla_attn_rows)(&a, nullptr);
        EMU_SYM(mla_rows_pin_form)(0);
        return rc;
    };
    std::vector<uint16_t> heads_out((size_t)T * H * D, 0xffff), rows_out((size_t)T * H * D, 0xffff);
    const int per_heads = H / world, run = (T + world - 1) / world;
    int fails = 0;
    /* What each rank's run buffer holds after its rows: written through the same launches into
     * the plane at the run's rows, then copied out as the all_gather moves it, rank r's run of
     * `run` rows to rows [r * run, (r + 1) * run) of a [world * run] output. */
    std::vector<uint16_t> gathered((size_t)world * run * H * D, 0xffff);
    for (int rank = 0; rank < world; ++rank) {
        fails += launch(false, 0, T, rank * per_heads, per_heads, heads_out) != RAD_OK;
        const int first = rank * run, n = std::min(run, T - first);
        if (n > 0) fails += launch(true, first, n, 0, H, rows_out) != RAD_OK;
        std::vector<uint16_t> part((size_t)run * H * D, 0xeeee);
        for (int r = 0; r < n; ++r)
            std::copy(rows_out.begin() + (size_t)(first + r) * H * D,
                      rows_out.begin() + (size_t)(first + r + 1) * H * D,
                      part.begin() + (size_t)r * H * D);
        std::copy(part.begin(), part.end(), gathered.begin() + (size_t)rank * run * H * D);
    }
    bool placed = true;
    for (size_t i = 0; i < (size_t)T * H * D; ++i) placed = placed && gathered[i] == rows_out[i];
    if (!placed) {
        std::printf("%-40s the gathered runs do not land on their rows  FAIL\n", name);
        ++fails;
    }
    long bad[2] = { 0, 0 };
    double max_err[2] = { 0, 0 }, apart = 0;
    for (size_t i = 0; i < want.size(); ++i) {
        const float got[2] = { rad_bf16_to_f32(heads_out[i]), rad_bf16_to_f32(rows_out[i]) };
        for (int f = 0; f < 2; ++f) {
            const double e = std::fabs(got[f] - want[i]);
            if (!std::isfinite(got[f]) || e > 1e-5 + 0.008 * std::fabs(want[i])) ++bad[f];
            if (std::isfinite(got[f])) max_err[f] = std::max(max_err[f], e);
        }
        apart = std::max(apart, (double)std::fabs(got[0] - got[1]));
    }
    const bool ok = !fails && !bad[0] && !bad[1];
    std::printf("%-40s T %3d world %d run %2d last %2d  heads max_abs %.2e bad %ld  rows max_abs "
                "%.2e bad %ld  apart %.2e  %s\n",
                name, T, world, run, T - (world - 1) * run, max_err[0], bad[0], max_err[1], bad[1],
                apart, ok ? "PASS" : "FAIL");
    return !ok;
}

/* The head form against the row form, row by row and bit by bit, on a TP8 prefill chunk past the
 * DSA budget: the head form is the paired union tile (eight heads of rows 2i and 2i+1), the row
 * form's two kernels are the 16-head matrix tile (EMU_SYM(mla_rows_pin_form)(4)) and the rows kernel.
 * The union's first row of a pair walks its own table in its own order, as the 16-head tile does,
 * so it must agree to the bit; the second row and the rows kernel sum in other orders, within
 * rounding. Printed: rows bit-identical, elements differing, and the largest step in bf16 units. */
int run_rowwise(std::mt19937& rng) {
    constexpr int H = 64, B = 65, M = 16;
    std::vector<int> bt, len;
    int pages = 0;
    topk_tables(M, B, 1200, 16, rng, bt, len, pages);
    std::normal_distribution<float> nrm(0.f, 1.f);
    std::vector<uint16_t> qb((size_t)M * H * D), kvb((size_t)pages * BS * D);
    for (auto& v : qb) v = rad_f32_to_bf16(0.25f * nrm(rng));
    for (auto& v : kvb) v = rad_f32_to_bf16(nrm(rng));
    auto launch = [&](int kernel, int h0, int heads, std::vector<uint16_t>& out) {
        RadTensor t[5] = { tens(qb.data() + (size_t)h0 * D, RAD_BF16, { M, heads, D }),
                           tens(kvb.data(), RAD_BF16, { pages, 1, BS, D }),
                           tens(bt.data(), RAD_I32, { M, B }), tens(len.data(), RAD_I32, { M }),
                           tens(out.data() + (size_t)h0 * D, RAD_BF16, { M, heads, D }) };
        t[0].stride[0] = t[4].stride[0] = (int64_t)H * D;
        RadParam p[6]{};
        const char* keys[5] = { "M", "latent_dim", "heads", "blocks", "block_size" };
        const long long vals[5] = { M, D, heads, B, BS };
        for (int i = 0; i < 5; ++i) {
            p[i].key = keys[i];
            p[i].kind = RAD_P_INT;
            p[i].ival = vals[i];
        }
        p[5].key = "scale";
        p[5].kind = RAD_P_F64;
        p[5].dval = 0.0625;
        RadArgs a{};
        a.t = t;
        a.n_t = 5;
        a.p = p;
        a.n_p = 6;
        if (kernel < 2) return EMU_RAD(mla_attn_matrix)(&a, nullptr);
        EMU_SYM(mla_rows_pin_form)(3);
        const int rc = EMU_RAD(mla_attn_rows)(&a, nullptr);
        EMU_SYM(mla_rows_pin_form)(0);
        return rc;
    };
    std::vector<uint16_t> head((size_t)M * H * D), m16((size_t)M * H * D), rows((size_t)M * H * D);
    int rc = 0;
    for (int r = 0; r < 8; ++r) rc |= launch(0, r * 8, 8, head);
    rc |= launch(1, 0, H, m16);
    rc |= launch(2, 0, H, rows);
    auto ord = [](uint16_t h) { return (h & 0x8000) ? -(int)(h & 0x7fff) : (int)h; };
    int fails = rc != RAD_OK;
    for (const auto& [name, got] : { std::pair<const char*, const std::vector<uint16_t>*>{
                                         "16-head tile", &m16 },
                                     { "rows kernel", &rows } }) {
        int same_even = 0, same_odd = 0, max_ulp = 0;
        long diff = 0;
        double max_abs = 0;
        for (size_t i = 0; i < head.size(); ++i)
            max_abs = std::max(max_abs, (double)std::fabs(rad_bf16_to_f32((*got)[i]) -
                                                          rad_bf16_to_f32(head[i])));
        for (int r = 0; r < M; ++r) {
            bool same = true;
            for (size_t i = (size_t)r * H * D; i < (size_t)(r + 1) * H * D; ++i) {
                const int u = std::abs(ord((*got)[i]) - ord(head[i]));
                same = same && !u;
                diff += u != 0;
                max_ulp = std::max(max_ulp, u);
            }
            (r % 2 ? same_odd : same_even) += same;
        }
        /* The 16-head tile must give the union's first rows bit for bit. */
        const bool ok = std::strcmp(name, "16-head tile") || same_even == M / 2;
        std::printf("rowwise: %-12s vs head form (union pairs): rows bit-identical %d/%d first, "
                    "%d/%d second of a pair; %ld of %d elements differ, at most %d bf16 steps, "
                    "max abs %.2e  %s\n",
                    name, same_even, M / 2, same_odd, M / 2, diff, M * H * D, max_ulp, max_abs,
                    ok ? "PASS" : "FAIL");
        fails += !ok;
    }
    return fails;
}

/* The launcher prints the running totals every 1024th counted launch and must leave them
 * standing: 1024 one-chunk launches of a pair, then the hook reads exactly 1024 passes. */
int periodic_report() {
    std::vector<uint16_t> q(2 * 8 * D, 0x3f80), kv(4 * BS * D, 0x3f80), out(2 * 8 * D);
    std::vector<int> bt = { 0, 1 }, len = { 4, 3 };
    RadTensor t[5]{};
    auto set = [](RadTensor& x, void* p, uint32_t dt, std::vector<int64_t> shape) {
        x.data = p;
        x.dtype = dt;
        x.rank = (uint32_t)shape.size();
        int64_t st = 1;
        for (int i = (int)shape.size() - 1; i >= 0; --i) {
            x.shape[i] = shape[i];
            x.stride[i] = st;
            st *= shape[i];
        }
    };
    set(t[0], q.data(), RAD_BF16, { 2, 8, D });
    set(t[1], kv.data(), RAD_BF16, { 4, 1, BS, D });
    set(t[2], bt.data(), RAD_I32, { 2, 1 });
    set(t[3], len.data(), RAD_I32, { 2 });
    set(t[4], out.data(), RAD_BF16, { 2, 8, D });
    RadParam p[6]{};
    const char* keys[5] = { "M", "latent_dim", "heads", "blocks", "block_size" };
    const long long vals[5] = { 2, D, 8, 1, BS };
    for (int i = 0; i < 5; ++i) {
        p[i].key = keys[i];
        p[i].kind = RAD_P_INT;
        p[i].ival = vals[i];
    }
    p[5].key = "scale";
    p[5].kind = RAD_P_F64;
    p[5].dval = 0.0625;
    RadArgs a{};
    a.t = t;
    a.n_t = 5;
    a.p = p;
    a.n_p = 6;
    unsigned long long stats[3];
    EMU_SYM(mla_matrix_stats)(stats);
    for (int i = 0; i < 1024; ++i)
        if (EMU_RAD(mla_attn_matrix)(&a, nullptr) != RAD_OK) {
            std::printf("periodic report: launch failed\n");
            return 1;
        }
    EMU_SYM(mla_matrix_stats)(stats);
    const bool ok = stats[0] == 1024 && stats[2] == 1024 && stats[1] == 0;
    std::printf("periodic report: %llu passes over %llu raster chunks after 1024 launches  %s\n",
                stats[0], stats[2], ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

#if !defined(RAD_EMU_BACKEND_HALO)
/* The paged op's prefill row (r4d_rad_mla_attn_paged_tile, attend_paged_tile): sixteen query rows
 * and one head a workgroup, one key load serving the tile. Against an f64 softmax over each row's
 * live span, with the store's gate roundings, and on the same operands against the decode row;
 * both must hold every element to the matrix row's bound. The cases gather short sequences into
 * one tile (a pass a sequence), histories shorter than their queries (rows with no live token),
 * a block size a chunk does not align to, a hole in a table, and a cache with a gap between its
 * rows that drops the kernel to the element load. Under the tile's M floor the launch must
 * refuse and write nothing, and the decode row still serves the same operands. */
int run_paged_tile(const char* name, int heads, int bs, const std::vector<int>& qlen,
                   const std::vector<int>& used, bool gated, bool gap, std::mt19937& rng) {
    constexpr int RD = 64, W = D + RD, kTileFloor = 64;
    const int S = (int)qlen.size(), rs = W + (gap ? 1 : 0);
    int M = 0, bmax = 0, pages = 0;
    for (int s = 0; s < S; ++s) {
        M += qlen[s];
        bmax = std::max(bmax, (used[s] + bs - 1) / bs);
        pages += (used[s] + bs - 1) / bs;
    }
    std::normal_distribution<float> nrm(0.f, 1.f);
    std::vector<uint16_t> kvb((size_t)pages * bs * rs), qb((size_t)M * heads * D),
        rb((size_t)M * heads * RD), gb((size_t)M * heads);
    for (auto& v : qb) v = rad_f32_to_bf16(0.25f * nrm(rng));
    for (auto& v : rb) v = rad_f32_to_bf16(0.25f * nrm(rng));
    for (auto& v : gb) v = rad_f32_to_bf16(nrm(rng));
    for (int p = 0; p < pages; ++p)
        for (int r = 0; r < bs; ++r)
            for (int c = 0; c < W; ++c)
                kvb[(size_t)p * bs * rs + (size_t)r * rs + c] =
                    rad_f32_to_bf16(nrm(rng) / 3.0f);
    std::vector<int> page(pages);
    for (int i = 0; i < pages; ++i) page[i] = i;
    std::shuffle(page.begin(), page.end(), rng);
    std::vector<int> bt((size_t)S * bmax, -1), su(used), cu(S + 1);
    int nextpage = 0;
    for (int s = 0; s < S; ++s) {
        for (int b = 0; b < (used[s] + bs - 1) / bs; ++b) {
            int v = page[nextpage++];
            if (s == S - 1 && b == 1 && used[s] > 2 * bs) v = -1;
            bt[(size_t)s * bmax + b] = v;
        }
        cu[s] = s ? cu[s - 1] + qlen[s - 1] : 0;
    }
    cu[S] = M;
    auto launch = [&](int (*fn)(const RadArgs*, RadStream), std::vector<uint16_t>& out) {
        RadTensor t[8] = { tens(qb.data(), RAD_BF16, { M, heads, D }),
                           tens(rb.data(), RAD_BF16, { M, heads, RD }),
                           tens(kvb.data(), RAD_BF16, { pages, 1, bs, W }),
                           tens(bt.data(), RAD_I32, { S, bmax }),
                           tens(su.data(), RAD_I32, { S }),
                           tens(cu.data(), RAD_I32, { S + 1 }),
                           gated ? tens(gb.data(), RAD_BF16, { M, heads }) : RadTensor{},
                           tens(out.data(), RAD_BF16, { M, heads, D }) };
        if (gap) {
            t[2].stride[2] = rs;
            t[2].stride[0] = (int64_t)bs * rs;
        }
        RadParam p[6]{};
        const char* keys[5] = { "M", "heads", "latent_dim", "rope_dim", "block_size" };
        const long long vals[5] = { M, heads, D, RD, bs };
        for (int i = 0; i < 5; ++i) {
            p[i].key = keys[i];
            p[i].kind = RAD_P_INT;
            p[i].ival = vals[i];
        }
        p[5].key = "scale";
        p[5].kind = RAD_P_F64;
        p[5].dval = 1.0 / std::sqrt(192.0);
        RadArgs a{};
        a.t = t;
        a.n_t = 8;
        a.p = p;
        a.n_p = 6;
        if (fn == r4d_rad_mla_attn_paged) {
            const int64_t need = r4d_rad_mla_attn_paged_scratch(&a);
            if (need < 0) return (int)need;
            std::vector<char> scratch((size_t)need + 16, 0);
            a.scratch = scratch.data() + ((16 - ((uintptr_t)scratch.data() & 15)) & 15);
            a.scratch_bytes = need;
            return fn(&a, nullptr);
        }
        return fn(&a, nullptr);
    };
    auto f32 = [](uint16_t h) { return rad_bf16_to_f32(h); };
    auto bf16 = [&](float v) { return rad_f32_to_bf16(v); };
    const double scale = 1.0 / std::sqrt(192.0);
    /* The f64 softmax over each row's live span, closed with paged_store's roundings. An absent
     * page scores minus infinity, as the kernels mask it. */
    std::vector<double> want((size_t)M * heads * D);
    for (int r = 0; r < M; ++r) {
        int s = 0;
        while (s + 1 < S && cu[s + 1] <= r) ++s;
        const int i = r - cu[s], ql = cu[s + 1] - cu[s];
        const int livelen = std::min(std::max(used[s] - ql + i + 1, 0), bmax * bs);
        for (int h = 0; h < heads; ++h) {
            const uint16_t* qrow = qb.data() + ((size_t)r * heads + h) * D;
            const uint16_t* rrow = rb.data() + ((size_t)r * heads + h) * RD;
            std::vector<double> sc(livelen > 0 ? livelen : 1, -INFINITY);
            double mx = -INFINITY;
            for (int t = 0; t < livelen; ++t) {
                const int pageid = bt[(size_t)s * bmax + t / bs];
                if (pageid < 0 || pageid >= pages) continue;
                const uint16_t* key = kvb.data() + ((size_t)pageid * bs + t % bs) * rs;
                double dot = 0;
                for (int c = 0; c < D; ++c) dot += (double)f32(qrow[c]) * f32(key[c]);
                for (int c = 0; c < RD; ++c)
                    dot += (double)f32(rrow[c]) * f32(key[D + c]);
                mx = std::max(mx, sc[(size_t)t] = dot * scale);
            }
            double den = 0;
            std::vector<double> p(livelen > 0 ? livelen : 1, 0.0);
            for (int t = 0; t < livelen; ++t)
                if (std::isfinite(sc[(size_t)t])) {
                    p[(size_t)t] = std::exp(sc[(size_t)t] - mx);
                    den += p[(size_t)t];
                }
            float g = 1.0f;
            if (gated)
                g = f32(bf16(
                    1.0f / (1.0f + (float)std::exp((double)-f32(gb[(size_t)r * heads + h])))));
            for (int c = 0; c < D; ++c) {
                double acc = 0;
                for (int t = 0; t < livelen; ++t) {
                    const int pageid = bt[(size_t)s * bmax + t / bs];
                    if (pageid < 0 || pageid >= pages) continue;
                    acc += p[(size_t)t] * (double)f32(kvb[((size_t)pageid * bs + t % bs) * rs + c]);
                }
                const long at = ((long)r * heads + h) * D + c;
                float v = den > 0 ? (float)(acc / den) : 0.0f;
                if (gated) v = f32(bf16(v)) * g;
                want[(size_t)at] = (double)f32(bf16(v));
            }
        }
    }
    std::vector<uint16_t> tile((size_t)M * heads * D, 0xffff), decode(tile.size(), 0xffff);
    const int rt = launch(r4d_rad_mla_attn_paged_tile, tile);
    const bool refusal = M < kTileFloor;
    if ((rt == RAD_OK) == refusal) {
        std::printf("%-40s %s returned %d at M %d  FAIL\n", name,
                   refusal ? "the row under its floor" : "the row", rt, M);
        return 1;
    }
    /* Writing beyond the refused launch or past M shows in the untouched marks. */
    const int rd = launch(r4d_rad_mla_attn_paged, decode);
    if (rd != RAD_OK) {
        std::printf("%-40s decode row returned %d  FAIL\n", name, rd);
        return 1;
    }
    /* The op's device family holds a row to 0.002 + 0.008|want| against its oracle
     * (r4d_selftest, mla_paged_check). The gate multiplies the answer after the softmax, so it
     * scales the bound's relative term down while the arithmetic's error is already formed; the
     * ungated cases land inside the matrix row's tighter 1e-5 bound. */
    auto bad_vs = [&](const std::vector<uint16_t>& out) {
        double max_err = 0;
        long bad = 0;
        for (size_t i = 0; i < out.size(); ++i) {
            if (out[i] == 0xffff) {
                ++bad;
                continue;
            }
            const float got = rad_bf16_to_f32(out[i]);
            const double e = std::fabs(got - want[i]);
            if (!std::isfinite(got) || e > 2e-3 + 0.008 * std::fabs(want[i])) ++bad;
            if (std::isfinite(got)) max_err = std::max(max_err, e);
        }
        return std::pair<long, double>{ bad, max_err };
    };
    if (refusal) {
        long untouched = 0;
        for (uint16_t v : tile) untouched += v == 0xffff;
        const bool ok = untouched == (long)tile.size();
        std::printf("%-40s M %3d under the floor: %ld/%zu written, decode row serves  %s\n", name, M,
                    (long)tile.size() - untouched, tile.size(), ok ? "PASS" : "FAIL");
        if (!ok) return 1;
        const auto [db, de] = bad_vs(decode);
        const bool d_ok = db == 0;
        std::printf("%-40s decode row vs f64 reference: %ld bad, max %.2e  %s\n", name, db, de,
                    d_ok ? "PASS" : "FAIL");
        return d_ok ? 0 : 1;
    }
    int fails = 0;
    for (const auto& [what, out] : { std::pair<const char*, const std::vector<uint16_t>*>{
                                        "tile", &tile },
                                    { "decode", &decode } }) {
        const auto [bad, max_err] = bad_vs(*out);
        const bool ok = bad == 0;
        fails += !ok;
        std::printf("%-40s %-6s bs %2d H %2d M %3d: %ld bad of %zu, max %.2e  %s\n", name, what,
                    bs, heads, M, bad, out->size(), max_err, ok ? "PASS" : "FAIL");
    }
    return fails;
}

/* mla_attn_paged (Ling-3.0's MLA) under speculation: the k + 1 rows of a verify, launched
 * together, against k + 1 single-row decodes at the same positions, each with the table its own
 * step carries and scratch as the hook sizes it. Greedy output equals the run without
 * speculation only if they agree bit for bit; a split taken from the launch's rows (16, 16 and
 * 11 ways at eight heads for one, two and three rows) or from its longest table does not. */
int run_paged_verify(int heads, int context, std::mt19937& rng) {
    constexpr int PB = 16, RD = 64, W = D + RD, kMaxRows = 32;
    const int pages = (context + kMaxRows + PB - 1) / PB;
    std::normal_distribution<float> nrm(0.f, 1.f);
    std::vector<uint16_t> kvb((size_t)pages * PB * W), qb((size_t)kMaxRows * heads * D),
        rb((size_t)kMaxRows * heads * RD), gb((size_t)kMaxRows * heads);
    for (auto& v : kvb) v = rad_f32_to_bf16(nrm(rng));
    for (auto& v : qb) v = rad_f32_to_bf16(0.25f * nrm(rng));
    for (auto& v : rb) v = rad_f32_to_bf16(0.25f * nrm(rng));
    for (auto& v : gb) v = rad_f32_to_bf16(nrm(rng));
    std::vector<int> page(pages);
    for (int i = 0; i < pages; ++i) page[i] = i;
    std::shuffle(page.begin(), page.end(), rng);
    /* Rows [row0, row0 + rows) of one sequence whose context after the step is `used`. */
    auto launch = [&](int row0, int rows, int used, std::vector<uint16_t>& out) {
        const int blocks = (used + PB - 1) / PB;
        std::vector<int> bt(page.begin(), page.begin() + blocks), su = { used }, cu = { 0, rows };
        RadTensor t[8] = { tens(qb.data() + (size_t)row0 * heads * D, RAD_BF16, { rows, heads, D }),
                           tens(rb.data() + (size_t)row0 * heads * RD, RAD_BF16,
                                { rows, heads, RD }),
                           tens(kvb.data(), RAD_BF16, { pages, 1, PB, W }),
                           tens(bt.data(), RAD_I32, { 1, blocks }),
                           tens(su.data(), RAD_I32, { 1 }),
                           tens(cu.data(), RAD_I32, { 2 }),
                           tens(gb.data() + (size_t)row0 * heads, RAD_BF16, { rows, heads }),
                           tens(out.data() + (size_t)row0 * heads * D, RAD_BF16,
                                { rows, heads, D }) };
        RadParam p[6]{};
        const char* keys[5] = { "M", "heads", "latent_dim", "rope_dim", "block_size" };
        const long long vals[5] = { rows, heads, D, RD, PB };
        for (int i = 0; i < 5; ++i) {
            p[i].key = keys[i];
            p[i].kind = RAD_P_INT;
            p[i].ival = vals[i];
        }
        p[5].key = "scale";
        p[5].kind = RAD_P_F64;
        p[5].dval = 1.0 / std::sqrt(192.0);
        RadArgs a{};
        a.t = t;
        a.n_t = 8;
        a.p = p;
        a.n_p = 6;
        const int64_t need = r4d_rad_mla_attn_paged_scratch(&a);
        if (need < 0) return (int)need;
        std::vector<char> scratch((size_t)need + 16, 0);
        a.scratch = scratch.data() + ((16 - ((uintptr_t)scratch.data() & 15)) & 15);
        a.scratch_bytes = need;
        return r4d_rad_mla_attn_paged(&a, nullptr);
    };
    int fails = 0;
    for (int rows : { 2, 3, 4, 5, 8, kMaxRows }) {
        std::vector<uint16_t> verify((size_t)rows * heads * D), single(verify.size());
        int rc = launch(0, rows, context + rows, verify);
        for (int i = 0; i < rows && rc == RAD_OK; ++i) rc = launch(i, 1, context + i + 1, single);
        int same = 0;
        for (int i = 0; i < rows; ++i)
            same += !std::memcmp(&verify[(size_t)i * heads * D], &single[(size_t)i * heads * D],
                                 (size_t)heads * D * 2);
        const bool ok = rc == RAD_OK && same == rows;
        std::printf("paged verify: %2d heads, context %4d, %2d rows: %2d/%2d rows equal the "
                    "single-row decode bit for bit  %s\n",
                    heads, context, rows, same, rows, ok ? "PASS" : "FAIL");
        fails += !ok;
    }
    return fails;
}

/* The E4M3-cache twins (r4d_rad_mla_attn*_fp8kv): every E4M3 value is a bf16, so each kernel form
 * on a cache of codes must give the bytes its bf16 instance gives on the same cache decoded to
 * bf16. Each launcher also refuses the other cache dtype. */
int run_fp8kv(const Case& c, std::mt19937& rng) {
    const int M = c.rows, H = c.heads, B = c.blocks;
    std::vector<int> bt, len;
    const int pages = fill_tables(c, rng, bt, len);
    std::normal_distribution<float> nrm(0.f, 1.f);
    std::vector<uint16_t> qb((size_t)M * H * D), kvb((size_t)pages * BS * D);
    std::vector<uint8_t> kv8(kvb.size());
    for (auto& v : qb) v = rad_f32_to_bf16(0.25f * nrm(rng));
    for (size_t i = 0; i < kv8.size(); ++i) {
        /* Codes over most exponents, subnormals included. */
        const float x = nrm(rng);
        kv8[i] = rad_f32_to_fp8e4m3(x * x * x * 4.0f);
        kvb[i] = rad_f32_to_bf16(rad_fp8e4m3_to_f32(kv8[i]));
        if (rad_bf16_to_f32(kvb[i]) != rad_fp8e4m3_to_f32(kv8[i])) {
            std::printf("%-40s E4M3 code %u is not a bf16  FAIL\n", c.name.c_str(), kv8[i]);
            return 1;
        }
    }
    std::vector<char> scratch;
    typedef int (*Launch)(const RadArgs*, RadStream);
    auto launch = [&](Launch fn, bool fp8, std::vector<uint16_t>& out) {
        RadTensor t[5] = { tens(qb.data(), RAD_BF16, { M, H, D }),
                           fp8 ? tens(kv8.data(), RAD_F8E4M3, { pages, 1, BS, D })
                               : tens(kvb.data(), RAD_BF16, { pages, 1, BS, D }),
                           tens(bt.data(), RAD_I32, { M, B }), tens(len.data(), RAD_I32, { M }),
                           tens(out.data(), RAD_BF16, { M, H, D }) };
        RadParam p[6]{};
        const char* keys[5] = { "M", "latent_dim", "heads", "blocks", "block_size" };
        const long long vals[5] = { M, D, H, B, BS };
        for (int i = 0; i < 5; ++i) {
            p[i].key = keys[i];
            p[i].kind = RAD_P_INT;
            p[i].ival = vals[i];
        }
        p[5].key = "scale";
        p[5].kind = RAD_P_F64;
        p[5].dval = 0.0625;
        RadArgs a{};
        a.t = t;
        a.n_t = 5;
        a.p = p;
        a.n_p = 6;
        if (c.scratch) {
            const int64_t need = r4d_rad_mla_attn_matrix_scratch(&a);
            scratch.assign((size_t)need + 16, 0);
            a.scratch = scratch.data() + ((16 - ((uintptr_t)scratch.data() & 15)) & 15);
            a.scratch_bytes = need;
        }
        return fn(&a, nullptr);
    };
    struct Form {
        const char* name;
        Launch bf16, fp8;
        void (*pin)(int);
        int form;
    };
    std::vector<Form> forms = { { "wave", r4d_rad_mla_attn, r4d_rad_mla_attn_fp8kv, nullptr, 0 } };
    if (H % 8 == 0) {
        forms.push_back({ "matrix", r4d_rad_mla_attn_matrix, r4d_rad_mla_attn_matrix_fp8kv,
                          r4d_mla_matrix_pin_form, 0 });
        forms.push_back({ "matrix, element load", r4d_rad_mla_attn_matrix,
                          r4d_rad_mla_attn_matrix_fp8kv, r4d_mla_matrix_pin_form, 1 });
    }
    if (H % 32 == 0)
        for (int form : { 0, 3, 1, 2 })
            forms.push_back({ "rows", r4d_rad_mla_attn_rows, r4d_rad_mla_attn_rows_fp8kv,
                              r4d_mla_rows_pin_form, form });
    int fails = 0;
    for (const Form& f : forms) {
        std::vector<uint16_t> want((size_t)M * H * D, 0xffff), got(want.size(), 0xffff);
        if (f.pin) f.pin(f.form);
        const int rb = launch(f.bf16, false, want), rf = launch(f.fp8, true, got);
        std::vector<uint16_t> spare(want.size(), 0xffff);
        const int refuse_b = launch(f.bf16, true, spare), refuse_f = launch(f.fp8, false, spare);
        if (f.pin) f.pin(0);
        size_t differ = 0;
        for (size_t i = 0; i < got.size(); ++i) differ += got[i] != want[i];
        const bool untouched = std::all_of(spare.begin(), spare.end(),
                                           [](uint16_t v) { return v == 0xffff; });
        const bool ok = rb == RAD_OK && rf == RAD_OK && !differ && refuse_b == RAD_E_DTYPE &&
                        refuse_f == RAD_E_DTYPE && untouched;
        std::printf("%-40s fp8kv %-20s form %d  rc %d/%d  %zu differ from bf16, refusals %d/%d  "
                    "%s\n",
                    c.name.c_str(), f.name, f.form, rb, rf, differ, refuse_b, refuse_f,
                    ok ? "PASS" : "FAIL");
        fails += !ok;
    }
    return fails;
}

#endif
#if !defined(RAD_EMU_BACKEND_HALO)
/* The expand op (mla_expand_paged, the decompressed prefill's step 1,
 * Decompressed MLA prefill expand: a block of the latent cache's rows through the
 * sequence's table, expanded by kv_b into the scratch page. The two GEMM halves are checked
 * against f64 in the family bound; the rope copy and the pads are checked bit for bit, over a
 * scratch page that started stale. */
struct ExpandCase {
    std::string name;
    int rows, heads, bs, offset, live;
    int bad_block = -1; /* the block whose page the table misses */
    int mband = 0; /* 0: the M param is the rows; else the band's high the engine collapses to */
};

int run_expand(const ExpandCase& c, std::mt19937& rng) {
    const int M = c.mband ? c.mband : c.rows, H = c.heads, bs = c.bs, off = c.offset;
    constexpr int RD = 64; /* the rope dim, as the paged test above */
    const int W = D + RD, blocks = (off + c.rows + bs - 1) / bs, pages = blocks + 1;
    const int P = (c.rows + bs - 1) / bs;  /* the scratch's pages for this block, one slot */
    std::normal_distribution<float> nrm(0.f, 1.f);
    std::vector<uint16_t> kvb((size_t)pages * bs * W), w((size_t)H * 256 * D),
        out((size_t)P * H * bs * 512, 0x8000);
    for (auto& v : kvb) v = rad_f32_to_bf16(nrm(rng));
    for (auto& v : w) v = rad_f32_to_bf16(0.25f * nrm(rng));
    std::vector<int> page(pages);
    for (int i = 0; i < pages; ++i) page[i] = i;
    std::shuffle(page.begin(), page.end(), rng);
    std::vector<int> bt(page.begin(), page.begin() + blocks), su = { c.live };
    if (c.bad_block >= 0) bt[c.bad_block] = -1;
    const RadTensor kv = tens(kvb.data(), RAD_BF16, { pages, 1, bs, W }),
                    btt = tens(bt.data(), RAD_I32, { 1, blocks }),
                    suu = tens(su.data(), RAD_I32, { 1 }),
                    ww = tens(w.data(), RAD_BF16, { H * 256, D }),
                    oo = tens(out.data(), RAD_BF16, { P, H, bs, 512 });
    int offv[2] = { (int)off, c.rows };
    int eov = 0;
    const RadTensor offt = tens(offv, RAD_I32, { 2 }), eot = tens(&eov, RAD_I32, { 1 });
    auto erc = [&](const RadTensor& kv_t, const RadTensor& bt_t, const RadTensor& o_t, int latent,
                   int bss, long off_v, long slots_v) {
        offv[0] = (int)off_v;  /* the body reads the offset from the operand */
        RadTensor t[7] = { kv_t, bt_t, suu, ww, o_t, offt, eot };
        RadParam p[8]{};
        const char* keys[7] = { "M", "heads", "latent_dim", "rope_dim", "block_size", "n_seq",
                                "slots" };
        const long long vals[7] = { M, H, latent, RD, bss, 1, slots_v };
        for (int i = 0; i < 7; ++i) {
            p[i].key = keys[i];
            p[i].kind = RAD_P_INT;
            p[i].ival = vals[i];
        }
        p[7].key = "dtype";
        p[7].kind = RAD_P_STR;
        p[7].sval = "bf16";
        RadArgs a{};
        a.t = t;
        a.n_t = 7;
        a.p = p;
        a.n_p = 8;
        return r4d_rad_mla_expand_paged(&a, nullptr);
    };
    const int rc = erc(kv, btt, oo, D, bs, off, 1);
    if (rc != RAD_OK) {
        std::printf("expand %-30s refused, rc %d  FAIL\n", c.name.c_str(), rc);
        return 1;
    }
    /* The per-sequence block extent the kernel writes: the live rows of the block. */
    const int want_extent = c.live > off ? (c.live - off < c.rows ? c.live - off : c.rows) : 0;
    int fails = eov == want_extent ? 0 : 1;
    /* The f64 GEMM reference, streamed row by row; the weights in f64 once. The scratch row is
     * K = [K_nope 128 | rope 64 | 0 64], V = [V 128 | 0 128]. */
    std::vector<double> wd(w.size());
    for (size_t i = 0; i < w.size(); ++i) wd[i] = (double)rad_bf16_to_f32(w[i]);
    std::vector<double> crd(D);
    for (int r = 0; r < c.rows; ++r) {
        const int srow = off + r, pg = bt[srow / bs];
        const bool ok = srow < c.live && pg >= 0 && pg < pages;
        const uint16_t* cr = ok ? &kvb[((size_t)pg * bs + srow % bs) * W] : nullptr;
        if (ok)
            for (int j = 0; j < D; ++j) crd[j] = (double)rad_bf16_to_f32(cr[j]);
        for (int h = 0; h < H; ++h) {
            uint16_t* o =
                &out[((size_t)(r / bs) * H + (size_t)h) * bs * 512 + (size_t)(r % bs) * 512];
            for (int col = 0; col < 128; ++col) {
                double vk = 0, vv = 0;
                if (ok)
                    for (int j = 0; j < D; ++j) {
                        vk += crd[j] * wd[((size_t)h * 256 + col) * D + j];
                        vv += crd[j] * wd[((size_t)h * 256 + 128 + col) * D + j];
                    }
                const double wk = ok ? vk : 0.0, wv = ok ? vv : 0.0,
                             gk = (double)rad_bf16_to_f32(o[col]),
                             gv = (double)rad_bf16_to_f32(o[256 + col]);
                if (std::fabs(gk - wk) > 1e-5 + 0.008 * std::fabs(wk)) ++fails;
                if (std::fabs(gv - wv) > 1e-5 + 0.008 * std::fabs(wv)) ++fails;
            }
            for (int t = 0; t < RD; ++t)
                if (o[128 + t] != (ok ? cr[D + t] : (uint16_t)0)) ++fails;
            for (int t = 0; t < RD; ++t)
                if (o[192 + t] != (uint16_t)0) ++fails;
            for (int t = 0; t < 128; ++t)
                if (o[384 + t] != (uint16_t)0) ++fails;
        }
    }
    const bool ok = !fails;
    std::printf("expand %-30s rc %d, %d element(s) off  %s\n", c.name.c_str(), rc, fails,
                ok ? "PASS" : "FAIL");
    fails = ok ? 0 : 1;
    /* The refusals, by name: the dtype, the shape, the block size, the short table, the slots. */
    {
        std::vector<float> kvf(kvb.size());
        std::vector<int> bt_short(blocks - 1);
        for (int i = 0; i < (int)bt_short.size(); ++i) bt_short[i] = i;
        const RadTensor bt_cover =
            blocks > 1 ? tens(bt_short.data(), RAD_I32, { 1, (int)bt_short.size() }) : btt;
        const struct {
            const char* name;
            int rc, want;
        } r[] = {
            { "refuse the f32 cache",
              erc(tens(kvf.data(), RAD_F32, { pages, 1, bs, W }), btt, oo, D, bs, off, 1),
              RAD_E_DTYPE },
            { "refuse the latent_dim 256", erc(kv, btt, oo, 256, bs, off, 1), RAD_E_SHAPE },
            { "refuse the block size 512", erc(kv, btt, oo, D, 512, off, 1), RAD_E_SHAPE },
            { blocks > 1 ? "refuse the short table" : "accept the full table",
              erc(kv, bt_cover, oo, D, bs, off, 1), blocks > 1 ? RAD_E_SHAPE : RAD_OK },
            { "refuse the out width 511",
              erc(kv, btt, tens(out.data(), RAD_BF16, { P, H, bs, 511 }), D, bs, off, 1),
              RAD_E_SHAPE },
            { "refuse the slots past the pages", erc(kv, btt, oo, D, bs, off, P + 1),
              RAD_E_SHAPE },
            { "refuse the negative offset", erc(kv, btt, oo, D, bs, -1, 1), RAD_E_SHAPE },
        };
        for (const auto& x : r) {
            const bool rok = x.rc == x.want;
            std::printf("expand %-30s %-24s rc %d  %s\n", c.name.c_str(), x.name, x.rc,
                        rok ? "PASS" : "FAIL");
            fails += !rok;
        }
    }
    return fails;
}

/* The gate + slice op (mla_gate_slice, the decompressed prefill's step 3): the paged_store
 * rounding chain on the prefill row's output, bit for bit against the chain reproduced in f32
 * with the two explicit bf16 roundings. Rank-3 and rank-2 operands, with and without the gate. */
int run_gate_slice(std::mt19937& rng) {
    const int M = 48, H = 16, in_dim = 256;
    std::normal_distribution<float> nrm(0.f, 1.f);
    std::vector<uint16_t> x((size_t)M * H * in_dim), g((size_t)M * H);
    for (auto& v : x) v = rad_f32_to_bf16(nrm(rng));
    for (auto& v : g) v = rad_f32_to_bf16(nrm(rng));
    std::vector<uint16_t> out((size_t)M * H * 128);
    auto launch = [&](bool rank2, bool with_gate) {
        const RadTensor xt = rank2 ? tens(x.data(), RAD_BF16, { M, H * in_dim })
                                   : tens(x.data(), RAD_BF16, { M, H, in_dim }),
                        ot = rank2 ? tens(out.data(), RAD_BF16, { M, H * 128 })
                                   : tens(out.data(), RAD_BF16, { M, H, 128 }),
                        gt = with_gate ? tens(g.data(), RAD_BF16, { M, H }) : RadTensor{};
        RadTensor t[3] = { xt, gt, ot };
        RadParam p[4]{};
        const char* keys[3] = { "M", "heads", "in_dim" };
        const long long vals[3] = { M, H, in_dim };
        for (int i = 0; i < 3; ++i) {
            p[i].key = keys[i];
            p[i].kind = RAD_P_INT;
            p[i].ival = vals[i];
        }
        p[3].key = "dtype";
        p[3].kind = RAD_P_STR;
        p[3].sval = "bf16";
        RadArgs a{};
        a.t = t;
        a.n_t = 3;
        a.p = p;
        a.n_p = 4;
        return r4d_rad_mla_gate_slice(&a, nullptr);
    };
    int fails = 0;
    for (bool rank2 : { false, true })
        for (bool with_gate : { true, false }) {
            std::fill(out.begin(), out.end(), 0x8000);
            const int rc = launch(rank2, with_gate);
            size_t differ = 0;
            for (int r = 0; r < M; ++r)
                for (int h = 0; h < H; ++h)
                    for (int c = 0; c < 128; ++c) {
                        float want = rad_bf16_to_f32(x[(size_t)r * H * in_dim + h * in_dim + c]);
                        if (with_gate) {
                            const float s =
                                1.0f / (1.0f + expf(-rad_bf16_to_f32(g[(size_t)r * H + h])));
                            want *= rad_bf16_to_f32(rad_f32_to_bf16(s));
                        }
                        if (out[(size_t)r * H * 128 + h * 128 + c] != rad_f32_to_bf16(want))
                            ++differ;
                    }
            const bool ok = rc == RAD_OK && !differ;
            std::printf("gate slice: %s, %s: rc %d, %zu differ  %s\n", rank2 ? "rank 2" : "rank 3",
                        with_gate ? "gated" : "slice alone", rc, differ, ok ? "PASS" : "FAIL");
            fails += !ok;
        }
    /* The refusals, by name: the dtype, the in_dim, the gate shape. */
    {
        std::vector<float> xf(x.size()), gf(g.size());
        std::vector<uint16_t> gshort((size_t)(M - 1) * H);
        for (auto& v : gshort) v = rad_f32_to_bf16(nrm(rng));
        const RadTensor x3 = tens(x.data(), RAD_BF16, { M, H, in_dim }),
                        g3 = tens(g.data(), RAD_BF16, { M, H }),
                        o3 = tens(out.data(), RAD_BF16, { M, H, 128 });
        auto grc = [&](const RadTensor& xt, const RadTensor& gt, int in) {
            RadTensor t[3] = { xt, gt, o3 };
            RadParam p[4]{};
            const char* keys[3] = { "M", "heads", "in_dim" };
            const long long vals[3] = { M, H, in };
            for (int i = 0; i < 3; ++i) {
                p[i].key = keys[i];
                p[i].kind = RAD_P_INT;
                p[i].ival = vals[i];
            }
            p[3].key = "dtype";
            p[3].kind = RAD_P_STR;
            p[3].sval = "bf16";
            RadArgs a{};
            a.t = t;
            a.n_t = 3;
            a.p = p;
            a.n_p = 4;
            return r4d_rad_mla_gate_slice(&a, nullptr);
        };
        const struct {
            const char* name;
            int rc, want;
        } r[] = {
            { "refuse the in_dim 127", grc(x3, g3, 127), RAD_E_SHAPE },
            { "refuse the f32 input", grc(tens(xf.data(), RAD_F32, { M, H, in_dim }), g3, in_dim),
              RAD_E_DTYPE },
            { "refuse the short gate", grc(x3, tens(gshort.data(), RAD_BF16, { M - 1, H }), in_dim),
              RAD_E_SHAPE },
            { "refuse the f32 gate", grc(x3, tens(gf.data(), RAD_F32, { M, H }), in_dim),
              RAD_E_DTYPE },
        };
        for (const auto& x : r) {
            const bool rok = x.rc == x.want;
            std::printf("gate slice: %-24s rc %d  %s\n", x.name, x.rc, rok ? "PASS" : "FAIL");
            fails += !rok;
        }
    }
    return fails;
}

/* The card geometry of the two ops, as the selftest feeds it: the selftest's shapes and pitches,
 * every row stride padded, each operand's buffer with a 128-byte poisoned (0xa5) margin on both
 * sides, and a guard requiring every byte outside the op's written region to keep the poison.
 * The host gate must catch what the card found, so this mirrors the card case, not the dense
 * case above. */
struct ExpandPitched {
    const char* name;
    int heads, bs, M, off, live, bad;
};

int run_expand_pitched(const ExpandPitched& c, std::mt19937& rng) {
    const int M = c.M, H = c.heads, bs = c.bs, off = c.off;
    constexpr int RD = 64;
    const int W = D + RD;
    const int blocks = (off + M + bs - 1) / bs, pages = blocks + 2;
    const int P = (M + bs - 1) / bs;  /* the scratch's pages, one slot */
    const int krow = W + 5, kpage = bs * krow + 11, wrow = D + 7, orow = 512 + 7,
              opage = H * bs * orow + 3;
    const size_t nkv = (size_t)pages * kpage, nw = (size_t)H * 256 * wrow, no = (size_t)P * opage;
    std::vector<uint8_t> kvb(nkv * 2 + 256, 0xa5), wb(nw * 2 + 256, 0xa5), ob(no * 2 + 256, 0xa5);
    uint16_t* kv = (uint16_t*)(kvb.data() + 128);
    uint16_t* w = (uint16_t*)(wb.data() + 128);
    uint16_t* o = (uint16_t*)(ob.data() + 128);
    std::normal_distribution<float> nrm(0.f, 0.125f);
    for (size_t i = 0; i < nkv; ++i) kv[i] = rad_f32_to_bf16(nrm(rng));
    for (size_t i = 0; i < nw; ++i) w[i] = rad_f32_to_bf16(nrm(rng));
    std::vector<int> page(pages);
    for (int i = 0; i < pages; ++i) page[i] = i;
    std::shuffle(page.begin(), page.end(), rng);
    std::vector<int> bt(blocks);
    for (int b = 0; b < blocks; ++b) bt[b] = page[b + 1];
    if (c.bad >= 0) bt[c.bad] = -1;
    std::vector<int> su = { c.live };
    RadTensor kv_t = tens(kv, RAD_BF16, { pages, 1, bs, W }),
                bt_t = tens(bt.data(), RAD_I32, { 1, blocks }),
                su_t = tens(su.data(), RAD_I32, { 1 }),
                w_t = tens(w, RAD_BF16, { H * 256, D }),
                o_t = tens(o, RAD_BF16, { P, H, bs, 512 });
    int offv[2] = { (int)off, c.M };
    int eov = 0;
    RadTensor off_t = tens(offv, RAD_I32, { 2 }), eo_t = tens(&eov, RAD_I32, { 1 });
    kv_t.stride[2] = krow;
    kv_t.stride[0] = kpage;
    w_t.stride[0] = wrow;
    o_t.stride[2] = orow;
    o_t.stride[1] = bs * orow;
    o_t.stride[0] = opage;
    RadTensor t[7] = { kv_t, bt_t, su_t, w_t, o_t, off_t, eo_t };
    RadParam p[8]{};
    const char* keys[7] = { "M", "heads", "latent_dim", "rope_dim", "block_size", "n_seq",
                            "slots" };
    const long long vals[7] = { M, H, D, RD, bs, 1, 1 };
    for (int i = 0; i < 7; ++i) {
        p[i].key = keys[i];
        p[i].kind = RAD_P_INT;
        p[i].ival = vals[i];
    }
    p[7].key = "dtype";
    p[7].kind = RAD_P_STR;
    p[7].sval = "bf16";
    RadArgs a{};
    a.t = t;
    a.n_t = 7;
    a.p = p;
    a.n_p = 8;
    const int rc = r4d_rad_mla_expand_paged(&a, nullptr);
    std::vector<double> wd((size_t)H * 256 * D);
    for (size_t i = 0; i < (size_t)H * 256; ++i)
        for (int j = 0; j < D; ++j) wd[i * D + j] = (double)rad_bf16_to_f32(w[i * wrow + j]);
    std::vector<double> crd(D);
    const int want_extent = c.live > off ? (c.live - off < M ? c.live - off : M) : 0;
    int fails = eov == want_extent ? 0 : 1, guards = 0;
    std::vector<bool> written(ob.size(), false);
    for (int r = 0; r < M; ++r) {
        const int srow = off + r, pg = bt[srow / bs];
        const bool ok = srow < c.live && pg >= 0 && pg < pages;
        const uint16_t* cr = ok ? &kv[(size_t)pg * kpage + (srow % bs) * krow] : nullptr;
        if (ok)
            for (int j = 0; j < D; ++j) crd[j] = (double)rad_bf16_to_f32(cr[j]);
        for (int h = 0; h < H; ++h) {
            uint16_t* orow_ = &o[(size_t)(r / bs) * opage + (size_t)h * bs * orow
                                  + (size_t)(r % bs) * orow];
            for (int col = 0; col < 512; ++col)
                written[128 + ((size_t)(r / bs) * opage + (size_t)h * bs * orow
                                + (size_t)(r % bs) * orow + col) * 2] =
                    written[129 + ((size_t)(r / bs) * opage + (size_t)h * bs * orow
                                   + (size_t)(r % bs) * orow + col) * 2] = true;
            for (int col = 0; col < 128; ++col) {
                double vk = 0, vv = 0;
                if (ok)
                    for (int j = 0; j < D; ++j) {
                        vk += crd[j] * wd[((size_t)h * 256 + col) * D + j];
                        vv += crd[j] * wd[((size_t)h * 256 + 128 + col) * D + j];
                    }
                const double wk = ok ? vk : 0.0, wv = ok ? vv : 0.0,
                             gk = (double)rad_bf16_to_f32(orow_[col]),
                             gv = (double)rad_bf16_to_f32(orow_[256 + col]);
                if (std::fabs(gk - wk) > 1e-5 + 0.008 * std::fabs(wk)) ++fails;
                if (std::fabs(gv - wv) > 1e-5 + 0.008 * std::fabs(wv)) ++fails;
            }
            for (int t2 = 0; t2 < RD; ++t2)
                if (orow_[128 + t2] != (ok ? cr[D + t2] : (uint16_t)0)) ++fails;
            for (int t2 = 0; t2 < RD; ++t2)
                if (orow_[192 + t2] != (uint16_t)0) ++fails;
            for (int t2 = 0; t2 < 128; ++t2)
                if (orow_[384 + t2] != (uint16_t)0) ++fails;
        }
    }
    for (size_t j = 0; j < ob.size(); ++j)
        if (!written[j] && ob[j] != 0xa5) ++guards;
    const bool ok = rc == RAD_OK && !fails && !guards;
    std::printf("expand card %-26s rc %d, %d element(s) off, %d guard byte(s)  %s\n", c.name,
                rc, fails, guards, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/* Multi-sequence pitched block table test for mla_expand_paged: seq 0 and seq 1 have distinct
 * page tables separated by bt.stride[0] > bt.shape[1], verifying bt.stride[0] indexing. */
int run_expand_multiseq(std::mt19937& rng) {
    constexpr int M = 32, H = 4, RD = 64, W = D + RD, bs = 16;
    constexpr int S = 2, blocks = 4, bt_pitch = 7, pages = 10, pps = M / bs, P = S * pps;
    std::normal_distribution<float> nrm(0.f, 0.5f);
    std::vector<uint16_t> kvb((size_t)pages * bs * W), w((size_t)H * 256 * D),
        out((size_t)P * H * bs * 512, 0x8000);
    for (auto& v : kvb) v = rad_f32_to_bf16(nrm(rng));
    for (auto& v : w) v = rad_f32_to_bf16(nrm(rng));
    std::vector<int> bt((size_t)S * bt_pitch, -1);
    /* Sequence 0 uses pages 1, 3, 5, 7; sequence 1 uses pages 8, 6, 4, 2. */
    const int p0[blocks] = { 1, 3, 5, 7 };
    const int p1[blocks] = { 8, 6, 4, 2 };
    for (int b = 0; b < blocks; ++b) {
        bt[b] = p0[b];
        bt[bt_pitch + b] = p1[b];
    }
    const int su[S] = { 48, 25 };
    int32_t offv[2] = { 16, M };
    int32_t eo[S] = { -1, -1 };
    RadTensor btt{};
    btt.data = bt.data();
    btt.dtype = RAD_I32;
    btt.rank = 2;
    btt.shape[0] = S;
    btt.shape[1] = blocks;
    btt.stride[0] = bt_pitch;
    btt.stride[1] = 1;
    RadTensor t[7] = { tens(kvb.data(), RAD_BF16, { pages, 1, bs, W }), btt,
                       tens((void*)su, RAD_I32, { S }), tens(w.data(), RAD_BF16, { H * 256, D }),
                       tens(out.data(), RAD_BF16, { P, H, bs, 512 }),
                       tens(offv, RAD_I32, { 2 }), tens(eo, RAD_I32, { S }) };
    RadParam p[8]{};
    const char* keys[] = { "M", "heads", "latent_dim", "rope_dim", "block_size", "n_seq", "slots" };
    const int vals[] = { M, H, D, RD, bs, S, S };
    for (int i = 0; i < 7; ++i) { p[i].key = keys[i]; p[i].kind = RAD_P_INT; p[i].ival = vals[i]; }
    p[7].key = "dtype"; p[7].kind = RAD_P_STR; p[7].sval = "bf16";
    RadArgs a{}; a.t = t; a.n_t = 7; a.p = p; a.n_p = 8;
    const int rc = r4d_rad_mla_expand_paged(&a, nullptr);
    int fails = (rc == RAD_OK && eo[0] == 32 && eo[1] == 9) ? 0 : 1;
    /* Rank-2 offset pair must be refused (off must be contiguous rank-1 [2]). */
    t[5] = tens(offv, RAD_I32, { 2, 1 });
    if (r4d_rad_mla_expand_paged(&a, nullptr) != RAD_E_SHAPE) ++fails;
    t[5] = tens(offv, RAD_I32, { 2 });
    std::vector<double> wd(w.size());
    for (size_t i = 0; i < w.size(); ++i) wd[i] = (double)rad_bf16_to_f32(w[i]);
    std::vector<double> crd(D);
    for (int s = 0; s < S; ++s) {
        for (int r = 0; r < M; ++r) {
            const int srow = offv[0] + r, pg = bt[s * bt_pitch + srow / bs];
            const bool ok = srow < su[s] && pg >= 0 && pg < pages;
            const uint16_t* cr = ok ? &kvb[((size_t)pg * bs + srow % bs) * W] : nullptr;
            if (ok) for (int j = 0; j < D; ++j) crd[j] = (double)rad_bf16_to_f32(cr[j]);
            for (int h = 0; h < H; ++h) {
                uint16_t* o = &out[((size_t)(s * pps + r / bs) * H + (size_t)h) * bs * 512
                                   + (size_t)(r % bs) * 512];
                for (int col = 0; col < 128; ++col) {
                    double vk = 0, vv = 0;
                    if (ok)
                        for (int j = 0; j < D; ++j) {
                            vk += crd[j] * wd[((size_t)h * 256 + col) * D + j];
                            vv += crd[j] * wd[((size_t)h * 256 + 128 + col) * D + j];
                        }
                    if (std::fabs((double)rad_bf16_to_f32(o[col]) - vk) > 1e-5 + 0.008 * std::fabs(vk)) ++fails;
                    if (std::fabs((double)rad_bf16_to_f32(o[256 + col]) - vv) > 1e-5 + 0.008 * std::fabs(vv)) ++fails;
                }
                for (int t2 = 0; t2 < RD; ++t2)
                    if (o[128 + t2] != (ok ? cr[D + t2] : (uint16_t)0)) ++fails;
            }
        }
    }
    std::printf("expand multiseq pitched bt             rc %d, eo {%d,%d}, %d off  %s\n", rc, eo[0],
                eo[1], fails, !fails ? "PASS" : "FAIL");
    return fails ? 1 : 0;
}

struct GatePitched {
    const char* name;
    int M, heads, in_dim;
    int kind;   /* 0 absent, 1 zero, 2 random */
};

int run_gate_pitched(const GatePitched& c, std::mt19937& rng) {
    const int M = c.M, H = c.heads, idm = c.in_dim;
    const int xh = idm + 5, xrow = H * xh + 7, grow = H + 3, oh = 133, orow = H * oh + 7;
    const size_t nx = (size_t)M * xrow, ng = (size_t)M * grow, no = (size_t)M * orow;
    std::vector<uint8_t> xb_(nx * 2 + 256, 0xa5), gb_(ng * 2 + 256, 0xa5),
        ob(no * 2 + 256, 0xa5);
    uint16_t* x = (uint16_t*)(xb_.data() + 128);
    uint16_t* g = (uint16_t*)(gb_.data() + 128);
    uint16_t* o = (uint16_t*)(ob.data() + 128);
    std::normal_distribution<float> nrm(0.f, 0.125f);
    for (size_t i = 0; i < nx; ++i) x[i] = rad_f32_to_bf16(nrm(rng));
    for (size_t i = 0; i < ng; ++i)
        g[i] = c.kind == 2 ? rad_f32_to_bf16(2.0f * nrm(rng)) : (uint16_t)0;
    RadTensor xt = tens(x, RAD_BF16, { M, H, idm }),
                  gt = tens(g, RAD_BF16, { M, H }),
                  ot = tens(o, RAD_BF16, { M, H, 128 });
    xt.stride[1] = xh;
    xt.stride[0] = xrow;
    gt.stride[0] = grow;
    ot.stride[1] = oh;
    ot.stride[0] = orow;
    RadTensor t[3] = { xt, c.kind == 0 ? RadTensor{} : gt, ot };
    RadParam p[4]{};
    const char* keys[3] = { "M", "heads", "in_dim" };
    const long long vals[3] = { M, H, idm };
    for (int i = 0; i < 3; ++i) {
        p[i].key = keys[i];
        p[i].kind = RAD_P_INT;
        p[i].ival = vals[i];
    }
    p[3].key = "dtype";
    p[3].kind = RAD_P_STR;
    p[3].sval = "bf16";
    RadArgs a{};
    a.t = t;
    a.n_t = 3;
    a.p = p;
    a.n_p = 4;
    const int rc = r4d_rad_mla_gate_slice(&a, nullptr);
    std::vector<bool> written(ob.size(), false);
    int exact = 0, checked = 0, guards = 0;
    for (int r = 0; r < M; ++r)
        for (int h = 0; h < H; ++h) {
            const uint16_t* orow_ = &o[(size_t)r * orow + (size_t)h * oh];
            for (int cc = 0; cc < 128; ++cc)
                written[128 + ((size_t)r * orow + (size_t)h * oh + cc) * 2] =
                    written[129 + ((size_t)r * orow + (size_t)h * oh + cc) * 2] = true;
            for (int cc = 0; cc < 128; ++cc) {
                const float xv = rad_bf16_to_f32(x[(size_t)r * xrow + (size_t)h * xh + cc]);
                float want2 = xv;
                if (c.kind != 0) {
                    const float sig = 1.0f / (1.0f + expf(-rad_bf16_to_f32(g[r * grow + h])));
                    want2 *= rad_bf16_to_f32(rad_f32_to_bf16(sig));
                }
                if (orow_[cc] == rad_f32_to_bf16(want2)) ++exact;
                ++checked;
            }
        }
    for (size_t j = 0; j < ob.size(); ++j)
        if (!written[j] && ob[j] != 0xa5) ++guards;
    const bool ok = rc == RAD_OK && exact == checked && !guards;
    std::printf("gate slice card %-26s rc %d, %d of %d bit for bit, %d guard byte(s)  %s\n",
                c.name, rc, exact, checked, guards, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

/* The query pack op (mla_q_pack, step 2 of the decompressed prefill): the arch's two query
 * projections into the padded head layout, bit for bit, the pad columns zero over a stale out. */
int run_q_pack(std::mt19937& rng) {
    constexpr int M = 9, H = 16, NR = H * 128, RR = H * 64, OW = H * 256;
    std::normal_distribution<float> nrm(0.f, 1.f);
    std::vector<uint16_t> nope((size_t)M * NR), rope((size_t)M * RR), out((size_t)M * OW, 0x8000);
    for (auto& v : nope) v = rad_f32_to_bf16(nrm(rng));
    for (auto& v : rope) v = rad_f32_to_bf16(nrm(rng));
    const RadTensor tn = tens(nope.data(), RAD_BF16, { M, NR }),
                    tr = tens(rope.data(), RAD_BF16, { M, RR }),
                    to = tens(out.data(), RAD_BF16, { M, OW });
    auto qrc = [&](const RadTensor& n_t, const RadTensor& r_t, const RadTensor& o_t, int heads_v) {
        RadTensor t[3] = { n_t, r_t, o_t };
        RadParam p[3]{};
        p[0].key = "M";
        p[0].kind = RAD_P_INT;
        p[0].ival = M;
        p[1].key = "heads";
        p[1].kind = RAD_P_INT;
        p[1].ival = heads_v;
        p[2].key = "dtype";
        p[2].kind = RAD_P_STR;
        p[2].sval = "bf16";
        RadArgs a{};
        a.t = t;
        a.n_t = 3;
        a.p = p;
        a.n_p = 3;
        return r4d_rad_mla_q_pack(&a, nullptr);
    };
    const int rc = qrc(tn, tr, to, H);
    int off = 0;
    if (rc == RAD_OK)
        for (int r = 0; r < M; ++r)
            for (int h = 0; h < H; ++h)
                for (int c = 0; c < 256; ++c) {
                    const uint16_t want = c < 128
                                              ? nope[(size_t)r * NR + (size_t)h * 128 + c]
                                              : c < 192
                                                    ? rope[(size_t)r * RR + (size_t)h * 64 + (c - 128)]
                                                    : (uint16_t)0;
                    if (out[(size_t)r * OW + (size_t)h * 256 + c] != want) ++off;
                }
    std::printf("q pack rc %d, %d element(s) off  %s\n", rc, off, rc == RAD_OK && !off ? "PASS"
                                                                                         : "FAIL");
    int fails = rc == RAD_OK ? off : 1;
    {
        /* Rank-3 output [M, heads, 256] matching bailing_hybrid's mla_q_padded buffer. */
        std::vector<uint16_t> out3((size_t)M * OW, 0x8000);
        const RadTensor to3 = tens(out3.data(), RAD_BF16, { M, H, 256 });
        const int rc3 = qrc(tn, tr, to3, H);
        int off3 = 0;
        if (rc3 == RAD_OK)
            for (size_t i = 0; i < out3.size(); ++i)
                if (out3[i] != out[i]) ++off3;
        std::printf("q pack rank3 [M,H,256] rc %d, %d off  %s\n", rc3, off3,
                    rc3 == RAD_OK && !off3 ? "PASS" : "FAIL");
        fails += (rc3 == RAD_OK && !off3) ? 0 : 1;
    }
    {
        std::vector<float> nf(nope.size());
        std::vector<uint16_t> rshort((size_t)M * (H * 63));
        for (size_t i = 0; i < nf.size(); ++i) nf[i] = rad_bf16_to_f32(nope[i]);
        for (size_t i = 0; i < rshort.size(); ++i) rshort[i] = rope[i];
        const struct {
            const char* name;
            int rc, want;
        } r[] = {
            { "refuse the f32 nope", qrc(tens(nf.data(), RAD_F32, { M, NR }), tr, to, H),
              RAD_E_DTYPE },
            { "refuse the short rope",
              qrc(tn, tens(rshort.data(), RAD_BF16, { M, H * 63 }), to, H), RAD_E_SHAPE },
            { "refuse the out width 255",
              qrc(tn, tr, tens(out.data(), RAD_BF16, { M, H * 255 }), H), RAD_E_SHAPE },
            { "refuse the heads 0", qrc(tn, tr, to, 0), RAD_E_SHAPE },
        };
        for (const auto& x : r) {
            const bool rok = x.rc == x.want;
            std::printf("q pack %-26s rc %d  %s\n", x.name, x.rc, rok ? "PASS" : "FAIL");
            fails += !rok;
        }
    }
    return fails;
}

/* The dense expand op (mla_expand_rows, step 3 of the decompressed prefill): the arch's row
 * buffer (normed latent | rotated key) through kv_b into the scratch page, page first, each
 * sequence's rows (cu_seqlens) into its own slot, against an f64 GEMM in the family bound; the
 * rope copy and the pads bit for bit; the pages table checked entry for entry; a larger page's
 * rest untouched. */
struct ExpandRowsCase {
    std::string name;
    int rows, heads, page;
};

int run_expand_rows(const ExpandRowsCase& c, std::mt19937& rng) {
    const int M = c.rows, H = c.heads, PR = c.page;
    constexpr int RD = 64, W = D + RD, bs = 16;
    const int P = PR / bs;  /* the scratch's pages, one slot */
    std::normal_distribution<float> nrm(0.f, 1.f);
    std::vector<uint16_t> x((size_t)M * W), w((size_t)H * 256 * D),
        out((size_t)P * H * bs * 512, 0x8000);
    std::vector<int> cu = {0, M}, tbl((size_t)P, 0x7fff);
    for (auto& v : x) v = rad_f32_to_bf16(nrm(rng));
    for (auto& v : w) v = rad_f32_to_bf16(0.25f * nrm(rng));
    const RadTensor ww = tens(w.data(), RAD_BF16, { H * 256, D }),
                    tx = tens(x.data(), RAD_BF16, { M, W }),
                    tc = tens(cu.data(), RAD_I32, { 2 }),
                    to = tens(out.data(), RAD_BF16, { P, H, bs, 512 }),
                    tt = tens(tbl.data(), RAD_I32, { 1, P });
    auto erc = [&](const RadTensor& x_t, const RadTensor& o_t, const RadTensor& c_t, int latent,
                   int rope_d, long slots_v, long Mv = 0) {
        RadTensor t[5] = { x_t, ww, c_t, o_t, tt };
        RadParam p[8]{};
        const char* keys[7] = { "M", "heads", "latent_dim", "rope_dim", "block_size", "n_seq",
                                "slots" };
        const long long vals[7] = { Mv > 0 ? Mv : M, H, latent, rope_d, bs, 1, slots_v };
        for (int i = 0; i < 7; ++i) {
            p[i].key = keys[i];
            p[i].kind = RAD_P_INT;
            p[i].ival = vals[i];
        }
        p[7].key = "dtype";
        p[7].kind = RAD_P_STR;
        p[7].sval = "bf16";
        RadArgs a{};
        a.t = t;
        a.n_t = 5;
        a.p = p;
        a.n_p = 8;
        return r4d_rad_mla_expand_rows(&a, nullptr);
    };
    /* The engine's issue passes the M band's high in the param; the launch takes the row count
     * from the row buffer. */
    const int rc = erc(tx, to, tc, D, RD, 1, 8192);
    int off = 0;
    if (rc == RAD_OK) {
        /* The identity page table the kernel writes, one slot: entry p is p. */
        for (int p2 = 0; p2 < P; ++p2)
            if (tbl[p2] != p2) ++off;
        const int Pmin = (M + bs - 1) / bs;
        std::vector<double> wd(w.size()), crd(D);
        for (size_t i = 0; i < w.size(); ++i) wd[i] = (double)rad_bf16_to_f32(w[i]);
        for (int r = 0; r < M; ++r) {
            for (int j = 0; j < D; ++j) crd[j] = (double)rad_bf16_to_f32(x[(size_t)r * W + j]);
            for (int h = 0; h < H; ++h) {
                uint16_t* o =
                    &out[((size_t)(r / bs) * H + (size_t)h) * bs * 512 + (size_t)(r % bs) * 512];
                for (int col = 0; col < 128; ++col) {
                    double v = 0;
                    for (int j = 0; j < D; ++j) v += crd[j] * wd[((size_t)h * 256 + col) * D + j];
                    if (std::fabs((double)rad_bf16_to_f32(o[col]) - v) >
                        1e-5 + 0.008 * std::fabs(v))
                        ++off;
                }
                for (int col = 0; col < 128; ++col) {
                    double v = 0;
                    for (int j = 0; j < D; ++j)
                        v += crd[j] * wd[((size_t)h * 256 + 128 + col) * D + j];
                    if (std::fabs((double)rad_bf16_to_f32(o[256 + col]) - v) >
                        1e-5 + 0.008 * std::fabs(v))
                        ++off;
                }
                for (int t = 0; t < RD; ++t)
                    if (o[128 + t] != x[(size_t)r * W + D + t]) ++off;
                for (int t = 0; t < RD; ++t)
                    if (o[192 + t] != (uint16_t)0) ++off;
                for (int t = 0; t < 128; ++t)
                    if (o[384 + t] != (uint16_t)0) ++off;
            }
        }
        /* The pages past the chunk's, and the chunk's last page's rest: untouched. */
        for (int p2 = Pmin; p2 < P; ++p2)
            for (size_t i = 0; i < (size_t)H * bs * 512; ++i)
                if (out[(size_t)p2 * H * bs * 512 + i] != 0x8000) ++off;
        if (M % bs)
            for (int h = 0; h < H; ++h)
                for (int r2 = M % bs; r2 < bs; ++r2)
                    for (int col = 0; col < 512; ++col)
                        if (out[(size_t)(Pmin - 1) * H * bs * 512
                                 + ((size_t)h * bs + (size_t)r2) * 512 + (size_t)col] != 0x8000)
                            ++off;
    }
    std::printf("expand rows %-26s rc %d, %d element(s) off  %s\n", c.name.c_str(), rc, off,
                rc == RAD_OK && !off ? "PASS" : "FAIL");
    int fails = rc == RAD_OK ? off : 1;
    {
        std::vector<float> xf(x.size());
        std::vector<uint16_t> xshort((size_t)M * (W - 1));
        std::vector<int> cu_short = {0};
        for (size_t i = 0; i < xf.size(); ++i) xf[i] = rad_bf16_to_f32(x[i]);
        for (size_t i = 0; i < xshort.size(); ++i) xshort[i] = x[i];
        const int Pmin = (M + bs - 1) / bs;
        const RadTensor c_short = tens(cu_short.data(), RAD_I32, { 1 });
        const RadTensor o_short = tens(out.data(), RAD_BF16, { Pmin - 1, H, bs, 512 });
        const RadTensor o_rank2 = tens(out.data(), RAD_BF16, { (long long)P * H * bs, 512 });
        const RadTensor o_rdim = tens(out.data(), RAD_BF16, { P, H, 2 * bs, 512 });
        const struct {
            const char* name;
            int rc, want;
        } r[] = {
            { "refuse the f32 rows", erc(tens(xf.data(), RAD_F32, { M, W }), to, tc, D, RD, 1),
              RAD_E_DTYPE },
            { "refuse the latent_dim 256", erc(tx, to, tc, 256, RD, 1), RAD_E_SHAPE },
            { "refuse the short rows",
              erc(tens(xshort.data(), RAD_BF16, { M, W - 1 }), to, tc, D, RD, 1), RAD_E_SHAPE },
            { "refuse the one-entry cu", erc(tx, to, c_short, D, RD, 1), RAD_E_SHAPE },
            { M > bs ? "refuse the short page" : "refuse the zero-row page",
              M > bs ? erc(tx, o_short, tc, D, RD, 1)
                     : erc(tx, tens(out.data(), RAD_BF16, { 0, H, bs, 512 }), tc, D, RD, 1),
              RAD_E_SHAPE },
            { "refuse the slots past the pages", erc(tx, to, tc, D, RD, P + 1), RAD_E_SHAPE },
            { "refuse the rank-2 out", erc(tx, o_rank2, tc, D, RD, 1), RAD_E_SHAPE },
            { "refuse the row dim 32", erc(tx, o_rdim, tc, D, RD, 1), RAD_E_SHAPE },
        };
        for (const auto& x2 : r) {
            const bool rok = x2.rc == x2.want;
            std::printf("expand rows %-26s %-22s rc %d  %s\n", c.name.c_str(), x2.name, x2.rc,
                        rok ? "PASS" : "FAIL");
            fails += !rok;
        }
    }
    return fails;
}
#endif
}   // namespace

int main(int argc, char** argv) {
    setenv("RADIANCE_MLA_CONFLICT_STATS", "1", 1);
    /* name, rows, heads, blocks, fill, swaps, context, scratch, form, expect_second, bitwise_a,
     * bitwise_all, union_falls_back */
    std::vector<Case> cases = {
        { "prefill, one table", 8, 8, 65, Fill::prefill, 0, 0, false, 0, 0, true, true },
        { "prefill, odd rows, split", 7, 8, 33, Fill::prefill, 0, 0, true, 0, 0, true, true },
        { "prefill, 16 heads", 4, 16, 33, Fill::prefill, 0, 0, false, 0, 0 },
        { "prefill, 24 heads (three pairs)", 5, 24, 17, Fill::prefill, 0, 0, false, 0, 0, true,
          true },
        { "topk d=0", 8, 8, 65, Fill::topk, 0, 600, false, 0, 0, true, true },
        { "topk d=4", 8, 8, 65, Fill::topk, 4, 600, false, 0, 1 },
        { "topk d=16", 8, 8, 65, Fill::topk, 16, 600, false, 0, 1 },
        { "topk d=64 (disjoint neighbours)", 6, 8, 65, Fill::topk, 64, 600, false, 0, 1 },
        { "topk d=16, 513 blocks", 4, 8, 513, Fill::topk, 16, 8192, false, 0, 1 },
        /* a split cuts the union's walk elsewhere than the positional raster */
        { "topk d=4, odd rows, split", 5, 8, 33, Fill::topk, 4, 400, true, 0, 1, false },
        { "topk d=4, element load", 4, 8, 33, Fill::topk, 4, 400, false, 1, 1 },
        { "topk d=4, 16 heads", 4, 16, 33, Fill::topk, 4, 400, false, 0, 0 },
        { "topk, table past the union's lists", 4, 8, 600, Fill::topk, 16, 4000, false, 0, 1, true,
          true, true },
        { "repeated pages", 6, 8, 33, Fill::repeat, 0, 0, false, 0, -1 },
        { "repeated pages, split", 3, 8, 33, Fill::repeat, 0, 0, true, 0, -1, false },
        { "ragged, holes and bad pages", 7, 8, 17, Fill::ragged, 0, 0, false, 0, -1 },
        { "ragged, split", 3, 8, 17, Fill::ragged, 0, 0, true, 0, -1, false },
    };
    /* The rows row at 64 heads, and at 32, which it serves with two groups a workgroup. */
    std::vector<Case> rows_cases = {
        { "rows: prefill, one table", 8, 64, 65, Fill::prefill },
        { "rows: topk d=4", 8, 64, 65, Fill::topk, 4, 600 },
        { "rows: topk d=16, 513 blocks", 3, 64, 513, Fill::topk, 16, 8192 },
        { "rows: repeated pages", 6, 64, 33, Fill::repeat },
        { "rows: ragged, holes and bad pages", 7, 64, 17, Fill::ragged },
        { "rows: ragged, split", 3, 64, 17, Fill::ragged, 0, 0, true },
        { "rows: prefill, one row, split", 1, 64, 65, Fill::prefill, 0, 0, true },
        { "rows: 32 heads", 5, 32, 33, Fill::prefill },
        { "rows: 32 heads, topk d=4, split", 2, 32, 33, Fill::topk, 4, 400, true },
    };
    const char* filter = argc > 1 ? argv[1] : nullptr;
    int fails = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        if (filter && cases[i].name.find(filter) == std::string::npos) continue;
        std::mt19937 rng(20261018u + (unsigned)i);
        fails += run(cases[i], rng);
    }
    for (size_t i = 0; i < rows_cases.size(); ++i) {
        if (filter && rows_cases[i].name.find(filter) == std::string::npos) continue;
        std::mt19937 rng(20261020u + (unsigned)i);
        fails += run_rows(rows_cases[i], rng);
    }
#if !defined(RAD_EMU_BACKEND_HALO)
    /* The E4M3-cache twins against their bf16 instances. */
    std::vector<Case> fp8_cases = {
        { "fp8kv: ragged, holes and bad pages", 7, 8, 17, Fill::ragged },
        { "fp8kv: prefill, 16 heads, split", 4, 16, 33, Fill::prefill, 0, 0, true },
        { "fp8kv: topk d=4, 8 heads", 6, 8, 33, Fill::topk, 4, 400 },
        { "fp8kv: rows, ragged", 3, 64, 17, Fill::ragged },
        { "fp8kv: rows, topk d=4, split", 2, 64, 33, Fill::topk, 4, 400, true },
    };
    for (size_t i = 0; i < fp8_cases.size(); ++i) {
        if (filter && fp8_cases[i].name.find(filter) == std::string::npos) continue;
        std::mt19937 rng(20261028u + (unsigned)i);
        fails += run_fp8kv(fp8_cases[i], rng);
    }
#endif
    if (!filter || std::strstr("rowwise", filter)) {
        std::mt19937 rng(20261022u);
        fails += run_rowwise(rng);
    }
    /* T 45 over eight ranks: runs of 6, the last of 3; 37 over four: 10 and 7; 48: whole runs. */
    const struct {
        const char* name;
        int world, fresh;
    } splits[] = { { "split: heads vs rows, 8 ranks", 8, 15 },
                   { "split: heads vs rows, 8 ranks, T 300", 8, 270 },
                   { "split: heads vs rows, 4 ranks", 4, 7 },
                   { "split: heads vs rows, whole runs", 8, 18 } };
    for (size_t i = 0; i < sizeof splits / sizeof splits[0]; ++i) {
        if (filter && !std::strstr(splits[i].name, filter)) continue;
        std::mt19937 rng(20261021u + (unsigned)i);
        fails += run_split(splits[i].name, splits[i].world, splits[i].fresh, rng);
    }
#if !defined(RAD_EMU_BACKEND_HALO)
    /* Eight heads is a TP4 rank of Ling-3.0, 32 one card; a context of 40 is under the old
     * clamp by table length, 700 past it. */
    if (!filter || std::strstr("paged verify", filter)) {
        std::mt19937 rng(20261031u);
        for (int heads : { 8, 32 })
            for (int context : { 40, 700 }) fails += run_paged_verify(heads, context, rng);
    }
    /* The prefill row: the tile's own shapes and the floor under which the decode row serves. */
    if (!filter || std::strstr("paged tile", filter)) {
        struct Tile {
            const char* name;
            int heads, bs;
            std::vector<int> qlen, used;
            bool gated, gap;
        } cases[] = {
            { "tile: one sequence, tail tile", 8, 16, { 64 }, { 64 }, true, false },
            { "tile: crossing tiles, hole", 8, 16, { 40, 40 }, { 33, 130 }, false, false },
            { "tile: short sequences, block 24", 8, 24, { 17, 7, 64 }, { 0, 90, 80 }, true,
              false },
            { "tile: 32 heads, gapped cache", 32, 16, { 64 }, { 60 }, false, true },
            { "tile: under the floor refuses", 8, 16, { 17, 31 }, { 33, 90 }, false, false },
        };
        for (size_t i = 0; i < sizeof cases / sizeof cases[0]; ++i) {
            std::mt19937 rng(20261101u + (unsigned)i);
            fails += run_paged_tile(cases[i].name, cases[i].heads, cases[i].bs, cases[i].qlen,
                                    cases[i].used, cases[i].gated, cases[i].gap, rng);
        }
    }
    /* The decompressed prefill's two ops (the note's steps 1 and 3): the expand against an f64
     * GEMM, the gate + slice against its own chain. */
    if (!filter || std::strstr("expand", filter)) {
        std::vector<ExpandCase> e = {
            { "full block 8192, 16 heads", 8192, 16, 16, 0, 8192 },
            { "partial block, 300 rows", 300, 16, 16, 160, 400 },
            { "missing page, block 2", 64, 8, 16, 0, 64, 2 },
            { "odd rows 5", 5, 16, 16, 0, 5 },
            { "two rows, offset 8", 2, 16, 16, 8, 10 },
            { "one row, offset 8", 1, 16, 16, 8, 9 },
            { "32 heads, one card", 32, 32, 16, 0, 32 },
            { "history ends at the offset", 32, 8, 16, 8, 8 },
            /* The engine's issue form: the M param collapsed to the band's high, the rows
             * in the operand; the table covers the rows, not the band. */
            { "band high 8192, rows 128", 128, 4, 16, 0, 128, -1, 8192 },
        };
        for (size_t i = 0; i < e.size(); ++i) {
            std::mt19937 rng(20261127u + (unsigned)i);
            fails += run_expand(e[i], rng);
        }
    }
    if (!filter || std::strstr("gate slice", filter)) {
        std::mt19937 rng(20261128u);
        fails += run_gate_slice(rng);
    }
    /* The card geometry: the selftest's shapes, pitches and guard layout, so the host run
     * catches what the card found. */
    if (!filter || std::strstr("expand card", filter)) {
        std::vector<ExpandPitched> e = {
            { "32 heads, dead page", 32, 16, 37, 0, 33, 1 },
            { "8 heads, offset 5", 8, 16, 17, 5, 11, -1 },
        };
        for (size_t i = 0; i < e.size(); ++i) {
            std::mt19937 rng(20261129u + (unsigned)i);
            fails += run_expand_pitched(e[i], rng);
        }
        std::mt19937 rng_ms(202611299u);
        fails += run_expand_multiseq(rng_ms);
    }
    if (!filter || std::strstr("gate slice card", filter)) {
        std::vector<GatePitched> g = {
            { "gate absent, in_dim 256", 9, 32, 256, 0 },
            { "zero gate, in_dim 256", 9, 32, 256, 1 },
            { "random gate, in_dim 128", 17, 8, 128, 2 },
        };
        for (size_t i = 0; i < g.size(); ++i) {
            std::mt19937 rng(20261130u + (unsigned)i);
            fails += run_gate_pitched(g[i], rng);
        }
    }
    /* The decompressed prefill's query pack and dense expand (the chain's steps 2 and 3): the
     * pack bit for bit, the expand against an f64 GEMM in the family bound. */
    if (!filter || std::strstr("q pack", filter)) {
        std::mt19937 rng(20261201u);
        fails += run_q_pack(rng);
    }
    if (!filter || std::strstr("expand rows", filter)) {
        std::vector<ExpandRowsCase> e = {
            { "8192 page, 16 heads", 256, 16, 8192 },
            { "32 heads, 300 rows", 300, 32, 8192 },
            { "8 rows, 32 page", 8, 8, 32 },
            { "5 rows, 32 page", 5, 8, 32 },
            { "3 rows, 32 page", 3, 8, 32 },
            { "one row, 8192 page", 1, 16, 8192 },
        };
        for (size_t i = 0; i < e.size(); ++i) {
            std::mt19937 rng(20261202u + (unsigned)i);
            fails += run_expand_rows(e[i], rng);
        }
    }
#endif
    if (!filter) fails += periodic_report();
    std::printf("%d failure(s)\n", fails);
    return fails ? 1 : 0;
}
