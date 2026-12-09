/* rad_calib_ernie_exp.h -- Raw activation stream recorder for ERNIE-5.5 routed experts.
 *
 * Streams minimal host-copied activations per MoE layer in [--calib-layers lo:hi) to
 * `<calib-dir>/raw/` for offline reduction into per-expert RADGRAM2 Hessians:
 *   - Rank 0: `L<L>.lat.bin` (unrotated 2048-wide bf16 latent inputs, `w.h.x`).
 *   - All ranks: `L<L>.r<rank>.exp.bin` (eoff, pass-relative tok_idx, rotated i8 eff, group 128).
 */
#ifndef RAD_CALIB_ERNIE_EXP_H
#define RAD_CALIB_ERNIE_EXP_H

#include <arch/rad_arch.h>
#include <arch/rad_block_moe_q.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace rad {
namespace arch {

struct ErnieExpCalib {
    static constexpr int64_t  kDim         = 2048;
    static constexpr int64_t  kTopK        = 10;
    static constexpr int64_t  kTotalLayers = 46; /* trunk 1..42 + DSpark 43..45 */
    static constexpr int64_t  kScales      = kDim / RAD_SCALE_GROUP;
    static constexpr uint32_t kLatMagic    = 0x4C415431u; /* "LAT1" */
    static constexpr uint32_t kExpMagic    = 0x45585031u; /* "EXP1" */

    struct LayerState {
        bool    active   = false;
        bool    done     = false;
        int     layer    = 0;
        int64_t ne       = 0;
        int64_t top_k    = kTopK;
        int64_t tok_seen = 0;
        FILE*   f_lat    = nullptr;
        FILE*   f_exp    = nullptr;
        std::vector<int32_t> gid;
    };

    bool        on = false;
    int         rank = 0;
    int64_t     lo = 0, hi = 0, target = 0, max_rows = 0, max_slots = 0;
    std::string raw_dir;

    std::vector<LayerState> layers;
    std::vector<int32_t>    eoff_host, sorted_host, tok_idx_host;
    std::vector<uint16_t>   lat_host;
    std::vector<int8_t>     eff_q_host;
    std::vector<float>      eff_s_host;

    ~ErnieExpCalib() {
        for (LayerState& L : layers) close_layer(L);
    }

    static void close_layer(LayerState& L) {
        if (L.f_lat) { std::fclose(L.f_lat); L.f_lat = nullptr; }
        if (L.f_exp) { std::fclose(L.f_exp); L.f_exp = nullptr; }
    }

    void init(const RadBuildCtx* ctx, const Geom& g) {
        for (LayerState& L : layers) close_layer(L);
        on = false;
        layers.clear();
        raw_dir.clear();
        lo = hi = target = max_rows = max_slots = 0;
        rank = g.rank;
        if (!ctx || !ctx->calib_dir || !*ctx->calib_dir) return;
        if (ctx->calib_layer_hi <= 0 || ctx->calib_layer_lo < 1) return;
        const int64_t c_lo = std::max<int64_t>(1, ctx->calib_layer_lo);
        const int64_t c_hi = std::min<int64_t>(ctx->calib_layer_hi, kTotalLayers);
        if (c_lo >= c_hi) return;
        raw_dir = std::string(ctx->calib_dir) + "/raw";
        lo = c_lo;
        hi = c_hi;
        target = ctx->calib_tokens;
        on = true;
        layers.resize((size_t)(hi - lo));
    }

    int declare_shared(int64_t pass_rows) {
        if (!on) return RAD_OK;
        max_rows = std::max<int64_t>(1, pass_rows);
        max_slots = max_rows * kTopK;
        eoff_host.clear();
        sorted_host.assign((size_t)max_slots, -1);
        tok_idx_host.assign((size_t)max_slots, -1);
        if (rank == 0) lat_host.assign((size_t)(max_rows * kDim), 0);
        eff_q_host.assign((size_t)(max_slots * kDim), 0);
        eff_s_host.assign((size_t)(max_slots * kScales), 0.0f);
        return RAD_OK;
    }

    static FILE* open_stream(const char* path, const int32_t hdr[3]) {
        FILE* f = std::fopen(path, "wb");
        if (!f) return nullptr;
        std::setvbuf(f, nullptr, _IOFBF, 4 << 20);
        if (std::fwrite(hdr, sizeof(int32_t), 3, f) != 3) {
            std::fclose(f);
            return nullptr;
        }
        return f;
    }

    bool open_layer(LayerState& L, const MoeQ& mq) {
        std::error_code ec;
        std::filesystem::create_directories(raw_dir, ec);
        if (ec) return false;

        L.active = true;
        L.layer = mq.layer;
        L.ne = mq.c.n_expert;
        L.top_k = mq.c.top_k;
        L.gid.resize((size_t)L.ne);
        for (int64_t e = 0; e < L.ne; ++e) L.gid[(size_t)e] = (int32_t)mq.gid(e);

        char path[512];
        if (rank == 0) {
            std::snprintf(path, sizeof path, "%s/L%d.lat.bin", raw_dir.c_str(), L.layer);
            const int32_t hdr[3] = { (int32_t)kLatMagic, (int32_t)L.layer, (int32_t)kDim };
            L.f_lat = open_stream(path, hdr);
            if (!L.f_lat) return false;
        }
        std::snprintf(path, sizeof path, "%s/L%d.r%d.exp.bin", raw_dir.c_str(), L.layer, rank);
        const int32_t hdr[3] = { (int32_t)kExpMagic, (int32_t)L.layer, (int32_t)L.ne };
        L.f_exp = open_stream(path, hdr);
        if (!L.f_exp) return false;
        return L.ne <= 0 || std::fwrite(L.gid.data(), sizeof(int32_t), (size_t)L.ne, L.f_exp) ==
                                (size_t)L.ne;
    }

    static void hook(RadCtx* c, void* arg, int layer, int64_t r0, int64_t rows, const MoeQ& mq) {
        if (arg) static_cast<ErnieExpCalib*>(arg)->pass(c, layer, r0, rows, mq);
    }

    void pass(RadCtx* c, int layer, int64_t r0, int64_t rows, const MoeQ& mq) {
        if (!on || target <= 0 || layer < lo || layer >= hi || rows <= 0) return;
        LayerState& L = layers[(size_t)(layer - lo)];
        if (L.done) return;

        if (mq.g.n_embd != kDim || mq.c.n_ff_exp != kDim || mq.c.top_k != kTopK ||
            !mq.w.eff.q8_fed || mq.w.eff.g8 != RAD_SCALE_GROUP ||
            !mq.w.eff.cq() || !mq.w.eff.cs()) {
            rad_step_fail(c, "ernie55: expert calibration requires rotated int8 group-128 experts");
            return;
        }
        if (rows > max_rows || rows * kTopK > max_slots) {
            rad_step_fail(c, "ernie55: expert calibration pass exceeded declared row capacity");
            return;
        }
        if (!L.active && !open_layer(L, mq)) {
            close_layer(L);
            rad_step_fail(c, "ernie55: failed opening raw expert calibration stream");
            return;
        }

        const int64_t ne = L.ne, pass_slots = rows * L.top_k;
        RadStream st = rad_stream(c);
        eoff_host.resize((size_t)(ne + 1));

        if (rad_memcpy_async(eoff_host.data(), rad_buf_ptr(c, mq.w.eoff),
                             (ne + 1) * (int64_t)sizeof(int32_t), st) < 0 ||
            rad_memcpy_async(sorted_host.data(), rad_buf_ptr(c, mq.w.sorted),
                             pass_slots * (int64_t)sizeof(int32_t), st) < 0 ||
            (rank == 0 &&
             rad_memcpy_async(lat_host.data(),
                              (const char*)rad_buf_ptr(c, mq.w.h.x) +
                                  r0 * kDim * (int64_t)sizeof(uint16_t),
                              rows * kDim * (int64_t)sizeof(uint16_t), st) < 0) ||
            rad_stream_sync(st) < 0) {
            rad_step_fail(c, "ernie55: expert calibration readback failed");
            return;
        }

        const int64_t n_act = std::max<int64_t>(0, std::min<int64_t>(eoff_host[(size_t)ne],
                                                                     pass_slots));
        for (int64_t j = 0; j < n_act; ++j) {
            const int32_t sv = sorted_host[(size_t)j];
            tok_idx_host[(size_t)j] = (sv >= 0 && sv < pass_slots) ? (sv / (int32_t)L.top_k) : -1;
        }
        if (n_act > 0 &&
            (rad_memcpy_async(eff_q_host.data(), rad_buf_ptr(c, mq.w.eff.cq()),
                              n_act * kDim, st) < 0 ||
             rad_memcpy_async(eff_s_host.data(), rad_buf_ptr(c, mq.w.eff.cs()),
                              n_act * kScales * (int64_t)sizeof(float), st) < 0 ||
             rad_stream_sync(st) < 0)) {
            rad_step_fail(c, "ernie55: expert calibration eff readback failed");
            return;
        }

        bool ok = true;
        if (rank == 0) {
            const int32_t r32 = (int32_t)rows;
            ok &= std::fwrite(&r32, sizeof(int32_t), 1, L.f_lat) == 1 &&
                  std::fwrite(lat_host.data(), sizeof(uint16_t), (size_t)(rows * kDim), L.f_lat) ==
                      (size_t)(rows * kDim);
        }
        const int32_t rec_hdr[3] = { (int32_t)rows, (int32_t)L.tok_seen, (int32_t)n_act };
        ok &= std::fwrite(rec_hdr, sizeof(int32_t), 3, L.f_exp) == 3 &&
              std::fwrite(eoff_host.data(), sizeof(int32_t), (size_t)(ne + 1), L.f_exp) ==
                  (size_t)(ne + 1);
        if (n_act > 0) {
            ok &= std::fwrite(tok_idx_host.data(), sizeof(int32_t), (size_t)n_act, L.f_exp) ==
                      (size_t)n_act &&
                  std::fwrite(eff_q_host.data(), sizeof(int8_t), (size_t)(n_act * kDim), L.f_exp) ==
                      (size_t)(n_act * kDim) &&
                  std::fwrite(eff_s_host.data(), sizeof(float), (size_t)(n_act * kScales),
                              L.f_exp) == (size_t)(n_act * kScales);
        }
        if (!ok) {
            close_layer(L);
            rad_step_fail(c, "ernie55: failed writing raw expert calibration record");
            return;
        }

        L.tok_seen += rows;
        if (L.tok_seen >= target) {
            if (L.f_lat) std::fflush(L.f_lat);
            if (L.f_exp) std::fflush(L.f_exp);
            close_layer(L);
            L.done = true;
            if (rank == 0)
                std::fprintf(stderr, "radiance: ernie55 expert stream closed layer %d after %lld "
                                     "tokens in %s\n",
                             L.layer, (long long)L.tok_seen, raw_dir.c_str());
        }
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* RAD_CALIB_ERNIE_EXP_H */
