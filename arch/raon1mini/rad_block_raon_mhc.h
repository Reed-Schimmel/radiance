/* Raon-1's multi-stream residual (Raon_mHC): four residual streams in one streams*n_embd wide
 * row, packed exactly like GLM's ManifoldConn but with different mathematics. read() runs the
 * selector route — one RMS-scaled GEMM whose columns become two sigmoid gates and a Helmert chart
 * point — aggregates the block input with h_pre, and saves h_post/h_res; write() mixes the streams
 * by h_res and injects the branch back into every stream. The write destination must not alias the
 * stream buffer: each output stream reads every original input stream. */
#ifndef RAD_BLOCK_RAON_MHC_H
#define RAD_BLOCK_RAON_MHC_H
#include <arch/rad_arch.h>
#include <cmath>

namespace rad {
namespace arch {
struct RaonMhc {
    struct Config {
        int64_t streams = 4;
        double eps = 1e-5, post_factor = 2.0;
    };
    /* Checkpoint names: the fused triple the GGUF ships per mHC site. */
    struct Src {
        const char *fn = nullptr, *scale = nullptr, *base = nullptr;
    };
    struct Wire {
        rad_buf h = 0;            // packed streams row (streams * n_embd wide)
        rad_buf x = 0;            // the block input (n_embd wide), written by read()
        rad_buf y = 0;            // the block's branch output, consumed by write()
        rad_buf out = 0;          // the rewritten streams row, written by write()
        rad_buf hpre = 0, hpost = 0, hres = 0;  // f32 coefficients (M, s), (M, s), (M, s, s)
    };
    Geom g{};
    Config c{};
    Wire w{};
    rad_weight w_fn = 0, w_scale = 0, w_base = 0;
    rad_op op_route = 0, op_agg = 0, op_mix = 0;

    int declare(RadBuilder* b, Names& nm, const Geom& geom, int layer, const char* name,
                const Config& cfg, const Wire& wire, const Src& src) {
        g = geom;
        c = cfg;
        w = wire;
        const int64_t s = c.streams;
        if (!b || !name || !src.fn || !src.scale || !src.base ||
            g.n_embd < 1 || g.max_tok < 1 || s < 2 || s > 8 || !std::isfinite(c.eps) ||
            c.eps <= 0 || !std::isfinite(c.post_factor) || !w.h || !w.x || !w.y || !w.out ||
            !w.hpre || !w.hpost || !w.hres || w.h == w.out || w.h == w.x || w.x == w.out ||
            w.y == w.out)
            return RAD_E_INVAL;
        const int64_t hn = s * g.n_embd, sel = 2 * s + (s - 1) * (s - 1);
        const char *f_fn = nm.f("%s.fn", name), *f_scale = nm.f("%s.scale", name),
                   *f_base = nm.f("%s.base", name);
        RAD_ARCH_TRY(map_copy(b, f_fn, src.fn));
        RAD_ARCH_TRY(map_copy(b, f_scale, src.scale));
        RAD_ARCH_TRY(map_copy(b, f_base, src.base));
        // fn is model dtype in the checkpoint; scale and base are f32. All tiny, all replicated.
        w_fn = decl_w(b, f_fn, RAD_BF16, { sel, hn }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                      grp_layer(layer));
        w_scale = decl_w(b, f_scale, RAD_F32, { 4 }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                         grp_layer(layer));
        w_base = decl_w(b, f_base, RAD_F32, { sel }, RAD_ACCESS_PER_TOKEN, RAD_SHARD_NONE,
                        grp_layer(layer));
        if (!w_fn || !w_scale || !w_base) return RAD_E_INVAL;
        op_route = rw(b,
                      RAD_OP(b, "raon_mhc_route",
                             RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok),
                                        RAD_INT("n", g.n_embd), RAD_INT("streams", c.streams),
                                        RAD_F64("eps", c.eps),
                                        RAD_F64("post_factor", c.post_factor),
                                        RAD_STR("dtype", g.dtype)),
                             RAD_WEIGHTS(w_fn, w_scale, w_base)),
                      { w.h }, { w.hpre, w.hpost, w.hres });
        op_agg = rw(b,
                    RAD_OP(b, "raon_mhc_agg",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                      RAD_INT("streams", c.streams), RAD_STR("dtype", g.dtype)),
                           RAD_NOWEIGHTS),
                    { w.h, w.hpre }, { w.x });
        op_mix = rw(b,
                    RAD_OP(b, "raon_mhc_mix",
                           RAD_PARAMS(RAD_RANGE("M", 1, g.max_tok), RAD_INT("n", g.n_embd),
                                      RAD_INT("streams", c.streams), RAD_STR("dtype", g.dtype)),
                           RAD_NOWEIGHTS),
                    { w.h, w.y, w.hpost, w.hres }, { w.out });
        return op_route && op_agg && op_mix ? RAD_OK : RAD_E_INVAL;
    }
    void read(RadCtx* ctx, int64_t rows) const {
        RAD_ISSUE_N(ctx, op_route, rows, brows(w.h, rows), RAD_W(w_fn), RAD_W(w_scale),
                    RAD_W(w_base), brows(w.hpre, rows), brows(w.hpost, rows),
                    brows(w.hres, rows));
        RAD_ISSUE_N(ctx, op_agg, rows, brows(w.h, rows), brows(w.hpre, rows), brows(w.x, rows));
    }
    void write(RadCtx* ctx, int64_t rows) const {
        RAD_ISSUE_N(ctx, op_mix, rows, brows(w.h, rows), brows(w.y, rows), brows(w.hpost, rows),
                    brows(w.hres, rows), brows(w.out, rows));
    }
};
}  // namespace arch
}  // namespace rad
#endif
