/* dflash2.h -- wire rad_block_dflash2.h onto a Raon-1-mini trunk.
 *
 * KRAFTON's Raon-1-mini-DFlash2 (`DFlash2DraftModel`) conditions on all four mHC streams at each
 * tapped trunk layer: target_streams_per_layer = 4, target_feature_size = 51200 = 5 x 4 x 2560.
 * RaonTaps copies all four streams of each tapped layer side by side into the tap buffer so the
 * shared DFlash2 block sees 20 tap columns.
 */
#pragma once

#include <arch/rad_block_dflash2.h>
#include <arch/rad_linear.h>

#include <cstring>

namespace raon1mini {
using namespace rad::arch;

inline bool raon_draft_is_dflash2(const RadModelMeta* meta) {
    const char* da = rad_meta_gets(meta, "draft.architectures", "");
    return da && std::strstr(da, "DFlash2");
}

constexpr int64_t kRaonDf2Prefetch = (int64_t)12 << 20;

/* Captures all four mHC streams at each tapped trunk layer into a [rows, n * 4 * n_embd] bf16
 * tap buffer via one cast op. */
struct RaonTaps {
    enum { MAX_LAYERS = 8, STREAMS = 4 };

    int     n = 0;
    int     layer[MAX_LAYERS] = {};
    rad_buf src = 0;
    rad_op  op = 0;

    int read(const RadModelMeta* meta, int64_t n_layer) {
        n = 0;
        if (!raon_draft_is_dflash2(meta)) return 0;
        n = parse_layer_ids(rad_meta_gets(meta, "draft.dflash_config.target_layer_ids", nullptr),
                            n_layer, layer, MAX_LAYERS);
        return n;
    }

    int declare(RadBuilder* b, Names& nm, const Geom& g, int64_t rows, rad_buf streams) {
        if (n <= 0) return RAD_OK;
        src = decl_b(b, nm.f("dflash_src"), RAD_BF16,
                     {rows, (int64_t)n * STREAMS * g.n_embd});
        if (!src) return RAD_E_INVAL;
        op = cast_op(b, rows, g.n_embd, "bf16", "bf16", streams, src);
        return op ? RAD_OK : RAD_E_INVAL;
    }

    void issue(RadCtx* c, rad_buf streams, int64_t rows, int64_t l, int64_t n_embd) const {
        if (!op) return;
        for (int t = 0; t < n; ++t) {
            if (layer[t] != l) continue;
            for (int s = 0; s < STREAMS; ++s)
                RAD_ISSUE(c, op, bcol(streams, (int64_t)s * n_embd, n_embd, rows),
                          bcol(src, ((int64_t)t * STREAMS + s) * n_embd, n_embd, rows));
        }
    }
};

inline int declare_raon_dflash2(Dflash2* ds, Dflash2::Wire* w, rad_kvgroup* kv, RadBuilder* b,
                                Names& nm, const RadModelMeta* meta, const RadBuildCtx* ctx,
                                const Geom& target, const RaonTaps& taps, int base_layer,
                                rad_weight tok_embd, rad_weight head_w) {
    if (!ds || !w || !kv || !b) return RAD_E_INVAL;
    const int64_t streams =
        rad_meta_geti(meta, "draft.dflash_config.target_streams_per_layer", RaonTaps::STREAMS);
    if (streams != RaonTaps::STREAMS) {
        fprintf(stderr, "radiance: raon1mini: the DFlash2 drafter reads %lld streams a tapped "
                        "layer and this trunk carries %d mHC streams; they are not the same "
                        "model\n", (long long)streams, (int)RaonTaps::STREAMS);
        return RAD_E_UNSUPPORTED;
    }
    const int64_t want_feat = (int64_t)taps.n * RaonTaps::STREAMS * target.n_embd;
    const int64_t feat = rad_meta_geti(meta, "draft.dflash_config.target_feature_size", 0);
    if (feat > 0 && feat != want_feat) {
        fprintf(stderr, "radiance: raon1mini: the DFlash2 drafter's fc was trained on %lld "
                        "feature columns and the taps give %lld (%d layers x %d streams x %lld "
                        "wide); they are not the same model\n",
                (long long)feat, (long long)want_feat, taps.n, (int)RaonTaps::STREAMS,
                (long long)target.n_embd);
        return RAD_E_UNSUPPORTED;
    }
    const int64_t emb = rad_meta_geti(meta, "draft.dflash_config.target_embedding_size", 0);
    if (emb > 0 && emb != target.n_embd) {
        fprintf(stderr, "radiance: raon1mini: the DFlash2 drafter's embedding is %lld wide and "
                        "this trunk is %lld wide; they are not the same model\n",
                (long long)emb, (long long)target.n_embd);
        return RAD_E_UNSUPPORTED;
    }

    Dflash2MetaOpts o{};
    o.tag          = "DFlash2";
    o.log_prefix   = "radiance: raon1mini";
    o.base_layer   = base_layer;
    o.n_taps       = taps.n * RaonTaps::STREAMS;
    o.prefetch     = ctx->weight_prefetch_off ? 0 : kRaonDf2Prefetch;
    o.src_buf      = taps.src;
    o.tok_embd     = tok_embd;
    o.head_w       = head_w;
    o.rerank_bf16  = true;
    o.kv_repl_ok   = true;
    o.check_embd   = true;
    o.short_block  = true;
    o.probe_i8     = true;
    o.allow_escale = true;
    o.allow_logits = true;
    o.allow_couple = true;
    return declare_dflash2_from_meta(b, nm, meta, ctx, target, o, ds, w, kv);
}

}  /* namespace raon1mini */
