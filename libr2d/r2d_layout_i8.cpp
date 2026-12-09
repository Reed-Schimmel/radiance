/* r2d_layout_i8.cpp -- the stored form of the int8 lm_head (logits_gemm's `lm_head` operand).
 *
 * The container holds the head as its encoding says: an int8 code plane and a bf16 scale plane per
 * (row, 128 of K). The kernel reads the two joined, each row carrying its own scales in its tail
 * (r2d_lm_row.h), so the loader produces that arrangement once at load and a row is one stream.
 *
 * The arrangement is libr4d's r4d.i8lm.r128, byte for byte, hence the same tag: the two libraries
 * serve the same containers, and a tag names the arrangement rather than the library that wrote it.
 * Nothing here interprets a code or a scale -- a relayout moves bits -- so a head laid out for one
 * library is read by the other without a conversion, and the container's own int8 plane is what is
 * read (never widened to bf16).
 *
 * Pure host code, on the loader's pool behind the container read, so it walks the planes eight
 * bytes at a time for the codes and a row at a time for the scales.
 */
#include "r2d_args.h"
#include "r2d_plugin.h"
#include "r2d_lm_row.h"

#include <cstring>

namespace {

/* `logits_gemm`'s operands: x, lm_head, logits. */
enum { kOpdHead = 1 };

/* The head's geometry from the op's parameters, and the plane selection checked against it: codes
 * [n_vocab, n_embd] and a bf16 scale per (row, 128) of the same rows. */
struct HeadGeom {
    long long NV = 0, K = 0;
};

bool roles(const RadEncoding* enc, const int* sel, int n, int* codes, int* scale) {
    if (!enc || !sel || n != 2) return false;
    for (int i = 0; i < 2; ++i)
        if (sel[i] < 0 || sel[i] >= enc->n_planes) return false;
    *codes = rad_enc_find(enc, "codes");
    *scale = rad_enc_find(enc, "scale");
    return *codes >= 0 && *scale >= 0 && sel[0] == *codes && sel[1] == *scale;
}

int head_geom(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
              const RadTensor* planes, int n, HeadGeom* g) {
    if (!p || !g) return RAD_E_INVAL;
    if (operand != kOpdHead) return RAD_E_UNSUPPORTED;
    g->NV = rad_param_geti(p, n_p, "n_vocab", 0);
    g->K  = rad_param_geti(p, n_p, "n_embd", 0);
    if (g->NV <= 0 || g->K <= 0) return RAD_E_SHAPE;
    /* The scale block is the encoding's, so a head whose width is not whole blocks is not one this
     * layout can hold the scales of. */
    if (g->K % r2d_lm::kScaleGroup) return RAD_E_SHAPE;

    /* int8 codes under a bf16 scale per (row, 128), unrotated: what the kernel reads. A rotated
     * head (transform fwht128) is a different reading of the same bytes -- its codes stand for the
     * rotated row -- and would be decoded as values by a kernel that rotated nothing, so it is
     * refused here rather than silently misread. */
    int c = -1, s = -1;
    if (!roles(enc, sel, n, &c, &s)) return RAD_E_DTYPE;
    if (!rad_enc_is(enc, "affine") || enc->transform[0] || enc->n_planes != 2)
        return RAD_E_DTYPE;
    const RadEncPlane& cp = enc->plane[c];
    const RadEncPlane& sp = enc->plane[s];
    if (cp.dtype != RAD_I8 || cp.kind != RAD_PLANE_TILED || cp.block[0] != 1 ||
        cp.block[1] != 1 || sp.dtype != RAD_BF16 || sp.kind != RAD_PLANE_TILED ||
        sp.block[0] != 1 || sp.block[1] != r2d_lm::kScaleGroup)
        return RAD_E_DTYPE;

    if (!planes) return RAD_E_INVAL;
    for (int k = 0; k < 2; ++k) {
        const long long want_rows = g->NV;
        const long long want_cols = k == 0 ? g->K : g->K / r2d_lm::kScaleGroup;
        if (planes[k].rank != 2 || planes[k].shape[0] != want_rows ||
            planes[k].shape[1] != want_cols)
            return RAD_E_SHAPE;
    }
    return RAD_OK;
}

void layout_head(const HeadGeom& g, RadLayout* out) {
    const long long stride = r2d_lm::row_bytes(g.K);
    std::memset(out, 0, sizeof *out);
    out->tag   = "r4d.i8lm.r128";
    out->dtype = RAD_I8;
    out->rank  = 2;
    out->shape[0] = g.NV;
    out->shape[1] = stride;   /* the stored width, which the tail scales widen past n_embd */
    out->align = 16;          /* a lane's sixteen codes are one 16-byte load */
    out->bytes = g.NV * stride;
}

}  /* namespace */

extern "C" int r2d_layout_i8_head(const RadParam* p, int n_p, int operand,
                                  const RadEncoding* enc, const int* sel, const RadTensor* planes,
                                  int n, RadLayout* out) {
    HeadGeom g;
    const int rc = head_geom(p, n_p, operand, enc, sel, planes, n, &g);
    if (rc != RAD_OK) return rc;
    layout_head(g, out);
    return RAD_OK;
}

/* The planes as they lie, into the arrangement above. One pass over the rows: each row written
 * once, its codes then its scales, then its padding cleared, so a mapped or pageable destination is
 * touched once a row and reads at the container's rate. */
extern "C" int r2d_relayout_i8_head(const RadParam* p, int n_p, int operand,
                                    const RadEncoding* enc, const int* sel,
                                    const RadTensor* planes, int n, void* dst,
                                    int64_t dst_bytes) {
    HeadGeom g;
    const int rc = head_geom(p, n_p, operand, enc, sel, planes, n, &g);
    if (rc != RAD_OK) return rc;
    if (!dst || !planes[0].data || !planes[1].data) return RAD_E_INVAL;
    const long long stride = r2d_lm::row_bytes(g.K);
    const long long used   = r2d_lm::row_used(g.K);
    if (dst_bytes < g.NV * stride) return RAD_E_SHAPE;
    const int64_t sk = g.K / r2d_lm::kScaleGroup;
    const uint8_t* codes = (const uint8_t*)planes[0].data;
    const uint16_t* sc   = (const uint16_t*)planes[1].data;
    uint8_t* d = (uint8_t*)dst;
    for (long long r = 0; r < g.NV; ++r) {
        uint8_t* row = d + r * stride;
        std::memcpy(row, codes + r * g.K, (size_t)g.K);
        std::memcpy(row + g.K, sc + r * sk, (size_t)(2 * sk));
        if (stride > used) std::memset(row + used, 0, (size_t)(stride - used));
    }
    if (dst_bytes > g.NV * stride) std::memset(d + g.NV * stride, 0, (size_t)(dst_bytes - g.NV * stride));
    return RAD_OK;
}

/* The inverse: the stored bytes back into the two planes. A tool that holds the container's
 * arrangement but not its planes (rad-kbench, the runtime oracle) asks the dense reference its
 * question through this; without it the reference would read a row's tail as codes. */
extern "C" int r2d_unrelayout_i8_head(const RadParam* p, int n_p, int operand,
                                      const RadEncoding* enc, const int* sel, const void* src,
                                      int64_t src_bytes, const RadTensor* planes, int n) {
    HeadGeom g;
    const int rc = head_geom(p, n_p, operand, enc, sel, planes, n, &g);
    if (rc != RAD_OK) return rc;
    if (!src || src_bytes < g.NV * r2d_lm::row_bytes(g.K) || !planes[0].data || !planes[1].data)
        return RAD_E_SHAPE;
    const long long stride = r2d_lm::row_bytes(g.K);
    const int64_t sk = g.K / r2d_lm::kScaleGroup;
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* codes = (uint8_t*)planes[0].data;
    uint16_t* sc   = (uint16_t*)planes[1].data;
    for (long long r = 0; r < g.NV; ++r) {
        std::memcpy(codes + r * g.K, s + r * stride, (size_t)g.K);
        std::memcpy(sc + r * sk, s + r * stride + g.K, (size_t)(2 * sk));
    }
    return RAD_OK;
}
