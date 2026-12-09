/* r2d_layout.cpp -- what libr2d's i8a8h GEMM stores for an IQ8R weight's scale (host code).
 *
 *   b       int8 codes, rotated 128 wide: read where they lie, so the row asks for nothing.
 *   b_scale one bf16 a (row, 256 of K): the product of the stored u8 level and the bf16 row level,
 *           rounded once, which is the number the fold multiplies by.
 *
 * libquant stores IQ8R (codes=i8 group=256 scale=u8 scale2=bf16 block2=1x* transform=fwht128) as
 * three planes, so the declaration takes two of them as one operand. Joining them is a load-time
 * job: the two levels multiply to one bf16 a group, and the GEMM reads one scale a group rather than
 * two streams and a product on the hot path.
 *
 * The product is `(float)u8 * (float)bf16` in f32 and then one rounding to bf16 -- the same
 * expression, in the same order, that enc_selection_logical (core/format/encoding.cpp) writes when a
 * tool hands a reference the decoded operand, so a kernel reading this plane and libref reading the
 * planes' product see the same scale, bit for bit. `unrelayout` does not exist: a product of two
 * levels does not come apart, and the rows that read this plane are checked against the reference
 * that way (abi/rad_abi.h).
 *
 * A weight stored with a single bf16 level at the same 256-column group is read where it lies: its
 * plane already is the bf16 (row, group) stream, so both spellings reach the kernel as one form.
 */
#include "r2d_args.h"
#include "r2d_plugin.h"

#include <cstring>

namespace {

enum { kIQ8RGroup = 256 };

/* IQ8R's encoding: an affine grid of int8 codes rotated 128 wide, with a scale per 256 of K that is
 * either one bf16 level or a u8 level under a bf16 one. */
bool iq8r_enc(const RadEncoding* e, long long group) {
    if (!e || group != kIQ8RGroup) return false;
    if (!rad_enc_is(e, "affine") || std::strncmp(e->transform, "fwht128", RAD_ENC_STR) != 0)
        return false;
    if (e->n_planes < 2 || e->n_planes > 3) return false;
    if (e->plane[0].dtype != RAD_I8 || e->plane[0].kind != RAD_PLANE_TILED ||
        e->plane[0].block[0] != 1 || e->plane[0].block[1] != 1)
        return false;
    const int s1 = rad_enc_find(e, "scale");
    const int s2 = rad_enc_find(e, "scale.1");
    if (s1 < 0) return false;
    const RadEncPlane& p1 = e->plane[s1];
    if (p1.kind != RAD_PLANE_TILED || p1.block[0] != 1 || p1.block[1] != kIQ8RGroup) return false;
    if (s2 < 0) return p1.dtype == RAD_BF16 && e->n_planes == 2;
    const RadEncPlane& p2 = e->plane[s2];
    return p1.dtype == RAD_U8 && p2.kind == RAD_PLANE_TILED && p2.dtype == RAD_BF16 &&
           p2.block[0] == 1 && p2.block[1] == 0;
}

/* The geometry a hook is asked about: gemm_nt_q's N and K, and the group the band fixes. */
bool iq8r_geom(const RadParam* p, int n_p, long long* N, long long* K, long long* ng) {
    const long long n = rad_param_getdim(p, n_p, "N", 0);
    const long long k = rad_param_getdim(p, n_p, "K", 0);
    if (n <= 0 || k <= 0 || k % kIQ8RGroup) return false;
    if (rad_param_getdim(p, n_p, "group", kIQ8RGroup) != kIQ8RGroup) return false;
    *N = n;
    *K = k;
    *ng = k / kIQ8RGroup;
    return true;
}

/* A plane's extents cover the geometry the kernel will read. */
bool plane_dims(const RadTensor& t, long long rows, long long cols) {
    return t.rank >= 2 && t.shape[0] >= rows && t.shape[1] >= cols;
}

}  /* namespace */

/* gemm_nt_q's weight operands, in schema order: 2 is `b` (the codes), 3 is `b_scale`. */
extern "C" int r2d_rad_layout_iq8r(const RadParam* p, int n_p, int operand,
                                   const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                   int n_planes, RadLayout* out) {
    if (!out || !pl) return RAD_E_INVAL;
    if (operand != 2 && operand != 3) return RAD_E_UNSUPPORTED;
    long long N = 0, K = 0, ng = 0;
    if (!iq8r_geom(p, n_p, &N, &K, &ng)) return RAD_E_SHAPE;
    if (!iq8r_enc(enc, kIQ8RGroup)) return RAD_E_DTYPE;

    if (operand == 2) {
        /* The codes, row-major and rotated, exactly as the container holds them: the kernel walks
         * them where they lie, so this row can also read a weight that is mapped rather than
         * copied. */
        if (n_planes != 1 || std::strcmp(enc->plane[sel[0]].role, "codes") != 0)
            return RAD_E_SHAPE;
        if (!plane_dims(pl[0], N, K)) return RAD_E_SHAPE;
        return RAD_E_UNSUPPORTED;
    }

    std::memset(out, 0, sizeof(*out));
    if (n_planes == 1) {
        /* One bf16 level a group, stored where it lies. */
        if (std::strcmp(enc->plane[sel[0]].role, "scale") != 0) return RAD_E_SHAPE;
        if (enc->plane[sel[0]].dtype != RAD_BF16) return RAD_E_DTYPE;
        if (!plane_dims(pl[0], N, ng)) return RAD_E_SHAPE;
        return RAD_E_UNSUPPORTED;
    }
    if (n_planes != 2) return RAD_E_SHAPE;
    if (std::strcmp(enc->plane[sel[0]].role, "scale") != 0 ||
        std::strcmp(enc->plane[sel[1]].role, "scale.1") != 0)
        return RAD_E_SHAPE;
    if (enc->plane[sel[0]].dtype != RAD_U8 || enc->plane[sel[1]].dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (!plane_dims(pl[0], N, ng) || !plane_dims(pl[1], N, 1)) return RAD_E_SHAPE;

    out->tag   = "r2d.iq8r.s.bf16";
    out->dtype = RAD_BF16;
    out->rank  = 2;
    out->shape[0] = N;
    out->shape[1] = ng;
    out->align = 2;                 /* bf16 scalars, read one a group */
    out->bytes = N * ng * 2;
    return RAD_OK;
}

extern "C" int r2d_rad_relayout_iq8r(const RadParam* p, int n_p, int operand,
                                     const RadEncoding* enc, const int* sel, const RadTensor* pl,
                                     int n_planes, void* dst, int64_t dst_bytes) {
    RadLayout L{};
    const int rc = r2d_rad_layout_iq8r(p, n_p, operand, enc, sel, pl, n_planes, &L);
    if (rc == RAD_E_UNSUPPORTED) return RAD_E_UNSUPPORTED;
    if (rc != RAD_OK) return rc;
    if (!dst || dst_bytes != L.bytes || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const long long nr = L.shape[0], ng = L.shape[1];
    const long long s1_rs = pl[0].rank >= 2 ? pl[0].stride[0] : ng;
    uint16_t* d = (uint16_t*)dst;
    for (long long r = 0; r < nr; ++r) {
        const uint8_t* s1 = (const uint8_t*)pl[0].data + r * s1_rs;
        const float s2 = rad_load_f32(pl[1].data, RAD_BF16,
                                      (pl[1].rank >= 2 ? r * pl[1].stride[0] : r));
        for (long long kb = 0; kb < ng; ++kb)
            rad_store_f32(d, RAD_BF16, r * ng + kb, (float)s1[kb] * s2);
    }
    return RAD_OK;
}
