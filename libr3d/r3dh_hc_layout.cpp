/* The hc_read / mtp_enter weight hooks (E4M3 rows, an f32 scale per group in each row's tail),
 * extracted from kernelcommon/rad_gpu_fp8_layout.h at libhalo's settings (RAD_FP8L_IS_R4D 0) with the
 * halo -> r3dh rename, as r3dh_i8_layout.cpp does for the int8 hooks: libr3d does not instantiate the
 * whole header. Host-only C++. */
#include "r3dh_args.h"
#include "r3dh_enc.h"
#include "r3dh_hc_fp8.h"

#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
void ffill(RadLayout* out, const char* tag, uint32_t dt, long long d0, long long d1,
           long long bytes) {
    std::memset(out, 0, sizeof(*out));
    out->tag = tag;
    out->dtype = dt;
    out->rank = 2;
    out->shape[0] = d0;
    out->shape[1] = d1;
    out->align = 16;   /* 16-byte loads; see the padding note in r3dh_hc_fp8.h */
    out->bytes = bytes;
}
/* Operand indices of hc_read -- see oHcRead in r4d_rows.cpp. */
enum { HCL_DOWN = 2, HCL_UP = 3 };

struct HGeom { long long rows, K, G; };

int hgeom(const RadParam* p, int n_p, int operand, HGeom* g) {
    const long long n  = r3dh_pgeti_or(p, n_p, "n", 0);
    const long long hc = r3dh_pgeti_or(p, n_p, "hc", 0);
    const long long lr = r3dh_pgeti_or(p, n_p, "lowrank", 0);
    if (n <= 0 || hc <= 0 || lr <= 0) return RAD_E_SHAPE;
    if (operand == HCL_DOWN)    { g->rows = lr;     g->K = hc * n; g->G = r3dh_hc8::down_group(g->K); }
    else if (operand == HCL_UP) { g->rows = hc * n; g->K = lr;     g->G = r3dh_hc8::up_group(g->K); }
    else return RAD_E_UNSUPPORTED;
    if (!r3dh_hc8::group_ok(g->K, g->G)) return RAD_E_SHAPE;
    return RAD_OK;
}

enum { MTL_FCH = 4, MTL_FCE = 5 };   /* oMtpEnter in r3d_rows.cpp */

int mgeom(const RadParam* p, int n_p, int operand, HGeom* g) {
    if (operand != MTL_FCH && operand != MTL_FCE) return RAD_E_UNSUPPORTED;
    const long long n = r3dh_pgeti_or(p, n_p, "n", 0);
    if (n <= 0) return RAD_E_SHAPE;
    g->rows = n; g->K = n; g->G = r3dh_hc8::kDownGroup;
    if (!r3dh_hc8::group_ok(g->K, g->G)) return RAD_E_SHAPE;
    return RAD_OK;
}

}  /* namespace */

/* ---- hc_read's mixing matrices and mtp_enter's fc: e4m3 codes with an f32 scale per group of
 * the row, the scales in the row's tail and the row padded to 16 bytes. */
namespace {
static inline float hc_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

static inline uint8_t hc_f32_to_e4m3fn(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    const uint8_t sign = (uint8_t)((u >> 24) & 0x80u);
    const uint32_t au = u & 0x7FFFFFFFu;
    float ax;
    std::memcpy(&ax, &au, sizeof ax);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (ax < 0.015625f) {
        int m = (int)std::lrintf(ax * 512.0f);
        if (m >= 8) return (uint8_t)(sign | 0x08u);
        return (uint8_t)(sign | (uint8_t)m);
    }
    int exp_e = (int)((au >> 23) & 0xFFu) - 127 + 7;
    const uint32_t mant = au & 0x7FFFFFu;
    const uint32_t round_bit = 1u << 19;
    const uint32_t sticky = mant & (round_bit - 1u);
    const uint32_t lsb = (mant >> 20) & 1u;
    uint32_t m3 = (mant >> 20) + (((mant & round_bit) && (sticky || lsb)) ? 1u : 0u);
    if (m3 == 8u) { m3 = 0u; ++exp_e; }
    if (exp_e >= 15 && m3 >= 7u) { exp_e = 15; m3 = 6u; }
    return (uint8_t)(sign | (uint8_t)((exp_e << 3) | m3));
}

int hcrows_enc_layout(const HGeom& g, const char* tag, const RadEncoding* enc, const int* sel,
                      const RadTensor* pl, int n, RadLayout* out) {
    if (!out || !pl) return RAD_E_INVAL;
    const long long stride = r3dh_hc8::row_bytes(g.K, g.G);
    /* Allow on-the-fly BF16 -> E4M3 group-quantisation when the model stores plain BF16 HC weights
     * and the arch requests E4M3 (RADIANCE_HC_QUANT_E4M3=1). */
    if (n == 1 && pl[0].dtype == RAD_BF16
        && (!enc || enc->scheme[0] == '\0' || std::strcmp(enc->scheme, "plain") == 0)) {
        if (!r3dh_enc::dims(pl[0], g.rows, g.K)) return RAD_E_SHAPE;
        ffill(out, tag, RAD_F8E4M3, g.rows, stride, g.rows * stride);
        return RAD_OK;
    }
    if (!r3dh_enc::affine(enc, RAD_F8E4M3, RAD_F32, 1, g.G)) return RAD_E_DTYPE;
    if (!r3dh_enc::selects(enc, sel, n, "codes", "scale")) return RAD_E_SHAPE;
    if (!r3dh_enc::dims(pl[0], g.rows, g.K) || !r3dh_enc::dims(pl[1], g.rows, g.K / g.G))
        return RAD_E_SHAPE;
    ffill(out, tag, RAD_F8E4M3, g.rows, stride, g.rows * stride);
    return RAD_OK;
}

int hcrows_relayout(const HGeom& g, const RadTensor* pl, void* dst, int64_t dst_bytes) {
    const long long stride = r3dh_hc8::row_bytes(g.K, g.G), ng = g.K / g.G;
    if (dst_bytes != g.rows * stride || !pl[0].data) return RAD_E_SHAPE;
    uint8_t* d = (uint8_t*)dst;
    if (pl[0].dtype == RAD_BF16) {
        const uint16_t* src = (const uint16_t*)pl[0].data;
        const long long used = g.K + 4 * ng;
        for (long long r = 0; r < g.rows; ++r) {
            const uint16_t* srow = src + r * g.K;
            uint8_t* row = d + r * stride;
            float* sc = (float*)(row + g.K);
            for (long long gi = 0; gi < ng; ++gi) {
                const long long base = gi * g.G;
                float amax = 0.0f;
                for (long long j = 0; j < g.G; ++j) {
                    const float v = std::fabs(hc_bf16_to_f32(srow[base + j]));
                    if (v > amax) amax = v;
                }
                const float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
                const float inv = 1.0f / scale;
                sc[gi] = scale;
                for (long long j = 0; j < g.G; ++j)
                    row[base + j] = hc_f32_to_e4m3fn(hc_bf16_to_f32(srow[base + j]) * inv);
            }
            if (stride > used) std::memset(row + used, 0, (size_t)(stride - used));
        }
        return RAD_OK;
    }
    if (!pl[1].data) return RAD_E_SHAPE;
    const uint8_t* codes = (const uint8_t*)pl[0].data;
    const float* sc = (const float*)pl[1].data;
    std::memset(d, 0, (size_t)dst_bytes);
    for (long long r = 0; r < g.rows; ++r) {
        std::memcpy(d + r * stride, codes + r * g.K, (size_t)g.K);
        std::memcpy(d + r * stride + g.K, sc + r * ng, (size_t)(4 * ng));
    }
    return RAD_OK;
}

int hcrows_unrelayout(const HGeom& g, const void* src, int64_t src_bytes, const RadTensor* pl) {
    const long long stride = r3dh_hc8::row_bytes(g.K, g.G), ng = g.K / g.G;
    if (src_bytes != g.rows * stride || !pl[0].data || !pl[1].data) return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)src;
    for (long long r = 0; r < g.rows; ++r) {
        std::memcpy((uint8_t*)pl[0].data + r * g.K, s + r * stride, (size_t)g.K);
        std::memcpy((float*)pl[1].data + r * ng, s + r * stride + g.K, (size_t)(4 * ng));
    }
    return RAD_OK;
}

const char* hc_tag(int operand) {
    return operand == HCL_DOWN ? "r3dh.hc.e4m3.g128" : "r3dh.hc.e4m3.q4";
}
}  /* namespace */

extern "C" int r3dh_rad_layout_hc_e4m3(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, RadLayout* out) {
    HGeom g;
    const int rc = hgeom(p, n_p, operand, &g);
    if (rc != RAD_OK) return rc;
    return hcrows_enc_layout(g, hc_tag(operand), enc, sel, pl, n, out);
}

extern "C" int r3dh_rad_relayout_hc_e4m3(const RadParam* p, int n_p, int operand,
                                        const RadEncoding* enc, const int* sel,
                                        const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    HGeom g;
    RadLayout L;
    int rc = hgeom(p, n_p, operand, &g);
    if (rc == RAD_OK) rc = hcrows_enc_layout(g, hc_tag(operand), enc, sel, pl, n, &L);
    return rc != RAD_OK ? rc : hcrows_relayout(g, pl, dst, dst_bytes);
}

extern "C" int r3dh_rad_unrelayout_hc_e4m3(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel, const void* src,
                                          int64_t src_bytes, const RadTensor* pl, int n) {
    HGeom g;
    RadLayout L;
    int rc = hgeom(p, n_p, operand, &g);
    if (rc == RAD_OK) rc = hcrows_enc_layout(g, hc_tag(operand), enc, sel, pl, n, &L);
    return rc != RAD_OK ? rc : hcrows_unrelayout(g, src, src_bytes, pl);
}

extern "C" int r3dh_rad_layout_mtp_e4m3(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const RadTensor* pl, int n, RadLayout* out) {
    HGeom g;
    const int rc = mgeom(p, n_p, operand, &g);
    if (rc != RAD_OK) return rc;
    return hcrows_enc_layout(g, "r4d.mtp.e4m3.g128", enc, sel, pl, n, out);
}

extern "C" int r3dh_rad_relayout_mtp_e4m3(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    HGeom g;
    RadLayout L;
    int rc = mgeom(p, n_p, operand, &g);
    if (rc == RAD_OK) rc = hcrows_enc_layout(g, "r4d.mtp.e4m3.g128", enc, sel, pl, n, &L);
    return rc != RAD_OK ? rc : hcrows_relayout(g, pl, dst, dst_bytes);
}

extern "C" int r3dh_rad_unrelayout_mtp_e4m3(const RadParam* p, int n_p, int operand,
                                           const RadEncoding* enc, const int* sel,
                                           const void* src, int64_t src_bytes,
                                           const RadTensor* pl, int n) {
    HGeom g;
    RadLayout L;
    int rc = mgeom(p, n_p, operand, &g);
    if (rc == RAD_OK) rc = hcrows_enc_layout(g, "r4d.mtp.e4m3.g128", enc, sel, pl, n, &L);
    return rc != RAD_OK ? rc : hcrows_unrelayout(g, src, src_bytes, pl);
}
