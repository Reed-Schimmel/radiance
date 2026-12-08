/* Ported from libhalo/halo_layout.cpp (the moe_gemm_q four-bit expert hooks: the w4a8 / w4nl / w5nl
 * planes, their relayout and its inverse), verbatim but for the r3dh_ -> r3dh_ rename. Host-only. */
#include "r3dh_args.h"
#include "r3dh_enc.h"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

/* Geometry the layout hooks read out of the declared parameters. */
struct WGeom { long long N, K, group; };

static int wgeom(const RadParam* p, int n_p, long long dflt_group, WGeom* g) {
    g->N = r3dh_pgeti_or(p, n_p, "N", 0);
    g->K = r3dh_pgeti_or(p, n_p, "K", 0);
    g->group = r3dh_pgeti_or(p, n_p, "group", dflt_group);
    if (g->N <= 0 || g->K <= 0 || g->group <= 0) return RAD_E_INVAL;
    if (g->N % R3DH_NTILE) return RAD_E_SHAPE;
    if (g->K % g->group) return RAD_E_SHAPE;
    return RAD_OK;
}

/* Operand indices in `gemm_nt_q` (see oGemmNtQ in r3dh_rows.cpp). */
enum { Q_B = 2, Q_BSCALE = 3, Q_BREF = 6 };
static void fill(RadLayout* o, const char* tag, uint32_t dtype, long long r0, long long r1,
                 long long bytes) {
    std::memset(o, 0, sizeof(*o));
    o->tag = tag;
    o->dtype = dtype;
    o->rank = 2;
    o->shape[0] = r0;
    o->shape[1] = r1;
    /* Every stream is read with 128-bit loads; 256 bytes is a cacheline on the target
     * architectures and the .rad plane alignment. */
    o->align = 256;
    o->bytes = bytes;
}

static int moe_w4_nl(const RadParam* p, int n_p) {
    const char* d = r3dh_pgets(p, n_p, "dtype");
    return d && (std::strcmp(d, "w4nla8h") == 0 || std::strcmp(d, "w4nl64a8h") == 0 ||
                 std::strcmp(d, "w4nl32a8h") == 0 || std::strcmp(d, "w5nl64a8h") == 0 ||
                 std::strcmp(d, "w4nl64a8i8h") == 0 || std::strcmp(d, "w4nl32a8i8h") == 0);
}
/* The `a8i8` names are the same stored planes met by an int8 activation (moe_gemm_w4a8i8):
 * `w4a8i8` and `w4a8i8h` are w4a8's and w4a8h's, `w4nl64a8i8h` and `w4nl32a8i8h` the subgroup-scaled
 * codebook's. The hooks answer for them as for the names they stand beside (libr4d's r4d_layout.cpp
 * does the same). */
/* `w5nl64a8h` is w4nl64a8h at five bits: `u5*fp8_e4m3[1x64]*f32[*x*]/fwht128`, codes indexing
 * libquant's 32-entry `table=w5nl`. Its codes view relays each row into R3DH_DT_MOEW5 (the low four
 * bits of every code as w4nla8h's nibble plane, then each code's high bit, the sign, one dword per
 * 32 elements in moew5_row's order) and checks the table against kW5nlTable. Its scale view is
 * w4nl64a8h's. */
static bool moe_w5(const RadParam* p, int n_p) {
    const char* d = r3dh_pgets(p, n_p, "dtype");
    return d && std::strcmp(d, "w5nl64a8h") == 0;
}
/* `w4nl64a8h` is the codebook form with one E4M3 scale per (row, 64 of K) under a fixed f32
 * second level, kW4G64Scale, stored once per weight (`u4*fp8_e4m3[1x64]*f32[*x*]/fwht128` with the
 * table). Codes are stored as w4nla8h's. The scale view selects the E4M3 plane and the second
 * level; its relayout checks the second level against the kernel's constant and stores the E4M3
 * plane unchanged. `w4nl32a8h` is the same with one scale per (row, 32 of K).
 *
 * Returns the scale groups per 128 of K (the bf16 forms have one): 2, 4, or 0 for neither. */
static int moe_w4_g64(const RadParam* p, int n_p) {
    const char* d = r3dh_pgets(p, n_p, "dtype");
    if (!d) return 0;
    return (std::strcmp(d, "w4nl64a8h") == 0 || std::strcmp(d, "w5nl64a8h") == 0 ||
            std::strcmp(d, "w4nl64a8i8h") == 0) ? 2
           : (std::strcmp(d, "w4nl32a8h") == 0 || std::strcmp(d, "w4nl32a8i8h") == 0) ? 4 : 0;
}
static int moe_w4_rot(const RadParam* p, int n_p) {
    const char* d = r3dh_pgets(p, n_p, "dtype");
    return d && (std::strcmp(d, "w4a8h") == 0 || std::strcmp(d, "w4a8i8h") == 0 ||
                 moe_w4_nl(p, n_p));
}
/* Store the code plane kb-major for the w4nl forms (`w4nl64a8i8h` /
 * `w4nl32a8i8h`) when K is a whole number of 64 B kb chunks; every other dtype and shape keeps
 * the row-major plane. */
static bool moe_w4_kt(const RadParam* p, int n_p, long long K) {
    if (K % 128) return false;
    const char* d = r3dh_pgets(p, n_p, "dtype");
    return d && (std::strcmp(d, "w4nl64a8i8h") == 0 || std::strcmp(d, "w4nl32a8i8h") == 0);
}

/* ================================================================== moe_gemm_q's two classes
 *
 * `moe_gemm_q` takes its experts as two tables by parity: operands 2 and 3 hold the even experts
 * at [N, K], operands 6 and 7 the odd ones at [N_odd, K_odd] (see the schema in r3dh_rows.cpp). A
 * hook asked about 6 or 7 answers as for 2 or 3 at the odd geometry, so both classes share one
 * format definition. */
namespace {
struct MoeView {
    RadParam p[32];
    int      n = 0;
    int      operand = 0;
};

int moe_view(const RadParam* p, int n_p, int operand, MoeView* v) {
    if (n_p < 0 || n_p > 32 || (n_p > 0 && !p)) return RAD_E_INVAL;
    v->n = n_p;
    v->operand = operand;
    for (int i = 0; i < n_p; ++i) v->p[i] = p[i];
    if (operand != 6 && operand != 7) return RAD_OK;
    v->operand = operand - 4;
    const long long n1 = r3dh_pgeti_or(p, n_p, "N_odd", -1);
    const long long k1 = r3dh_pgeti_or(p, n_p, "K_odd", -1);
    for (int i = 0; i < n_p; ++i) {
        if (!v->p[i].key) continue;
        if (n1 > 0 && std::strcmp(v->p[i].key, "N") == 0) v->p[i].ival = n1;
        if (k1 > 0 && std::strcmp(v->p[i].key, "K") == 0) v->p[i].ival = k1;
    }
    return RAD_OK;
}

/* `moe_gemm_q_mod4`'s four classes: operands 6/7, 8/9 and 10/11 are classes 1, 2 and 3 at
 * N_1/K_1, N_2/K_2 and N_3/K_3, answered as 2/3 at that geometry. */
int moe_view_mod4(const RadParam* p, int n_p, int operand, MoeView* v) {
    if (n_p < 0 || n_p > 32 || (n_p > 0 && !p)) return RAD_E_INVAL;
    v->n = n_p;
    v->operand = operand;
    for (int i = 0; i < n_p; ++i) v->p[i] = p[i];
    if (operand < 6 || operand > 11) return RAD_OK;
    static const char* const kN[4] = { "N", "N_1", "N_2", "N_3" };
    static const char* const kK[4] = { "K", "K_1", "K_2", "K_3" };
    const int q = (operand - 4) / 2;                 /* 6/7 -> 1, 8/9 -> 2, 10/11 -> 3 */
    v->operand = 2 + (operand & 1);
    const long long nq = r3dh_pgeti_or(p, n_p, kN[q], -1);
    const long long kq = r3dh_pgeti_or(p, n_p, kK[q], -1);
    for (int i = 0; i < n_p; ++i) {
        if (!v->p[i].key) continue;
        if (nq > 0 && std::strcmp(v->p[i].key, "N") == 0) v->p[i].ival = nq;
        if (kq > 0 && std::strcmp(v->p[i].key, "K") == 0) v->p[i].ival = kq;
    }
    return RAD_OK;
}
}  /* namespace */

namespace {
using r3dh_enc::selects;
using r3dh_enc::dims;
const uint8_t* pdata(const RadTensor& t) { return (const uint8_t*)t.data; }
}  /* namespace */
namespace {
int moew4_enc_layout(const RadParam* p, int n_p, int operand, const RadEncoding* enc,
                     const int* sel, const RadTensor* pl, int n, RadLayout* out, WGeom* gout) {
    if (!out || !pl) return RAD_E_INVAL;
    WGeom g;
    const int rc = wgeom(p, n_p, R3DH_W4_GROUP, &g);
    if (rc != RAD_OK) return rc;
    if (g.K % 8) return RAD_E_SHAPE;
    char fw[RAD_ENC_STR] = "";
    if (moe_w4_rot(p, n_p)) std::snprintf(fw, sizeof fw, "fwht%lld", g.group);
    const bool nl = moe_w4_nl(p, n_p);
    const bool w5 = moe_w5(p, n_p);
    const int  g64 = moe_w4_g64(p, n_p);             /* scale groups a 128 of K, or 0 */
    if (w5 && g.K % 32) return RAD_E_SHAPE;           /* a sign word is 32 elements */
    if (g64 ? !r3dh_enc::affine_table2(enc, w5 ? RAD_U5 : RAD_U4, RAD_F8E4M3, 1, g.group / g64,
                                      RAD_F32, RAD_F32, w5 ? 32 : 16, fw)
       : nl ? !r3dh_enc::affine_table(enc, RAD_U4, RAD_BF16, 1, g.group, RAD_F32, 16, fw)
            : !r3dh_enc::affine(enc, RAD_I4, RAD_BF16, 1, g.group, RAD_DT_INVALID, fw))
        return RAD_E_DTYPE;
    if (gout) *gout = g;
    if (operand == Q_BSCALE) {
        if (g64) {
            if (!selects(enc, sel, n, "scale", "scale.1") ||
                !dims(pl[0], g.N, g64 * g.K / g.group) || !dims(pl[1], 1, 1))
                return RAD_E_SHAPE;
            fill(out, g64 == 4 ? "r4d.moew4nh32.s" : "r4d.moew4nh64.s", RAD_F8E4M3, g.N,
                 g64 * g.K / g.group, g.N * g64 * g.K / g.group);
            return RAD_OK;
        }
        if (!selects(enc, sel, n, "scale") || !dims(pl[0], g.N, g.K / g.group)) return RAD_E_SHAPE;
        return RAD_E_UNSUPPORTED;                    /* bf16 a row a group, as it is */
    }
    if (operand != Q_B) return RAD_E_UNSUPPORTED;
    if (nl ? !selects(enc, sel, n, "codes", "table") || !dims(pl[1], 1, w5 ? 32 : 16)
           : !selects(enc, sel, n, "codes"))
        return RAD_E_SHAPE;
    if (!dims(pl[0], g.N, g.K)) return RAD_E_SHAPE;
    if (w5) {
        fill(out, "r4d.moew5nh64.w", R3DH_DT_MOEW5, g.N, g.K, g.N * (g.K / 8) * 5);
        return RAD_OK;
    }
    if (moe_w4_kt(p, n_p, g.K)) {
        fill(out, "r4d.moew4k.w", R3DH_DT_MOEW4K, g.N, g.K, g.N * g.K / 2);
        return RAD_OK;
    }
    fill(out, g64 == 4 ? "r4d.moew4nh32.w" : g64 ? "r4d.moew4nh64.w" : nl ? "r4d.moew4nh.w.g128"
                    : moe_w4_rot(p, n_p) ? "r4d.moew4h.w.g128" : "r4d.moew4.w.g128",
         R3DH_DT_MOEW4, g.N, g.K, g.N * g.K / 2);
    return RAD_OK;
}

/* A w4nla8h weight's table plane against the one the kernel decodes, value for value. A mismatch
 * is RAD_E_DTYPE, which the loader reports with the weight's name, its encoding and the tag. */
bool moew4_table_is_kernels(const RadTensor& t) {
    const float* v = (const float*)t.data;
    for (int i = 0; i < 16; ++i)
        if (v[i] != kW4nlTable[i]) return false;
    return true;
}
/* And w5nl64a8h's against kW5nlTable. */
bool moew5_table_is_kernels(const RadTensor& t) {
    const float* v = (const float*)t.data;
    for (int i = 0; i < 32; ++i)
        if (v[i] != kW5nlTable[i]) return false;
    return true;
}

/* The expansion's nibble order, applied to a 64-bit word (two dwords). Canonical element 8g+i is
 * nibble i of dword g; stored, byte b holds element b low and b+4 high (nibbles n0 n4 n1 n5 n2 n6
 * n3 n7, a perfect shuffle of the dword's halves). Swapping the middle bytes, then each half's
 * middle nibbles, produces it; each step swaps two fields, so the steps in reverse order undo it.
 * Every routed expert passes through here at load, so a nibble-at-a-time loop would dominate the
 * load's CPU time. */
inline uint64_t moew4_bytes(uint64_t x) {
    return (x & 0xFF0000FFFF0000FFull) | ((x & 0x0000FF000000FF00ull) << 8) |
           ((x >> 8) & 0x0000FF000000FF00ull);
}
inline uint64_t moew4_nibbles(uint64_t x) {
    return (x & 0xF00FF00FF00FF00Full) | ((x & 0x00F000F000F000F0ull) << 4) |
           ((x >> 4) & 0x00F000F000F000F0ull);
}

/* Permutes `bytes` of codes (a multiple of four) from `s` to `d`, forward or back. */
void moew4_permute(const uint8_t* s, uint8_t* d, int64_t bytes, bool forward) {
    int64_t i = 0;
    for (; i + 8 <= bytes; i += 8) {
        uint64_t x;
        std::memcpy(&x, s + i, 8);
        x = forward ? moew4_nibbles(moew4_bytes(x)) : moew4_bytes(moew4_nibbles(x));
        std::memcpy(d + i, &x, 8);
    }
    if (i < bytes) {                                 /* one dword left; no step crosses dwords */
        uint32_t w;
        std::memcpy(&w, s + i, 4);
        uint64_t x = w;
        x = forward ? moew4_nibbles(moew4_bytes(x)) : moew4_bytes(moew4_nibbles(x));
        w = (uint32_t)x;
        std::memcpy(d + i, &w, 4);
    }
}
/* The stored plane kb-major, [kb][n][64 B], bytes unchanged. `moew4_permute` gives
 * row n's K/2 bytes; each kb chunk of 64 B (K/128 of them) is then placed at (kb*N + n)*64 so the
 * kernel's per-kb fetch of a row is contiguous. */
void moew4_to_kmajor(const uint8_t* s, uint8_t* d, int64_t N, int64_t K) {
    std::vector<uint8_t> row((size_t)(K / 2));
    for (int64_t n = 0; n < N; ++n) {
        moew4_permute(s + n * (K / 2), row.data(), K / 2, true);
        for (int64_t kb = 0; kb < K / 128; ++kb)
            std::memcpy(d + (kb * N + n) * 64, row.data() + kb * 64, 64);
    }
}
/* The inverse: gather a row's kb chunks, then undo the nibble permutation. */
void moew4_from_kmajor(const uint8_t* s, uint8_t* d, int64_t N, int64_t K) {
    std::vector<uint8_t> row((size_t)(K / 2));
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t kb = 0; kb < K / 128; ++kb)
            std::memcpy(row.data() + kb * 64, s + (kb * N + n) * 64, 64);
        moew4_permute(row.data(), d + n * (K / 2), K / 2, false);
    }
}
/* One w5nl64a8h row between container and kernel. Stored, a row is K five-bit codes, LSB first
 * (rad_plugin.h packing), so every eight codes are five bytes. Served, it is the codes' low nibbles
 * in canonical 4-bit order (two per byte, element 2i low) put through moew4_permute as w4nla8h's
 * are, then their high bits, one dword per 32 elements: K/2 + K/8 bytes, the same count.
 *
 * The sign dword is transposed for the kernel's merge: element 4m+b of a 32 (byte b of the
 * expansion's output dword m) is bit 7-m of byte b, so `sg << m` aligns dword m's four signs with
 * E4M3's sign bits at once (r3dh_moe.hip, w5_expand). `nib` is a scratch row of K/2 bytes. */
inline uint32_t moew5_sign_bit(int64_t j) {        /* j: the element's index within its 32 */
    return 8u * (uint32_t)(j & 3) + 7u - (uint32_t)(j >> 2);
}
void moew5_row(const uint8_t* s, uint8_t* d, int64_t K, uint8_t* nib, bool forward) {
    if (forward) {
        uint8_t* sg = d + K / 2;
        for (int64_t c0 = 0; c0 < K; c0 += 32) {
            uint32_t w = 0;
            for (int64_t k = c0; k < c0 + 32; k += 8) {
                uint64_t x = 0;
                std::memcpy(&x, s + k / 8 * 5, 5);
                uint32_t lo = 0;
                for (int i = 0; i < 8; ++i) {
                    const uint32_t c = (uint32_t)(x >> (5 * i)) & 31u;
                    lo |= (c & 15u) << (4 * i);
                    w |= (c >> 4) << moew5_sign_bit(k - c0 + i);
                }
                std::memcpy(nib + k / 2, &lo, 4);
            }
            std::memcpy(sg + c0 / 8, &w, 4);
        }
        moew4_permute(nib, d, K / 2, true);
        return;
    }
    moew4_permute(s, nib, K / 2, false);
    const uint8_t* ss = s + K / 2;
    for (int64_t c0 = 0; c0 < K; c0 += 32) {
        uint32_t w = 0;
        std::memcpy(&w, ss + c0 / 8, 4);
        for (int64_t k = c0; k < c0 + 32; k += 8) {
            uint32_t lo = 0;
            std::memcpy(&lo, nib + k / 2, 4);
            uint64_t x = 0;
            for (int i = 0; i < 8; ++i) {
                const uint64_t c = ((lo >> (4 * i)) & 15u) |
                                   (uint64_t)(((w >> moew5_sign_bit(k - c0 + i)) & 1u) << 4);
                x |= c << (5 * i);
            }
            std::memcpy(d + k / 8 * 5, &x, 5);
        }
    }
}
}  /* namespace */

namespace {
using MoeViewFn = int (*)(const RadParam*, int, int, MoeView*);

int moew4_layout_by(MoeViewFn view, const RadParam* p, int n_p, int operand,
                    const RadEncoding* enc, const int* sel, const RadTensor* pl, int n,
                    RadLayout* out) {
    MoeView v;
    const int rc = view(p, n_p, operand, &v);
    return rc != RAD_OK ? rc : moew4_enc_layout(v.p, v.n, v.operand, enc, sel, pl, n, out, nullptr);
}

int moew4_relayout_by(MoeViewFn view, const RadParam* p, int n_p, int operand,
                      const RadEncoding* enc, const int* sel, const RadTensor* pl, int n,
                      void* dst, int64_t dst_bytes) {
    MoeView v;
    RadLayout L;
    WGeom g;
    int rc = view(p, n_p, operand, &v);
    if (rc == RAD_OK) rc = moew4_enc_layout(v.p, v.n, v.operand, enc, sel, pl, n, &L, &g);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes) return RAD_E_SHAPE;
    if (v.operand == Q_BSCALE) {                     /* g64 forms: the second level is fixed */
        float s2 = 0.0f;
        std::memcpy(&s2, pdata(pl[1]), sizeof s2);
        if (s2 != kW4G64Scale) return RAD_E_DTYPE;
        std::memcpy(dst, pdata(pl[0]), (size_t)L.bytes);
        return RAD_OK;
    }
    if (moe_w5(v.p, v.n)) {
        if (!moew5_table_is_kernels(pl[1])) return RAD_E_DTYPE;
        const int64_t rb = g.K / 8 * 5;
        std::vector<uint8_t> nib((size_t)(g.K / 2));
        for (long long nn = 0; nn < g.N; ++nn)
            moew5_row(pdata(pl[0]) + nn * rb, (uint8_t*)dst + nn * rb, g.K, nib.data(), true);
        return RAD_OK;
    }
    if (moe_w4_nl(v.p, v.n) && !moew4_table_is_kernels(pl[1])) return RAD_E_DTYPE;
    if (L.dtype == R3DH_DT_MOEW4K)
        moew4_to_kmajor(pdata(pl[0]), (uint8_t*)dst, g.N, g.K);
    else
        moew4_permute(pdata(pl[0]), (uint8_t*)dst, g.N * (g.K / 2), true);
    return RAD_OK;
}

int moew4_unrelayout_by(MoeViewFn view, const RadParam* p, int n_p, int operand,
                        const RadEncoding* enc, const int* sel, const void* src,
                        int64_t src_bytes, const RadTensor* pl, int n) {
    MoeView v;
    RadLayout L;
    WGeom g;
    int rc = view(p, n_p, operand, &v);
    if (rc == RAD_OK) rc = moew4_enc_layout(v.p, v.n, v.operand, enc, sel, pl, n, &L, &g);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes) return RAD_E_SHAPE;
    if (v.operand == Q_BSCALE) {
        std::memcpy(pl[0].data, src, (size_t)L.bytes);
        std::memcpy(pl[1].data, &kW4G64Scale, sizeof kW4G64Scale);
        return RAD_OK;
    }
    if (moe_w5(v.p, v.n)) {
        const int64_t rb = g.K / 8 * 5;
        std::vector<uint8_t> nib((size_t)(g.K / 2));
        for (long long nn = 0; nn < g.N; ++nn)
            moew5_row((const uint8_t*)src + nn * rb, (uint8_t*)pl[0].data + nn * rb, g.K,
                      nib.data(), false);
        std::memcpy(pl[1].data, kW5nlTable, sizeof kW5nlTable);
        return RAD_OK;
    }
    if (L.dtype == R3DH_DT_MOEW4K)
        moew4_from_kmajor((const uint8_t*)src, (uint8_t*)pl[0].data, g.N, g.K);
    else
        moew4_permute((const uint8_t*)src, (uint8_t*)pl[0].data, g.N * (g.K / 2), false);
    /* The table the stored codes index is the kernel's: the relayout refused any other. */
    if (moe_w4_nl(v.p, v.n)) std::memcpy(pl[1].data, kW4nlTable, sizeof kW4nlTable);
    return RAD_OK;
}

}  /* namespace */

extern "C" int r3dh_rad_layout_moe_w4(const RadParam* p, int n_p, int operand,
                                     const RadEncoding* enc, const int* sel,
                                     const RadTensor* pl, int n, RadLayout* out) {
    return moew4_layout_by(moe_view, p, n_p, operand, enc, sel, pl, n, out);
}
extern "C" int r3dh_rad_relayout_moe_w4(const RadParam* p, int n_p, int operand,
                                       const RadEncoding* enc, const int* sel,
                                       const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    return moew4_relayout_by(moe_view, p, n_p, operand, enc, sel, pl, n, dst, dst_bytes);
}
extern "C" int r3dh_rad_unrelayout_moe_w4(const RadParam* p, int n_p, int operand,
                                         const RadEncoding* enc, const int* sel, const void* src,
                                         int64_t src_bytes, const RadTensor* pl, int n) {
    return moew4_unrelayout_by(moe_view, p, n_p, operand, enc, sel, src, src_bytes, pl, n);
}
extern "C" int r3dh_rad_layout_moe_w4_mod4(const RadParam* p, int n_p, int operand,
                                          const RadEncoding* enc, const int* sel,
                                          const RadTensor* pl, int n, RadLayout* out) {
    return moew4_layout_by(moe_view_mod4, p, n_p, operand, enc, sel, pl, n, out);
}
extern "C" int r3dh_rad_relayout_moe_w4_mod4(const RadParam* p, int n_p, int operand,
                                            const RadEncoding* enc, const int* sel,
                                            const RadTensor* pl, int n, void* dst,
                                            int64_t dst_bytes) {
    return moew4_relayout_by(moe_view_mod4, p, n_p, operand, enc, sel, pl, n, dst, dst_bytes);
}
extern "C" int r3dh_rad_unrelayout_moe_w4_mod4(const RadParam* p, int n_p, int operand,
                                              const RadEncoding* enc, const int* sel,
                                              const void* src, int64_t src_bytes,
                                              const RadTensor* pl, int n) {
    return moew4_unrelayout_by(moe_view_mod4, p, n_p, operand, enc, sel, src, src_bytes, pl, n);
}
