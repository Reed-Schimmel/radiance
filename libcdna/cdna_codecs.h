/* cdna_codecs.h -- bit-level format conversions for libcdna (gfx908 / CDNA1).
 *
 * Host and device share these bodies so cdna_selftest can verify every conversion against the
 * ABI's host helpers in rad_plugin.h.
 */
#ifndef CDNA_CODECS_H
#define CDNA_CODECS_H

#include <stdint.h>

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#  define CDNA_HD __host__ __device__ __forceinline__
#else
#  define CDNA_HD static inline
#endif

namespace {

CDNA_HD uint32_t bits_of(float f)
{
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    return u;
}

/* ---- bf16 (uint16_t bit pattern) ------------------------------------------------------------ */

CDNA_HD float bf16_to_f32(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

CDNA_HD uint16_t f32_to_bf16(float f)
{
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffU) > 0x7f800000U)
        return (uint16_t)((u >> 16) | 0x0040U);   /* quiet NaN, sign and payload kept */
    u += 0x7fffU + ((u >> 16) & 1U);              /* round to nearest, ties to even */
    return (uint16_t)(u >> 16);
}

CDNA_HD uint32_t f32x2_to_bf16x2(float a, float b)
{
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t ua, ub;
    __builtin_memcpy(&ua, &a, 4);
    __builtin_memcpy(&ub, &b, 4);
    if (__builtin_expect(((ua & 0x7fffffffU) <= 0x7f800000U) &&
                         ((ub & 0x7fffffffU) <= 0x7f800000U), 1)) {
        ua += 0x7fffU + ((ua >> 16) & 1U);
        ub += 0x7fffU + ((ub >> 16) & 1U);
        return __builtin_amdgcn_perm(ub, ua, 0x07060302U);
    }
#endif
    return (uint32_t)f32_to_bf16(a) | ((uint32_t)f32_to_bf16(b) << 16);
}

/* ---- f16 (IEEE 754 binary16, uint16_t bit pattern) ------------------------------------------ */

CDNA_HD float f16_to_f32(uint16_t h)
{
#if defined(__HIP_DEVICE_COMPILE__)
    _Float16 v;
    __builtin_memcpy(&v, &h, 2);
    return (float)v;
#else
    const uint32_t s = (uint32_t)(h & 0x8000U) << 16;
    const uint32_t e = (h >> 10) & 0x1fU;
    const uint32_t m = h & 0x03ffU;
    uint32_t u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            uint32_t mm = m;
            uint32_t ee = 127U - 14U;
            while ((mm & 0x0400U) == 0) { mm <<= 1; --ee; }
            mm &= 0x03ffU;
            u = s | (ee << 23) | (mm << 13);
        }
    } else if (e == 31U) {
        u = s | 0x7f800000U | (m << 13);
    } else {
        u = s | ((e + (127U - 15U)) << 23) | (m << 13);
    }
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

CDNA_HD uint16_t f32_to_f16(float f)
{
#if defined(__HIP_DEVICE_COMPILE__)
    _Float16 v = (_Float16)f;
    uint16_t h;
    __builtin_memcpy(&h, &v, 2);
    return h;
#else
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    const uint32_t s = (u >> 16) & 0x8000U;
    const uint32_t a = u & 0x7fffffffU;
    if (a > 0x7f800000U) return (uint16_t)(s | 0x7e00U | ((a >> 13) & 0x01ffU));
    if (a >= 0x477fe000U) {
        if (a > 0x477fe000U) return (uint16_t)(s | 0x7c00U);
        const uint32_t g = (a >> 12) & 1U, st = (a & 0xfffU) != 0;
        if (g && (st || ((a >> 13) & 1U))) return (uint16_t)(s | 0x7c00U);
    }
    if (a < 0x33000000U) return (uint16_t)s;
    if (a < 0x38800000U) {
        const uint32_t e = a >> 23;
        const uint32_t sig = 0x00800000U | (a & 0x007fffffU);
        const uint32_t shift = 126U - e;
        const uint32_t m = sig >> shift;
        const uint32_t rem = sig & ((1U << shift) - 1U);
        const uint32_t half = 1U << (shift - 1U);
        const uint32_t r = m + ((rem > half || (rem == half && (m & 1U))) ? 1U : 0U);
        return (uint16_t)(s | r);
    }
    const uint32_t e = ((a >> 23) - 112U) << 10;
    const uint32_t m = (a >> 13) & 0x03ffU;
    const uint32_t rem = a & 0x1fffU;
    const uint32_t r = (e | m) + ((rem > 0x1000U || (rem == 0x1000U && (m & 1U))) ? 1U : 0U);
    return (uint16_t)(s | r);
#endif
}

/* ---- fp8 E4M3 (OCP fn: 1-4-3, bias 7, no inf, 0x7f/0xff = NaN, max 448) --------------------- */

CDNA_HD float e4m3_to_f32(uint8_t c)
{
    /* Branchless (a branch and a loop for subnormals made this the cost of the small E4M3 GEMVs):
     * a normal's f32 bits are its exponent-mantissa bits << 20 with the exponent rebased by 120;
     * a subnormal m * 2^-9 is 2^-6 * (1 + m / 8) - 2^-6, exactly; 0x7f is NaN. */
    const uint32_t s = (uint32_t)(c & 0x80U) << 24;
    const uint32_t a = c & 0x7fU;
    const uint32_t nb = (a << 20) + (120U << 23);
    const uint32_t sb = (121U << 23) | ((a & 7U) << 20);
    float fn, fs;
    __builtin_memcpy(&fn, &nb, sizeof(fn));
    __builtin_memcpy(&fs, &sb, sizeof(fs));
    fs -= 0.015625f;
    const float mag = (a >> 3) ? fn : fs;
    uint32_t u;
    __builtin_memcpy(&u, &mag, sizeof(u));
    const uint32_t nan = 0U - (uint32_t)(a == 0x7fU);       /* a mask: no branch */
    u = ((u | s) & ~nan) | ((s | 0x7fc00000U) & nan);
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

CDNA_HD uint8_t f32_to_e4m3(float x)
{
    uint32_t bits;
    __builtin_memcpy(&bits, &x, sizeof(bits));
    const uint8_t sign = (uint8_t)((bits >> 24) & 0x80U);
    const uint32_t abs_bits = bits & 0x7fffffffU;

    if (abs_bits > 0x7f800000U) return (uint8_t)(sign | 0x7fU);
    if (abs_bits == 0U) return sign;

    float ax;
    __builtin_memcpy(&ax, &abs_bits, sizeof(ax));
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7eU);

    if (ax < 0.015625f) {
        const float scaled = ax * 512.0f;
        int m = (int)scaled;
        const float rem = scaled - (float)m;
        if (rem > 0.5f || (rem == 0.5f && (m & 1))) ++m;
        if (m <= 0) return sign;
        if (m >= 8) return (uint8_t)(sign | (1U << 3));
        return (uint8_t)(sign | (uint8_t)m);
    }

    int exp_unbiased = (int)(abs_bits >> 23) - 127;
    const uint32_t mant23 = abs_bits & 0x7fffffU;
    int e_fp8 = exp_unbiased + 7;
    uint32_t m_q = mant23 >> 20;
    const uint32_t rem = mant23 & 0xfffffU;
    if (rem > 0x80000U || (rem == 0x80000U && (m_q & 1U))) {
        ++m_q;
        if (m_q == 8U) { m_q = 0U; ++e_fp8; }
    }
    if (e_fp8 > 15 || (e_fp8 == 15 && m_q >= 7U))
        return (uint8_t)(sign | 0x7eU);
    return (uint8_t)(sign | (uint8_t)((e_fp8 << 3) | (int)m_q));
}

CDNA_HD uint32_t e4m3x2_to_f16x2(uint32_t w)
{
    const uint16_t lo = f32_to_f16(e4m3_to_f32((uint8_t)(w & 0xffu)));
    const uint16_t hi = f32_to_f16(e4m3_to_f32((uint8_t)((w >> 8) & 0xffu)));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

CDNA_HD int8_t f32_to_i8_rne(float x)
{
#if defined(__HIP_DEVICE_COMPILE__)
    const float r = __builtin_rint(x);
#else
    float r = (float)(int)x;
    const float d = x - r;
    if (d > 0.5f || (d == 0.5f && (((int)r) & 1))) r += 1.0f;
    else if (d < -0.5f || (d == -0.5f && (((int)r) & 1))) r -= 1.0f;
#endif
    if (r >= 127.0f) return 127;
    if (r <= -127.0f) return -127;
    return (int8_t)(int)r;
}

}  // namespace

#undef CDNA_HD
#endif /* CDNA_CODECS_H */
