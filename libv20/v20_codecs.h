/* v20_codecs.h -- numeric codecs and hardware dot products for Vega 20 (MI60, gfx906).
 *
 * Matches libref / rad_plugin.h bit-for-bit on bf16, f16, fp8 e4m3, and int8 RTNE rounding
 * (f32 accumulation, round-to-nearest-ties-to-even, no FMA contraction, subnormals preserved).
 *
 * Hardware instructions used on gfx906:
 *   - v_dot4_i32_i8    via __builtin_amdgcn_sdot4  (4 signed i8 MACs -> i32, exact!)
 *   - v_dot2_f32_f16   via __builtin_amdgcn_fdot2  (2 f16 MACs -> f32)
 *   - v_cvt_pkrtz_f16_f32 via __builtin_amdgcn_cvt_pkrtz (exact for widened bf16/e4m3)
 *   - v_perm_b32       via __builtin_amdgcn_perm
 */
#ifndef V20_CODECS_H
#define V20_CODECS_H

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define V20_HD __device__ __host__ __forceinline__
#else
#define V20_HD inline
#endif

V20_HD uint32_t bits_of(float f) {
#if defined(__HIPCC__)
    return __builtin_bit_cast(uint32_t, f);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
#endif
}

V20_HD float float_of(uint32_t u) {
#if defined(__HIPCC__)
    return __builtin_bit_cast(float, u);
#else
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
#endif
}

/* ================================================================== bf16 */
V20_HD float bf16_to_f32(uint16_t h) {
    return float_of((uint32_t)h << 16);
}

V20_HD uint16_t f32_to_bf16(float f) {
    const uint32_t u = bits_of(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

V20_HD uint32_t bf16_hi_rne(float f) {
    const uint32_t u = bits_of(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (u | 0x00400000u);
    return u + 0x7fffu + ((u >> 16) & 1u);
}

V20_HD uint32_t bf16_pack_hi(uint32_t lo, uint32_t hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
#else
    return ((lo >> 16) & 0xffffu) | (hi & 0xffff0000u);
#endif
}

V20_HD uint32_t bf16x2_rne(float lo, float hi) {
    return bf16_pack_hi(bf16_hi_rne(lo), bf16_hi_rne(hi));
}

V20_HD float bf16w_lo(uint32_t w) { return float_of(w << 16); }
V20_HD float bf16w_hi(uint32_t w) { return float_of(w & 0xffff0000u); }

/* ================================================================== f16 */
V20_HD float f16_to_f32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    return (float)__builtin_bit_cast(__fp16, h);
#else
    const uint32_t s = (uint32_t)(h >> 15) << 31;
    const uint32_t e = (uint32_t)(h >> 10) & 0x1fu;
    uint32_t m = (uint32_t)h & 0x3ffu;
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            int sh = 0;
            while (!(m & 0x400u)) { m <<= 1; ++sh; }
            m &= 0x3ffu;
            u = s | ((uint32_t)(127 - 15 - sh + 1) << 23) | (m << 13);
        }
    } else if (e == 0x1fu) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e - 15u + 127u) << 23) | (m << 13);
    }
    return float_of(u);
#endif
}

V20_HD uint16_t f32_to_f16(float f) {
    const uint32_t u = bits_of(f);
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;

    if (a >= 0x7f800000u)
        return (uint16_t)(s | 0x7c00u | (a > 0x7f800000u ? ((a >> 13) & 0x3ffu) | 0x200u : 0u));
    if (a >= 0x47800000u) return (uint16_t)(s | 0x7c00u);
    if (a <  0x33000000u) return (uint16_t)s;

    const int e = (int)(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -14) {
        const int sh = -14 - e + 13;
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        const uint32_t half = 1u << (sh - 1);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return (uint16_t)(s | q);
    }
    uint32_t q = m >> 13;
    const uint32_t lo = m & 0x1fffu;
    uint32_t he = (uint32_t)(e + 15);
    if (lo > 0x1000u || (lo == 0x1000u && (q & 1u))) ++q;
    if (q == 0x400u) { q = 0; ++he; }
    if (he >= 0x1fu) return (uint16_t)(s | 0x7c00u);
    return (uint16_t)(s | (he << 10) | q);
}

V20_HD uint32_t f16x2_pack(float lo, float hi) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(lo, hi));
#else
    return (uint32_t)f32_to_f16(lo) | ((uint32_t)f32_to_f16(hi) << 16);
#endif
}

V20_HD uint32_t bf16x2_to_f16x2(uint32_t w) {
    return f16x2_pack(bf16w_lo(w), bf16w_hi(w));
}

/* ================================================================== fp8 e4m3 */
V20_HD float e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (uint32_t)(b & 0x80u) << 24;
    const uint32_t ex   = ((uint32_t)b >> 3) & 0x0fu;
    const uint32_t mn   = (uint32_t)b & 0x07u;
    if (ex == 15u && mn == 7u) return float_of(sign | 0x7fc00000u);
    if (ex == 0u) return float_of(bits_of((float)mn * (1.0f / 512.0f)) | sign);
    return float_of(sign | ((ex + 120u) << 23) | (mn << 20));
}

/* ================================================================== int8 */
V20_HD int8_t f32_to_i8_rtne(float f) {
    if (!(f == f)) return 0;
    const float fl = __builtin_floorf(f);
    const float frac = f - fl;
    int32_t q = (int32_t)fl;
    if (frac > 0.5f) ++q;
    else if (frac == 0.5f && (q & 1)) ++q;
    if (q > 127) q = 127;
    if (q < -128) q = -128;
    return (int8_t)q;
}

/* Symmetric int8 RTNE clamped to [-127, 127] (for i8g / rotated activations). */
V20_HD int8_t f32_to_i8_sym_rtne(float f) {
    if (!(f == f)) return 0;
    if (f > 127.0f) return (int8_t)127;
    if (f < -127.0f) return (int8_t)-127;
    return f32_to_i8_rtne(f);
}

V20_HD uint32_t i8x2_pack(float lo, float hi) {
    return (uint32_t)(uint8_t)f32_to_i8_rtne(lo) | ((uint32_t)(uint8_t)f32_to_i8_rtne(hi) << 8);
}

/* ================================================================== dot products */
/* Hardware v_dot4_i32_i8 on gfx906: four signed i8 products accumulated into i32 (exact). */
V20_HD int32_t sdot4_i8x4(uint32_t a, uint32_t b, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4((int)a, (int)b, acc, false);
#else
    int32_t s = acc;
    for (int i = 0; i < 4; ++i) {
        int32_t ai = (int8_t)((a >> (i * 8)) & 0xffu);
        int32_t bi = (int8_t)((b >> (i * 8)) & 0xffu);
        s += ai * bi;
    }
    return s;
#endif
}

/* Hardware v_dot2_f32_f16 on gfx906: two f16 products accumulated into f32. */
V20_HD float dot2_f16x2(uint32_t a, uint32_t b, float acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    typedef __fp16 v2h __attribute__((ext_vector_type(2)));
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(v2h, a),
                                  __builtin_bit_cast(v2h, b), acc, false);
#else
    const uint32_t alo = a & 0xffffu, ahi = a >> 16;
    const uint32_t blo = b & 0xffffu, bhi = b >> 16;
    return acc + f16_to_f32((uint16_t)alo) * f16_to_f32((uint16_t)blo)
               + f16_to_f32((uint16_t)ahi) * f16_to_f32((uint16_t)bhi);
#endif
}

V20_HD float dot4_f16x4(uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1, float acc) {
    return dot2_f16x2(a1, b1, dot2_f16x2(a0, b0, acc));
}

#endif /* V20_CODECS_H */
