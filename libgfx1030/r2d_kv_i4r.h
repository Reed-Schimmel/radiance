// r2d_kv_i4r.h - the rotated KV caches (kv-cache-dtype i4r, i6r) on gfx1030 (RDNA2): the store's
// rotate-and-quantise of one head in one wave, and the transforms an attention kernel applies once
// a query row and once an output row.
//
// The format is abi/rad_kv_i4r.h's: y = H D x / sqrt(HD) at 4 or 6 bits, a midrise code against
// one f16 scale, the scale the least-error of sixteen clipping candidates. rad_kvr_quant fixes
// every rounding and the order of every sum; quant<> below reproduces them bit-for-bit, so every
// store built on it writes the host codec's bytes identically:
//
//   - lane l holds elements l*VPL .. l*VPL + VPL - 1 (VPL = HD / 32), r2d_fwht_wave's map, whose
//     stages run by ascending stride as rad_kv_i4r_wht's do;
//   - the normalisation is one f32 multiply by the host's 1 / sqrtf(HD), passed in;
//   - a candidate's error is fmaf(c + 0.5, s, -y) squared and added by fmaf in element order
//     within the lane, then summed over lanes by an ascending xor butterfly 1, 2, 4, 8, 16
//     (r2d_wave_sum runs it descending, so it is not used here);
//   - the scale is f32 -> f16 round-to-nearest-even, its reciprocal one IEEE division, a code
//     floor(y * inv) clamped to -8..7 at 4 bits and -32..31 at 6.
//
// On gfx1030, native non-DPP fdot2/sdot decode & prefill kernels hold lane*8 .. lane*8+7 directly
// (rot_wave / unrot_wave), QSA union holds 16 lanes per head with two 8-dim halves
// (rot256_half16 / unrot256_half16), and the generic replicated-half WMMA fallback uses
// rot256_q_runs / rot256_q_ds2 / unrot256_acc.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "r2d_common.h"
#include "r2d_fwht.h"

namespace r2d_i4r {

constexpr uint32_t kSigns[8] = {
    0xa80e5d37u, 0xa09eeca0u, 0x74da0220u, 0x1e739660u,
    0x63a4ec35u, 0x42061f18u, 0x392919a2u, 0xb850ed2eu
};
constexpr int kCands = 16;

template <int BITS>
__device__ __forceinline__ float cand(int j) {
    if constexpr (BITS == 6) return (float)(128 - j) / 4032.0f;
    else                     return (float)(32 - j) / 240.0f;
}

template <int BITS> constexpr float kSmax = BITS == 6 ? 2048.0f : 8192.0f;
template <int BITS> constexpr float kCmin = BITS == 6 ? -32.0f : -8.0f;
template <int BITS> constexpr float kCmax = BITS == 6 ? 31.0f : 7.0f;

__host__ __device__ __forceinline__ uint32_t sign_bits(int e0, int n) {
    const uint32_t w = kSigns[e0 >> 5] >> (e0 & 31);
    return n >= 32 ? w : (w & ((1u << n) - 1u));
}

__host__ __device__ __forceinline__ bool sign_bit(int d) {
    return (kSigns[d >> 5] >> (d & 31)) & 1u;
}

template <int VPL>
__device__ __forceinline__ void flip(float* v, uint32_t bits) {
#pragma unroll
    for (int j = 0; j < VPL; ++j)
        v[j] = __uint_as_float(__float_as_uint(v[j]) ^ (((bits >> j) & 1u) << 31));
}

__device__ __forceinline__ constexpr int hi_bit(int e) {
    return 8 * ((e & 7) >> 1) + 4 * ((e >> 3) & 1) + 2 * (e & 1);
}

// One head, in the wave's lanes VPL a lane, in the model's basis: rotated in place (y = R x) and
// quantised at BITS (4 or 6). Returns the f16 scale; `lo` gets the lane's VPL low nibbles, element
// l*VPL + j at bits 4j..4j+3; at 6 bits `hi` gets the lane's high pairs at their places in their
// chunk's word (hi_bit), zeros elsewhere (put_hi ORs the lanes of a chunk). Every lane of the wave
// must call it. `rot` 0 skips the rotation (RADIANCE_KV_I4R_ROTATE ablation switch).
template <int HD, int BITS = 4>
__device__ __forceinline__ uint16_t quant(float (&v)[HD / 32], int lane, float nrm, int rot,
                                          uint32_t* lo, uint32_t* hi = nullptr) {
    constexpr int VPL = HD / 32;
    static_assert(HD >= 32 && HD <= 256 && (HD & (HD - 1)) == 0, "a head the format defines");
    static_assert(BITS == 4 || BITS == 6, "the rotated caches' code widths");
    if (rot) {
        flip<VPL>(v, sign_bits(lane * VPL, VPL));
        r2d_fwht_wave<HD>(v, lane);
#pragma unroll
        for (int j = 0; j < VPL; ++j) v[j] = v[j] * nrm;
    }
    float am = 0.0f;
#pragma unroll
    for (int j = 0; j < VPL; ++j) am = fmaxf(am, fabsf(v[j]));
    am = __uint_as_float((uint32_t)__builtin_amdgcn_readfirstlane(
        (int)__float_as_uint(r2d_wave_max(am))));
    float best_s = 0.0f, best_e = 0.0f;
    uint16_t best_h = 0;
#pragma unroll 1
    for (int c = 0; c < kCands; ++c) {
        const float sf = fminf(am * cand<BITS>(c), kSmax<BITS>);
        const __fp16 sh = (__fp16)sf;
        const float s = (float)sh, inv = s > 0.0f ? 1.0f / s : 0.0f;
        float e = 0.0f;
#pragma unroll
        for (int j = 0; j < VPL; ++j) {
            float d = -v[j];
            if (s > 0.0f) {
                const float q = fminf(fmaxf(floorf(v[j] * inv), kCmin<BITS>), kCmax<BITS>);
                d = fmaf(q + 0.5f, s, -v[j]);
            }
            e = fmaf(d, d, e);
        }
        e = e + r2d_xor_lane<1>(e);
        e = e + r2d_xor_lane<2>(e);
        e = e + r2d_xor_lane<4>(e);
        e = e + r2d_xor_lane<8>(e);
        e = e + r2d_xor_lane<16>(e);
        if (c == 0 || e < best_e) { best_e = e; best_s = s; best_h = __builtin_bit_cast(uint16_t, sh); }
    }
    const float inv = best_s > 0.0f ? 1.0f / best_s : 0.0f;
    uint32_t w = 0, wh = 0;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const int q = best_s > 0.0f
                    ? (int)fminf(fmaxf(floorf(v[j] * inv), kCmin<BITS>), kCmax<BITS>) : 0;
        w |= ((uint32_t)q & 15u) << (4 * j);
        if constexpr (BITS == 6) wh |= (((uint32_t)q >> 4) & 3u) << hi_bit((lane * VPL + j) & 15);
    }
    *lo = w;
    if constexpr (BITS == 6) *hi = wh;
    return best_h;
}

template <int VPL>
__device__ __forceinline__ void put_codes(uint8_t* dst, uint32_t w) {
    static_assert(VPL >= 2, "put_codes requires HD >= 64 (VPL >= 2)");
    if constexpr (VPL == 8)      *(uint32_t*)dst = w;
    else if constexpr (VPL == 4) *(uint16_t*)dst = (uint16_t)w;
    else                         *dst = (uint8_t)w;
}

template <int VPL>
__device__ __forceinline__ void put_hi(uint8_t* plane, uint32_t w, int lane) {
    constexpr int G = 16 / VPL;
    if constexpr (G >= 2)  w |= r2d_xor_lane_u32<1>(w);
    if constexpr (G >= 4)  w |= r2d_xor_lane_u32<2>(w);
    if constexpr (G >= 8)  w |= r2d_xor_lane_u32<4>(w);
    if constexpr (G >= 16) w |= r2d_xor_lane_u32<8>(w);
    if ((lane & (G - 1)) == 0) *(uint32_t*)(plane + 4 * (lane / G)) = w;
}

template <int HD, int BITS>
__device__ __forceinline__ void store_head(float (&x)[HD / 32], int lane, int half, float nrm,
                                           int rot, uint8_t* r0, uint8_t* r1) {
    constexpr int VPL = HD / 32;
    uint32_t w = 0, wh = 0;
    const uint16_t sc = quant<HD, BITS>(x, lane, nrm, rot, &w, &wh);
    constexpr size_t SOFF = (size_t)HD * BITS / 4;
    const size_t lo = (size_t)half * (HD / 2) + (size_t)lane * (VPL / 2);
    const size_t hp = (size_t)HD + (size_t)half * (HD / 4);
    uint8_t* rows[2] = { r0, r1 };
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        uint8_t* r = rows[i];
        if (!r) continue;
        put_codes<VPL>(r + lo, w);
        if constexpr (BITS == 6) put_hi<VPL>(r + hp, wh, lane);
        if (lane == 0) *(uint16_t*)(r + SOFF + 2 * half) = sc;
    }
}

// ---- the attention side (lane-major native gfx1030 kernels) ----------------------------------

// y = (R x) * scale for a row held lane-major, VPL = HD / 32 a lane (native gfx1030 decode/prefill).
// Caller passes nrm = mul / sqrt(HD) (e.g. mul * 0.0625f at HD=256).
template <int HD>
__device__ __forceinline__ void rot_wave(float (&v)[HD / 32], int lane, float nrm) {
    constexpr int VPL = HD / 32;
    flip<VPL>(v, sign_bits(lane * VPL, VPL));
    r2d_fwht_wave<HD>(v, lane);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = v[j] * nrm;
}

// x = R^T y for a row held lane-major, VPL = HD / 32 a lane (native decode/prefill & split-KV merge).
template <int HD>
__device__ __forceinline__ void unrot_wave(float (&v)[HD / 32], int lane) {
    constexpr int VPL = HD / 32;
    r2d_fwht_wave<HD>(v, lane);
    const float nrm = HD == 256 ? 0.0625f : HD == 64 ? 0.125f : 1.0f / sqrtf((float)HD);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = v[j] * nrm;
    flip<VPL>(v, sign_bits(lane * VPL, VPL));
}

// 16-lane QSA union map: lane half `l16 = lane & 15` holds dims l16*8..+7 in v0 and
// (l16+16)*8..+7 in v1. Runs stages 1..64 via r2d_fwht_part<8, 16> (strictly within each 16-lane
// half, zero cross-half traffic) and stage 128 in-lane between v0 and v1.
__device__ __forceinline__ void rot256_half16(float (&v0)[8], float (&v1)[8], int l16, float nrm) {
    flip<8>(v0, sign_bits(l16 * 8, 8));
    flip<8>(v1, sign_bits((l16 + 16) * 8, 8));
    r2d_fwht_part<8, 16>(v0, l16);
    r2d_fwht_part<8, 16>(v1, l16);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = v0[j], b = v1[j];
        v0[j] = (a + b) * nrm;
        v1[j] = (a - b) * nrm;
    }
}

__device__ __forceinline__ void unrot256_half16(float (&v0)[8], float (&v1)[8], int l16) {
    r2d_fwht_part<8, 16>(v0, l16);
    r2d_fwht_part<8, 16>(v1, l16);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float a = v0[j], b = v1[j];
        v0[j] = (a + b) * 0.0625f;
        v1[j] = (a - b) * 0.0625f;
    }
    flip<8>(v0, sign_bits(l16 * 8, 8));
    flip<8>(v1, sign_bits((l16 + 16) * 8, 8));
}

// ---- the attention side (generic replicated-half WMMA fallback) ------------------------------

template <int STEP, int PAIR>
__device__ __forceinline__ void rot256_q_runs(const uint16_t* qp, int hi, float mul,
                                              uint32_t (&w)[8][8]) {
    static_assert((8 * STEP == 256 && PAIR < STEP) || 8 * STEP == PAIR, "eight runs and their pairs cover 256");
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const float s = mul * 0.0625f;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const int d0 = STEP * t;
        float a[16], b[16];
        const uint4 a0 = *(const uint4*)(qp + d0),        a1 = *(const uint4*)(qp + d0 + 8);
        const uint4 b0 = *(const uint4*)(qp + d0 + PAIR), b1 = *(const uint4*)(qp + d0 + PAIR + 8);
        const uint32_t aw[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
        const uint32_t bw[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            a[2 * k]     = __builtin_bit_cast(float, aw[k] << 16);
            a[2 * k + 1] = __builtin_bit_cast(float, aw[k] & 0xffff0000u);
            b[2 * k]     = __builtin_bit_cast(float, bw[k] << 16);
            b[2 * k + 1] = __builtin_bit_cast(float, bw[k] & 0xffff0000u);
        }
        float z[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const float x0 = sign_bit(d0 + e)        ? -a[e] : a[e];
            const float x1 = sign_bit(d0 + PAIR + e) ? -b[e] : b[e];
            z[e] = hi ? x0 - x1 : x0 + x1;
        }
#pragma unroll
        for (int st = 1; st < 16; st <<= 1)
#pragma unroll
            for (int e = 0; e < 16; ++e)
                if ((e & st) == 0) {
                    const float p = z[e], q = z[e + st];
                    z[e] = p + q;
                    z[e + st] = p - q;
                }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const h2 p = { (_Float16)(z[2 * k] * s), (_Float16)(z[2 * k + 1] * s) };
            w[t][k] = __builtin_bit_cast(uint32_t, p);
        }
    }
#pragma unroll
    for (int st = 1; st < 8; st <<= 1)
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if ((t & st) == 0)
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const h2 p = __builtin_bit_cast(h2, w[t][k]), q = __builtin_bit_cast(h2, w[t + st][k]);
                    w[t][k] = __builtin_bit_cast(uint32_t, p + q);
                    w[t + st][k] = __builtin_bit_cast(uint32_t, p - q);
                }
}

__device__ __forceinline__ void rot256_q_ds2(const uint16_t* qp, int dh, float mul,
                                             uint32_t (&w)[8][8]) {
    rot256_q_runs<16, 128>(qp, dh, mul, w);
}

template <typename V8>
__device__ __forceinline__ void unrot256_acc(V8 (&acc)[16], int h) {
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float v = acc[dt][e], p = r2d_xor_lane<16>(v);
            acc[dt][e] = h ? p - v : v + p;
        }
#pragma unroll
    for (int st = 1; st < 8; st <<= 1)
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
#pragma unroll
            for (int e = 0; e < 8; ++e)
                if ((e & st) == 0) {
                    const float p = acc[dt][e], q = acc[dt][e + st];
                    acc[dt][e] = p + q;
                    acc[dt][e + st] = p - q;
                }
#pragma unroll
    for (int st = 1; st < 16; st <<= 1)
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
            if ((dt & st) == 0)
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float p = acc[dt][e], q = acc[dt + st][e];
                    acc[dt][e] = p + q;
                    acc[dt + st][e] = p - q;
                }
#pragma unroll
    for (int dt = 0; dt < 16; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const float v = acc[dt][e] * 0.0625f;
            acc[dt][e] = sign_bit(16 * dt + 2 * e + h) ? -v : v;
        }
}

// ---- reader helpers (MLA / half-wave) -------------------------------------------------------

__device__ __forceinline__ void get6x16(uint32_t lo0, uint32_t lo1, uint32_t hb, float s,
                                        float (&v)[16]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int sh = 8 * (j >> 1) + 2 * (j & 1);
        const uint32_t u0 = ((lo0 >> (4 * j)) & 15u) | (((hb >> sh) & 3u) << 4);
        const uint32_t u1 = ((lo1 >> (4 * j)) & 15u) | (((hb >> (sh + 4)) & 3u) << 4);
        v[j]     = ((float)(u0 >= 32u ? (int)u0 - 64 : (int)u0) + 0.5f) * s;
        v[8 + j] = ((float)(u1 >= 32u ? (int)u1 - 64 : (int)u1) + 0.5f) * s;
    }
}

template <int VPL, int LPG>
__device__ __forceinline__ void rot_on(float (&v)[VPL], int lane, float nrm) {
    flip<VPL>(v, sign_bits((lane & (LPG - 1)) * VPL, VPL));
    r2d_fwht_part<VPL, LPG>(v, lane);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = v[j] * nrm;
}

template <int VPL, int LPG>
__device__ __forceinline__ void unrot_on(float (&v)[VPL], int lane, float nrm) {
    r2d_fwht_part<VPL, LPG>(v, lane);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = v[j] * nrm;
    flip<VPL>(v, sign_bits((lane & (LPG - 1)) * VPL, VPL));
}

template <int VPL, int LPG>
__device__ __forceinline__ void rot_half(float (&v)[VPL], int lane, float nrm, int mask, int on) {
    if (mask == 3) { rot_on<VPL, LPG>(v, lane, nrm); return; }
    float x[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) x[j] = v[j];
    flip<VPL>(v, on ? sign_bits((lane & (LPG - 1)) * VPL, VPL) : 0u);
    r2d_fwht_part<VPL, LPG>(v, lane);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = on ? v[j] * nrm : x[j];
}

template <int VPL, int LPG>
__device__ __forceinline__ void unrot_half(float (&v)[VPL], int lane, float nrm, int mask, int on) {
    if (mask == 3) { unrot_on<VPL, LPG>(v, lane, nrm); return; }
    float x[VPL];
#pragma unroll
    for (int j = 0; j < VPL; ++j) x[j] = v[j];
    r2d_fwht_part<VPL, LPG>(v, lane);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = v[j] * nrm;
    flip<VPL>(v, on ? sign_bits((lane & (LPG - 1)) * VPL, VPL) : 0u);
#pragma unroll
    for (int j = 0; j < VPL; ++j) v[j] = on ? v[j] : x[j];
}

}  // namespace r2d_i4r
