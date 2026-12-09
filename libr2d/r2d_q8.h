/* r2d_q8.h -- had_quant_act_i8g's group quantiser on RDNA2, shared by the units that write its
 * codes.
 *
 * One group is `G` columns of a bf16 row, rotated by an unnormalised Walsh-Hadamard transform
 * 128 wide (libref's `fwht`, ref_common.h), then scaled by amax(rotated) * (1/127) and rounded to
 * int8. `G` 256 is IQ8R's: two 128-wide rotations under ONE scale, which is what an out projection
 * stored rotated at `group` 256 reads.
 *
 * Two things here decide whether the codes are had_quant_act_i8g's bytes, and both are the
 * reference's own choices rather than a faster equivalent:
 *
 *   - the butterfly's stage order. The stages act on distinct index bits, so any order is the same
 *     transform in exact arithmetic and a different one in f32: x0+x1 then +x2+x3 groups the terms
 *     differently from x0+x2 then +x1+x3. libref runs the distances 1, 2, 4, ... ascending, so
 *     this does too -- within a lane at 1 and 2 (four values a lane, element 4*lane + j), then
 *     across lanes at 4, 8, 16, 32 and 64.
 *   - the scale's own arithmetic: amax * (1/127), the reciprocal as a separate rounding, and
 *     rint of the clamped product. A division would differ in the last bit of some groups, and a
 *     code one off the reference is a wrong code.
 *
 * A lane holds four values, so a wave covers one 128-wide rotation and a `G` 256 group is two
 * waves. Nothing here reads or writes a lane outside its own group: a caller may run one group in
 * wave 0 of a wider workgroup, which is how the gated delta net's epilogue writes the row it has
 * just stored.
 */
#ifndef R2D_Q8_H
#define R2D_Q8_H

#include "r2d_common.h"

namespace {

/* XOR between lane l and lane l ^ N held as a float max: the quantiser's amax is a max across the
 * wave, and gfx103x has no wave-wide max instruction, so the same DPP/swizzle exchanges
 * r2d_xor_sum uses carry it. */
template <int N>
__device__ __forceinline__ float r2d_xor_max(float v) {
    static_assert(N >= 1 && N <= 32 && (N & (N - 1)) == 0, "lane group");
    if constexpr (N >= 2) v = fmaxf(v, __builtin_bit_cast(float, r2d_xor_lane_u32<1>(__builtin_bit_cast(uint32_t, v))));
    if constexpr (N >= 4) v = fmaxf(v, __builtin_bit_cast(float, r2d_xor_lane_u32<2>(__builtin_bit_cast(uint32_t, v))));
    if constexpr (N >= 8) v = fmaxf(v, __builtin_bit_cast(float, r2d_xor_lane_u32<4>(__builtin_bit_cast(uint32_t, v))));
    if constexpr (N >= 16) v = fmaxf(v, __builtin_bit_cast(float, r2d_xor_lane_u32<8>(__builtin_bit_cast(uint32_t, v))));
    if constexpr (N >= 32) v = fmaxf(v, __builtin_bit_cast(float, r2d_xor_lane_u32<16>(__builtin_bit_cast(uint32_t, v))));
    return v;
}

/* One butterfly at element distance 32 * MASK (each lane holds four consecutive values, so the
 * element distance of a lane-xor is four times the lane distance). The lane whose MASK bit is set
 * adds its partner and negates itself: that is v[j + h] = a - b of libref's loop, in the same
 * operand order, and v[j] = a + b on the other side. */
template <int MASK>
__device__ __forceinline__ void r2d_fwht_xstage(float v[4], int lane) {
    const uint32_t sign = (lane & MASK) ? 0x80000000u : 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u = __builtin_bit_cast(uint32_t, v[j]);
        const float o = __builtin_bit_cast(float, r2d_xor_lane_u32<MASK>(u));
        v[j] = __builtin_bit_cast(float, u ^ sign) + o;
    }
}

/* libref's fwht over 128 values held four a lane: the distances 1 and 2 inside the lane, then one
 * wave-wide exchange each for 4, 8, 16, 32 and 64. */
__device__ __forceinline__ void r2d_fwht128(float v[4], int lane) {
    {
        const float a = v[0], b = v[1];        /* distance 1 */
        v[0] = a + b;
        v[1] = a - b;
    }
    {
        const float a = v[2], b = v[3];
        v[2] = a + b;
        v[3] = a - b;
    }
    {
        const float a = v[0], b = v[2];        /* distance 2 */
        v[0] = a + b;
        v[2] = a - b;
    }
    {
        const float a = v[1], b = v[3];
        v[1] = a + b;
        v[3] = a - b;
    }
    r2d_fwht_xstage<1>(v, lane);
    r2d_fwht_xstage<2>(v, lane);
    r2d_fwht_xstage<4>(v, lane);
    r2d_fwht_xstage<8>(v, lane);
    r2d_fwht_xstage<16>(v, lane);
}

/* Four int8 codes of a lane, clamped and rounded as q8_group stores them, in one dword. */
__device__ __forceinline__ uint32_t r2d_q8_pack(const float v[4], float inv) {
    uint32_t pk = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float c = v[j] * inv;
        if (c > 127.0f) c = 127.0f;
        if (c < -127.0f) c = -127.0f;
        pk |= ((uint32_t)(int32_t)rintf(c) & 0xffu) << (8 * j);
    }
    return pk;
}

/* The scale of amax: amax * (1/127), or 1 for an all-zero group (q8_group's choice, so a row of
 * zeros gives zero codes and not a NaN).
 *
 * `amax` may be computed in this wave alone (`G` 128) or combined across two (`G` 256), so the
 * caller passes the finished value. */
__device__ __forceinline__ float r2d_q8_scale(float amax) {
    return amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f;
}

/* Write one group: `src` are the `G` bf16 values, `code` where its `G` int8 codes go, `scale`
 * where the group's f32 scale goes. `sh` is two floats of the caller's LDS, untouched for `G`
 * 128. Every thread of the workgroup must call this (two barriers inside for `G` 256).
 *
 * The values are read back from where they were STORED, not kept in a register: the fused
 * quantiser must round `o` to bf16 first, as had_quant_act_i8g over the finished tensor would. */
template <int G>
__device__ __forceinline__ void r2d_q8_group(const uint16_t* __restrict__ src,
                                             int8_t* __restrict__ code, float* __restrict__ scale,
                                             float* sh, int tid) {
    static_assert(G == 128 || G == 256, "one or two 128-wide rotations");
    constexpr int kRot = G / 128;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int base = 128 * wave + 4 * lane;
    float v[4];
    const bool mine = wave < kRot;
    if (mine) {
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = bf16_to_f32(src[base + j]);
        r2d_fwht128(v, lane);
        float m = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) m = fmaxf(m, fabsf(v[j]));
        /* The reduction itself runs with the whole wave active: an exchange in a one-lane branch
         * reads whatever the inactive lanes happen to hold, which is not their amax. Only the
         * store is lane 0's. */
        const float wave_max = r2d_xor_max<32>(m);
        if (lane == 0) sh[wave] = wave_max;
    }
    /* Every wave of the caller's workgroup reaches this barrier, so it costs one even at `G` 128.
     * It is what makes sh[] readable: a wave's store is not visible to its own lanes' next load
     * otherwise, and the second rotation of a 256-wide group needs the first wave's amax. */
    __syncthreads();
    const float sc = r2d_q8_scale(kRot == 2 ? fmaxf(sh[0], sh[1]) : sh[0]);
    if (mine) *(uint32_t*)(code + base) = r2d_q8_pack(v, 1.0f / sc);
    if (tid == 0) *scale = sc;
    /* Finish reading sh[] across all waves before a loop caller can overwrite sh[] on the next
     * iteration. */
    if constexpr (kRot == 2) __syncthreads();
}

}  /* namespace */

#endif /* R2D_Q8_H */
