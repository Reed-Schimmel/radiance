/* v20_fwht.h -- wave64 in-register Fast Walsh-Hadamard Transform (FWHT-128) for Vega 20 (gfx906).
 *
 * Strictly ascending butterfly stride order (1, 2, 4, 8, 16, 32, 64) in FP32 with no LDS and no
 * barriers, bit-identical to libr4d/r4d_fwht.h and libref/ref_quant.cpp under -ffp-contract=off.
 *
 * Two wave64 modes:
 *   - v20_fwht128_half32(float v[4], int lane): each 32-lane half of a wave64 transforms an
 *     independent 128-element group (4 contiguous elements/lane). Uses ONLY DPP/ds_swizzle
 *     (masks 1, 2, 4, 8, 16) -- zero cross-half __shfl_xor! Group absmax via v20_xor_max<32>.
 *   - v20_fwht128_wave64(float v[2], int lane): full wave64 transforms one 128-element group
 *     (2 contiguous elements/lane, ideal for head_v=128 GDN epilogue). Group absmax via wave_max.
 */
#ifndef V20_FWHT_H
#define V20_FWHT_H

#include "v20_common.h"

template <int VPL, int MASK>
__device__ __forceinline__ void v20_fwht_xstage(float* v, int lane) {
    const uint32_t sm = (lane & MASK) ? 0x80000000u : 0u;
#pragma unroll
    for (int j = 0; j < VPL; ++j) {
        const float o = v20_xor_lane<MASK>(v[j]);
        v[j] = __uint_as_float(__float_as_uint(v[j]) ^ sm) + o;
    }
}

/* Generic in-register FWHT over HAD = VPL * LPG elements (LPG in {1,2,4,8,16,32,64}). */
template <int VPL, int LPG>
__device__ __forceinline__ void v20_fwht_part(float* v, int lane) {
    static_assert(VPL >= 1 && (VPL & (VPL - 1)) == 0, "VPL must be power of two");
    static_assert(LPG >= 1 && LPG <= 64 && (LPG & (LPG - 1)) == 0, "LPG in 1..64 power of two");
#pragma unroll
    for (int h = 1; h < VPL; h <<= 1) {
#pragma unroll
        for (int j = 0; j < VPL; ++j) {
            if ((j & h) == 0) {
                const float a = v[j];
                const float b = v[j + h];
                v[j]     = a + b;
                v[j + h] = a - b;
            }
        }
    }
    if constexpr (LPG > 1)  v20_fwht_xstage<VPL, 1>(v, lane);
    if constexpr (LPG > 2)  v20_fwht_xstage<VPL, 2>(v, lane);
    if constexpr (LPG > 4)  v20_fwht_xstage<VPL, 4>(v, lane);
    if constexpr (LPG > 8)  v20_fwht_xstage<VPL, 8>(v, lane);
    if constexpr (LPG > 16) v20_fwht_xstage<VPL, 16>(v, lane);
    if constexpr (LPG > 32) v20_fwht_xstage<VPL, 32>(v, lane);
}

/* 2 groups of 128 per wave64 (32 lanes x 4 values/lane), zero cross-half shuffle. */
__device__ __forceinline__ void v20_fwht128_half32(float v[4], int lane) {
    v20_fwht_part<4, 32>(v, lane);
}

/* 1 group of 128 per wave64 (64 lanes x 2 values/lane). */
__device__ __forceinline__ void v20_fwht128_wave64(float v[2], int lane) {
    v20_fwht_part<2, 64>(v, lane);
}

#endif /* V20_FWHT_H */
