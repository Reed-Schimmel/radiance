/* r2d_common.h -- wave32 primitives for RDNA2 (gfx1030 / gfx1031 / gfx1032).
 *
 * What shapes the kernels in this library:
 *   - Wavefront size 32 (RDNA executes a wave64 as two cycles of the same VALU; wave32 is the
 *     native width and the one every row here uses).
 *   - 64 KiB LDS per CU, 128 B a cycle, and no asynchronous global->LDS copy: a tile is loaded by
 *     the lanes that will read it, one dword at a time, behind a barrier.
 *   - No matrix cores and no bf16 arithmetic. The multiply-accumulate throughput available is one
 *     fp32 MAC a lane a cycle, or two with v_dot2_f32_f16 / four with v_dot4_i32_i8 on f16 and i8
 *     operands (r2d_codecs.h).
 *   - DPP16 and v_permlanex16 are not in this family: a cross-lane exchange inside 32 lanes is
 *     DPP quad_perm for the low two XOR distances and ds_swizzle for the quarter-wave ones.
 */
#ifndef R2D_COMMON_H
#define R2D_COMMON_H

#include "r2d_codecs.h"

#include <hip/hip_runtime.h>
#include <cstdint>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
#if __AMDGCN_WAVEFRONT_SIZE != 32
#error "libr2d kernels are written for wave32 (gfx103x)"
#endif
#endif

enum : int { kWave = 32 };
enum : int { kLdsCap = 64 * 1024 };

typedef unsigned int r2d_u32x2 __attribute__((ext_vector_type(2)));
typedef unsigned int r2d_u32x4 __attribute__((ext_vector_type(4)));

/* Occupancy hint. RDNA2 gives a SIMD32 256 VGPRs with one wave resident, 128 with two, 64 with
 * four: a kernel whose tile lives in registers names the waves it wants and lets the compiler cap
 * its allocation. */
#define R2D_WAVES(n) __attribute__((amdgpu_waves_per_eu((n), (n))))

typedef const uint16_t __attribute__((address_space(1))) *r2d_gu16;
__device__ __forceinline__ uint32_t ldg_u16(const uint16_t* p) { return *(r2d_gu16)p; }
__device__ __forceinline__ uint32_t ldg_u32(const uint32_t* p) {
    return *(const __attribute__((address_space(1))) uint32_t*)p;
}

/* ================================================================== lane exchange */
/* XOR between lane l and lane l ^ N, N a power of two below the wave width.
 *   N = 1, 2 : DPP quad_perm (within a quad; the same op on every RDNA family)
 *   N = 4, 8 : ds_swizzle's XOR bitmask, which stays inside the wave
 *   N = 16   : __shfl_xor, one half against the other */
template <int N>
__device__ __forceinline__ uint32_t r2d_xor_lane_u32(uint32_t v) {
    static_assert(N >= 1 && N <= 16 && (N & (N - 1)) == 0, "lane xor within wave32");
    if constexpr (N == 1) {
        return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0xB1, 0xf, 0xf, true);
    } else if constexpr (N == 2) {
        return (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x4E, 0xf, 0xf, true);
    } else if constexpr (N == 4 || N == 8) {
        return (uint32_t)__builtin_amdgcn_ds_swizzle((int)v, ((N << 10) | 0x1f));
    } else {
        return (uint32_t)__shfl_xor(v, 16, kWave);
    }
}

/* Sum of `v` over the N lanes of a group (the group is the low log2(N) lane bits). N lanes take
 * log2(N) XOR steps, so the step at distance d runs when N >= 2d: N = 8 sums lanes 0..7 with the
 * distances 1, 2 and 4, and nothing wider. */
template <int N>
__device__ __forceinline__ float r2d_xor_sum(float v) {
    static_assert(N >= 1 && N <= 32 && (N & (N - 1)) == 0, "lane group");
    if constexpr (N >= 2) v += __builtin_bit_cast(float, r2d_xor_lane_u32<1>(__builtin_bit_cast(uint32_t, v)));
    if constexpr (N >= 4) v += __builtin_bit_cast(float, r2d_xor_lane_u32<2>(__builtin_bit_cast(uint32_t, v)));
    if constexpr (N >= 8) v += __builtin_bit_cast(float, r2d_xor_lane_u32<4>(__builtin_bit_cast(uint32_t, v)));
    if constexpr (N >= 16) v += __builtin_bit_cast(float, r2d_xor_lane_u32<8>(__builtin_bit_cast(uint32_t, v)));
    if constexpr (N >= 32) v += __builtin_bit_cast(float, r2d_xor_lane_u32<16>(__builtin_bit_cast(uint32_t, v)));
    return v;
}

/* A wave-wide sum, used by the reductions that have no lane grouping. */
__device__ __forceinline__ float r2d_wave_sum(float v) {
    return r2d_xor_sum<32>(v);
}

/* The same exchange in float. */
template <int N>
__device__ __forceinline__ float r2d_xor_lane_f(float v) {
    return __builtin_bit_cast(float, r2d_xor_lane_u32<N>(__builtin_bit_cast(uint32_t, v)));
}

/* The same butterfly for a maximum. A max is associative and commutative, so its partition cannot
 * move a result the way a sum's can: this is exactly libref's amax over the group, whatever the
 * order. */
template <int N>
__device__ __forceinline__ float r2d_xor_max(float v) {
    static_assert(N >= 1 && N <= 32 && (N & (N - 1)) == 0, "lane group");
    if constexpr (N >= 2)  v = fmaxf(v, r2d_xor_lane_f<1>(v));
    if constexpr (N >= 4)  v = fmaxf(v, r2d_xor_lane_f<2>(v));
    if constexpr (N >= 8)  v = fmaxf(v, r2d_xor_lane_f<4>(v));
    if constexpr (N >= 16) v = fmaxf(v, r2d_xor_lane_f<8>(v));
    if constexpr (N >= 32) v = fmaxf(v, r2d_xor_lane_f<16>(v));
    return v;
}

__device__ __forceinline__ float r2d_wave_max(float v) { return r2d_xor_max<32>(v); }

#endif /* R2D_COMMON_H */
