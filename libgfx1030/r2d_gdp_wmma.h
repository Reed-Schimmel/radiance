#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "r2d_gfx12_wmma_emu.h"

typedef __bf16 v8bf __attribute__((ext_vector_type(8)));

__device__ __forceinline__ unsigned short f2bf(float f) {
    return (unsigned short)((__builtin_bit_cast(unsigned, f) + 0x8000u) >> 16);
}
__device__ __forceinline__ unsigned f2bf2(float a, float b) {
    return (unsigned)f2bf(a) | ((unsigned)f2bf(b) << 16);
}
__device__ __forceinline__ uint2 f2bf4(float a, float b, float c, float d) {
    return { f2bf2(a, b), f2bf2(c, d) };
}
__device__ __forceinline__ float bf2f(unsigned short h) {
    return __builtin_bit_cast(float, (unsigned)h << 16);
}

__device__ __forceinline__ v8bf fragP(const unsigned short* p) {
    const uint2* pw = (const uint2*)p;
    union { uint2 w[2]; v8bf f; } u;
    u.w[0] = pw[0]; u.w[1] = pw[2];
    return u.f;
}
__device__ __forceinline__ const unsigned short* rowP(const unsigned short* src,
                                                      int pitch, int base, int lane) {
    return src + (base + (lane & 15)) * pitch + 4 * (lane >> 4);
}
__device__ __forceinline__ unsigned rowGo(unsigned rowstride, int row0, int lim, int lane) {
    int r = row0 + (lane & 15); r = r < lim ? r : lim;
    return (unsigned)r * rowstride + 4u * (unsigned)(lane >> 4);
}
__device__ __forceinline__ v8bf fragGo(const unsigned short* base, unsigned off) {
    const uint2* pw = (const uint2*)(base + off);
    union { uint2 w[2]; v8bf f; } u;
    u.w[0] = pw[0]; u.w[1] = pw[2];
    return u.f;
}
__device__ __forceinline__ v8bf fragO(const char* sb, unsigned off) {
    const uint2* pw = (const uint2*)(sb + off);
    union { uint2 w[2]; v8bf f; } u;
    u.w[0] = pw[0]; u.w[1] = pw[2];
    return u.f;
}
#ifndef LDSOPAQUE
#define LDSOPAQUE(x) asm("" : "+v"(x))
#endif

__device__ __forceinline__ v8bf frag(const unsigned short* src, int pitch,
                                     int base, int kbase, int lane) {
    return fragP(rowP(src, pitch, base, lane) + kbase);
}
__device__ __forceinline__ v8bf fragT(const unsigned short* src, int pitch,
                                      int base, int kbase, int lane) {
    int idx = base + (lane & 15);
    int k0 = kbase + 4 * (lane >> 4);
    union { unsigned short h[8]; v8bf f; } u;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        u.h[e]     = src[(size_t)(k0 + e) * pitch + idx];
        u.h[4 + e] = src[(size_t)(k0 + 8 + e) * pitch + idx];
    }
    return u.f;
}
__device__ __forceinline__ v16hf gdp_bf16_to_f16(v16bf a) {
    uint32_t u[8], h[8];
    __builtin_memcpy(u, &a, 32);
    typedef _Float16 gdp_f16x2 __attribute__((ext_vector_type(2)));
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float lo = __uint_as_float((u[i] & 0xFFFFu) << 16);
        const float hi = __uint_as_float(u[i] & 0xFFFF0000u);
        h[i] = __builtin_bit_cast(uint32_t, (gdp_f16x2)__builtin_amdgcn_cvt_pkrtz(lo, hi));
    }
    v16hf out;
    __builtin_memcpy(&out, h, 32);
    return out;
}
__device__ __forceinline__ v8f gdp_mma_f16(v16bf a16, v16bf b16, v8f c_r2d) {
    return r2d_wmma_f16(gdp_bf16_to_f16(a16), gdp_bf16_to_f16(b16), c_r2d);
}
__device__ __forceinline__ v8f mma(v8bf a, v8bf b, v8f c) {
    const v8f z = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
    return c + r2d_gfx12::r2d_to_gfx12(
                   gdp_mma_f16(r2d_gfx12::gather_k16(a), r2d_gfx12::gather_k16(b), z));
}
__device__ __forceinline__ v16bf gather_k16(v8bf a) {
    return r2d_gfx12::gather_k16(a);
}
__device__ __forceinline__ v8f r2d_to_gfx12(v8f d) {
    return r2d_gfx12::r2d_to_gfx12(d);
}
__device__ __forceinline__ v8f mma_raw(v16bf a, v16bf b, v8f c) {
    return gdp_mma_f16(a, b, c);
}
__device__ __forceinline__ v8f mma_raw(v16bf a, v8bf b, v8f c) {
    return gdp_mma_f16(a, r2d_gfx12::gather_k16(b), c);
}
__device__ __forceinline__ v8f mma_raw(v8bf a, v16bf b, v8f c) {
    return gdp_mma_f16(r2d_gfx12::gather_k16(a), b, c);
}
__device__ __forceinline__ v8f mma_raw(v8bf a, v8bf b, v8f c) {
    return gdp_mma_f16(r2d_gfx12::gather_k16(a), r2d_gfx12::gather_k16(b), c);
}
