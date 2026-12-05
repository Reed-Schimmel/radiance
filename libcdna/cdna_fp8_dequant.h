/* cdna_fp8_dequant.h -- E4M3 -> f16 decoding for libcdna. */
#ifndef CDNA_FP8_DEQUANT_H
#define CDNA_FP8_DEQUANT_H

#include <hip/hip_runtime.h>
#include <stdint.h>

#define CDNA_E4M3_TBL 256

namespace {

__device__ __forceinline__ void cdna_e4m3_f16_init(uint16_t* tbl, int tid, int nthreads)
{
    for (int i = tid; i < CDNA_E4M3_TBL; i += nthreads) {
        const uint32_t s = (uint32_t)(i & 0x80) << 8;
        const uint32_t m = (uint32_t)(i & 0x7f);
        uint16_t h;
        if (m == 0x7f) {
            h = (uint16_t)(s | 0x7e00u);
        } else if (m == 0) {
            h = (uint16_t)s;
        } else if (m < 8) {
            uint32_t mm = m, ee = 9u;
            while ((mm & 8u) == 0u) { mm <<= 1; --ee; }
            h = (uint16_t)(s | (ee << 10) | ((mm & 7u) << 7));
        } else {
            h = (uint16_t)(s | ((m + 0x40u) << 7));
        }
        tbl[i] = h;
    }
    __syncthreads();
}

__device__ __forceinline__ uint32_t cdna_e4m3x2_alu(uint32_t b0, uint32_t b1)
{
    const uint32_t s0 = (b0 & 0x80u) << 8, m0 = b0 & 0x7fu;
    const uint32_t s1 = (b1 & 0x80u) << 8, m1 = b1 & 0x7fu;
    const uint32_t n0 = s0 | ((m0 + 0x40u) << 7);
    const uint32_t n1 = s1 | ((m1 + 0x40u) << 7);
    uint32_t r0 = n0, r1 = n1;
    if (__builtin_expect(m0 < 8u || m0 == 0x7fu, 0)) {
        if (m0 == 0x7fu) r0 = s0 | 0x7e00u;
        else if (m0 == 0u) r0 = s0;
        else {
            const uint32_t clz = (uint32_t)__builtin_clz(m0) - 28u;
            r0 = s0 | ((9u - clz) << 10) | (((m0 << clz) & 7u) << 7);
        }
    }
    if (__builtin_expect(m1 < 8u || m1 == 0x7fu, 0)) {
        if (m1 == 0x7fu) r1 = s1 | 0x7e00u;
        else if (m1 == 0u) r1 = s1;
        else {
            const uint32_t clz = (uint32_t)__builtin_clz(m1) - 28u;
            r1 = s1 | ((9u - clz) << 10) | (((m1 << clz) & 7u) << 7);
        }
    }
    return (r0 & 0xffffu) | (r1 << 16);
}

template <int ALU>
__device__ __forceinline__ void cdna_e4m3x8_decode(const uint16_t* tbl, uint2 c, uint32_t w[4])
{
    if constexpr (ALU != 0) {
        (void)tbl;
        w[0] = cdna_e4m3x2_alu( c.x        & 0xffu, (c.x >>  8) & 0xffu);
        w[1] = cdna_e4m3x2_alu((c.x >> 16) & 0xffu,  c.x >> 24);
        w[2] = cdna_e4m3x2_alu( c.y        & 0xffu, (c.y >>  8) & 0xffu);
        w[3] = cdna_e4m3x2_alu((c.y >> 16) & 0xffu,  c.y >> 24);
    } else {
        w[0] = (uint32_t)tbl[ c.x        & 0xffu] | ((uint32_t)tbl[(c.x >>  8) & 0xffu] << 16);
        w[1] = (uint32_t)tbl[(c.x >> 16) & 0xffu] | ((uint32_t)tbl[ c.x >> 24         ] << 16);
        w[2] = (uint32_t)tbl[ c.y        & 0xffu] | ((uint32_t)tbl[(c.y >>  8) & 0xffu] << 16);
        w[3] = (uint32_t)tbl[(c.y >> 16) & 0xffu] | ((uint32_t)tbl[ c.y >> 24         ] << 16);
    }
}

}  // namespace

#endif /* CDNA_FP8_DEQUANT_H */
