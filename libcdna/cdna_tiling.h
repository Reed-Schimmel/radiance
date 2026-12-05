/* cdna_tiling.h -- LDS swizzle shared by libcdna's tiled rows. */
#ifndef CDNA_TILING_H
#define CDNA_TILING_H

namespace {

__device__ __forceinline__ int srow(int row, int c8, int pitch)
{
    return row * pitch + (((c8 ^ (row & 7)) & (pitch / 8 - 1)) << 3);
}

__device__ __forceinline__ int srow_pair(int row, int kc, int pitch)
{
    return srow(row, kc >> 3, pitch) + (kc & 7);
}

}  // namespace

#endif /* CDNA_TILING_H */
