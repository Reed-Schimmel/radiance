/* cdna_launch.h -- kernel launch wrapper for libcdna. */
#ifndef CDNA_LAUNCH_H
#define CDNA_LAUNCH_H

#include <hip/hip_runtime.h>

#define CDNA_KNAME(...) __VA_ARGS__

#define CDNA_KLAUNCH(kern, grid, block, stream, ...) \
    kern<<<(grid), (block), 0, (stream)>>>(__VA_ARGS__)

#define CDNA_KLAUNCH_SHM(kern, grid, block, shmem, stream, ...) \
    kern<<<(grid), (block), (shmem), (stream)>>>(__VA_ARGS__)

#endif /* CDNA_LAUNCH_H */
