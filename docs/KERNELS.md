# Kernel Libraries & Benchmarking

Radiance loads kernel libraries from `$RADIANCE_HOME/kernels/*.so` in alphabetical hierarchy order (first matching kernel row wins; `libref` is the last-resort oracle and is refused for production serving unless explicitly requested).

## Shipped Kernel Libraries

| Library | Target | Role |
|---|---|---|
| `libr4d` | AMD RDNA4 (`^gfx12`: `gfx1200`, `gfx1201`, `gfx12-generic`) | Production HIP kernels for RDNA4 |
| `libhalo` | AMD RDNA 3.5 (`^gfx115`: `gfx1151`, `gfx1152`) | Production WMMA HIP kernels (preferred over `libr3d` on `gfx115x`) |
| `libr3d` | AMD RDNA3 (`^gfx11`: `gfx1100..1103`, `gfx1150..1151`, `gfx11-generic`) | RDNA3 HIP kernels (libhalo's, ported); the only device library on `gfx110x` |
| `libr2d` | AMD RDNA2 (`^gfx103`: `gfx1030`..`gfx1036`, `gfx10-3-generic`) | RDNA2 HIP kernels; wave32 VALU, since the family has no matrix cores |
| `libv20` | AMD Vega 20 (`^gfx906`: Instinct MI50/MI60, Radeon VII) | Production HIP kernels for Vega 20 (opt-in via `-DRAD_GPU_TARGETS=gfx906`) |
| `libcdna` | AMD CDNA1 (`^gfx908`: Instinct MI100) | Production MFMA HIP kernels for CDNA1 (opt-in via `-DRAD_GPU_TARGETS=gfx908`) |
| `libgeneric` | All AMD GPU targets (`^gfx`) | Shared hardware-neutral HIP kernels loaded behind `libr4d`, `libhalo`, `libr3d`, `libr2d`, `libv20` and `libcdna` |
| `libavx` | x86-64 CPU (AVX-512 / AVX2+FMA / AVX / scalar) | Production host kernels, runtime-dispatched by CPU feature |
| `libref` | Host C++ | Reference oracle for `rad-kbench` and unit tests |
| `plugin/glm` | AMD RDNA4 (`^gfx12`) + host ref | Fused GLM-5.3-Flash SwiGLU/quant and int8 MLA kernels |
| `plugin/spechub` | AMD RDNA3/4 (`^gfx1[12]`) + host ref | Maximal-coupling speculative draft verification kernels |

## Verifying & Benchmarking with `rad-kbench`

`rad-kbench` verifies every kernel row against `libref` and optionally benchmarks throughput on the local hardware. Rather than committing a stale multi-megabyte snapshot to the repository, generate a report for your own cards and build:

```sh
export RADIANCE_HOME=$PWD/build/radiance_home

# Correctness against recorded fixtures (no model weights required)
build/bin/rad-kbench --fixture data/kernels.rkb --fixture data/kernels_moe.rkb

# Correctness + speed benchmark + markdown report
build/bin/rad-kbench --fixture data/kernels.rkb --fixture data/kernels_moe.rkb \
  --bench --report kernels-report.md

# Verify against a specific model container
build/bin/rad-kbench --model /path/to/model.rad --bench
```

### What `rad-kbench` Measures

- **Correctness:** Compares each kernel's output against `libref` (max absolute and relative error) over recorded or model-declared geometries.
- **Speed:** Device kernels are timed via GPU timestamps (`hipEventElapsedTime`) across timed runs after warmup; host kernels use wall-clock time. Memory bandwidth (`GB/s`) is derived from operand bytes read and written.
- **Memory safety:** Allocates 64 KiB red-zone guards on both sides of every operand and verifies they remain untouched after launch (zero out-of-bounds writes).
- **Not covered:** Multi-rank collectives (`allreduce_sum*`, `allgather`, `reduce_scatter`), which require a live tensor-parallel world and are verified by the multi-GPU `ctest --preset gpu` suite instead.

See [`docs/TOOLS.md`](TOOLS.md) for all `rad-kbench` flags and [`docs/OPS.md`](OPS.md) for the op schema contract.
