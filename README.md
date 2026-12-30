# AMPED

**A**ccelerated **M**ixed-**P**recision **E**lectronic-structure **D**FT.

A plane-wave density functional theory code for periodic systems, written in C++
on Kokkos and designed for GPUs. It has two goals of equal weight:

1. **Speed.** Batched GPU kernels, mixed precision, and algorithms chosen for the
   hardware.
2. **Readability.** Short functions, concise files, and comments that cite the
   original papers, so that someone new can follow the flow of the code.

## Status

Under construction. There so far: the device layer (arrays, parallel loops, batched
FFTs, dense linear algebra, scratch memory), the plane-wave basis, and a reader for
norm-conserving pseudopotential files. It cannot run a calculation yet. The design and
the build order are in [docs/design.md](docs/design.md), timings in
[docs/performance.md](docs/performance.md).

## Building

<!-- building: start -->
Requirements: CMake 3.27 or newer, Ninja, a C++20 compiler, and either

- **GPU:** the CUDA toolkit 13.0 Update 2 or newer with cuFFT, cuBLAS and cuSOLVER
  (tested with 13.4; older ones lack emulated double precision), or
- **CPU:** BLAS, LAPACK, and FFTW in single and double precision.

Kokkos, kokkos-fft and Catch2 are downloaded and built with the project.

```sh
# GPU
cmake --preset cuda
cmake --build build-cuda
ctest --preset cuda

# CPU reference build
scripts/install_fftw.sh        # only if FFTW is not installed; builds into .deps/
cmake --preset cpu
cmake --build build-cpu
ctest --preset cpu
```

The FFT grid is chosen for speed and can be slightly larger than necessary. To
always take the smallest grid that fits, as most plane-wave codes do, add
`-DAMPED_DEFAULT_GRID_CHOICE=smallest` to the `cmake --preset` line.

Paths that are specific to one machine (where CUDA or BLAS live) belong in
`CMakeUserPresets.json`, which is not tracked.
<!-- building: end -->

## Tests and code style

Every pull request is built and tested on the CPU by GitHub Actions, which also
checks the formatting. There is no GPU there: the GPU build and the static checks
are run by hand.

Formatting follows `.clang-format` and the static checks follow `.clang-tidy`.
One script checks both. It needs a configured CPU build:

```sh
scripts/lint.sh                  # report, for the whole tree
scripts/lint.sh --fix            # reformat in place, then report
scripts/lint.sh --fix --changed  # static checks only on what the uncommitted work affects
```

## Documentation

The files in `docs/` are published at <https://nkeilbart.github.io/AMPED/>. To build the
site locally:

```sh
pip install -r docs/requirements.txt
sphinx-build -W --keep-going docs build-docs
```

## Layout

| Path | Content |
|---|---|
| `src/amped/device/` | The device layer: arrays, parallel loops, FFTs and linear algebra; the only code that calls vendor libraries |
| `src/amped/basis/` | Cell, k-points, FFT grid, plane waves, and moving bands to and from the grid |
| `src/amped/pseudopotential_reader/` | Reader for pseudopotential files (UPF); needs only the C++ standard library |
| `src/amped/testing/` | Test entry point and shared test helpers |
| `benchmarks/` | Timing programs |
| `cmake/`, `scripts/` | Build support |
| `docs/` | The documentation site: theory, validation, measurements, design |

Unit tests sit next to the code they test, as `<name>.test.cpp`.

## Scope

| In scope | Out of scope |
|---|---|
| Periodic solids, from small cells with many k-points to large supercells | Gaussian basis sets |
| Norm-conserving, ultrasoft and PAW pseudopotentials (UPF) | Linear-scaling methods |
| GGA, meta-GGA and hybrid functionals | Distributing one k-point's FFT across nodes |
| Single node, one or more GPUs | |

## License

Apache License 2.0, see [LICENSE](LICENSE).
