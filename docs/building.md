# Building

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
