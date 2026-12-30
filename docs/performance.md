# Performance

All numbers are *measured* on one NVIDIA RTX 5080 (16 GB) unless stated
otherwise. They come from the programs in `benchmarks/`, run on an otherwise idle
card. Each part is timed as it is written. The "raw CUDA" column and the timing of
Kokkos's multi-dimensional loop come from test programs that are not in this
repository.

## Device layer against the raw libraries

`benchmarks/device_layer.cpp`, 16.8 million grid points in every case:

| Operation | Raw CUDA | Device layer |
|---|---|---|
| FFT round trip, single | 0.97 ms | 1.29 ms |
| FFT round trip, single, unscaled | 0.97 ms | 0.96 to 1.02 ms |
| FFT round trip, double | 4.7 to 8.1 ms | 5.2 to 8.5 ms |
| FFT round trip, double, unscaled | 4.7 to 8.1 ms | 4.5 to 7.9 ms |
| Overlap, 512 bands, single | 3.1 ms | 2.9 ms |
| Overlap, 512 bands, double | 110 ms | 108 ms |

The FFT difference is the pass that divides by the number of grid points after the
forward transform. `BatchedFft::to_reciprocal_unscaled` leaves it out, for callers
that can fold the factor into a kernel of their own.

## Parallel loops

The loops of `device/parallel.hpp` run as one flat loop whose position is split
back into indices. With Kokkos's multi-dimensional loop the same kernels were
several times slower on the GPU: multiplying 16.8 million grid values by a
potential took about 3 ms instead of 0.33 ms.
