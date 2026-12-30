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
| Overlap, 512 bands, emulated double | not run | 23 ms |

The FFT difference is the pass that divides by the number of grid points after the
forward transform. `BatchedFft::to_reciprocal_unscaled` leaves it out, for callers
that can fold the factor into a kernel of their own.

## Parallel loops

The loops of `device/parallel.hpp` run as one flat loop whose position is split
back into indices. With Kokkos's multi-dimensional loop the same kernels were
several times slower on the GPU: multiplying 16.8 million grid values by a
potential took about 3 ms instead of 0.33 ms.

## How much data one FFT call should hold

`benchmarks/fft_batch.cpp`. The time per point depends on the bytes in one call,
not on the grid size or the number of bands. Single precision, nanoseconds per point and transform:

| Bytes in one call | Grids 32, 64, 128 | Grids 48, 96 |
|---|---|---|
| 8 MB | 0.03 to 0.05 | 0.03 |
| 16 MB | 0.02 | 0.022 |
| 27 to 32 MB | 0.016 to 0.017 | 0.017 to 0.019 |
| 54 to 64 MB | 0.022 to 0.029 | 0.027 to 0.029 |
| 108 MB and more | 0.025 to 0.028 | 0.059 |

The step sits where the block stops fitting in the card's 64 MB second-level
cache. Pieces much smaller than 16 MB are slower again, because the fixed cost
of a call shows. In double precision the same step is there at the same number
of bytes, but it is only 5 to 8 %: double is limited by arithmetic on this
card, not by memory.

Two things follow:

- A grid block of at most about 32 MB stays in the cache from one pass to the
  next (coefficients in, transform, multiply, transform, coefficients out) and
  runs at 0.017 ns per point. So the number of bands put on the grid at once
  should be chosen to keep the grid block near that size.
- A block that is larger anyway can be handed to cuFFT in pieces
  (`BatchedFft`'s `transforms_per_call`). For grids with a factor of 3 this
  more than halves the time, 0.059 to 0.025 ns per point. For power-of-two
  grids it gains 5 to 15 % up to 256 MB and nothing beyond.

The best piece size is a property of the card, so it is not written into the
code: `BatchedFft::fastest_transforms_per_call` times a few sizes on the actual
block at setup. On this card it picks 27 to 32 MB where pieces help and the
whole block where they do not.

## Memory for emulated double precision

`benchmarks/emulation_memory_cuda.cpp`. For each emulated product cuBLAS
allocates temporary device memory of its own: nothing up to 256 bands, where it does not emulate, and 3.9 GB at 512 bands,
4.6 GB at 768 and 4.1 GB at 1024. A workspace handed to cuBLAS beforehand
replaces that allocation, but only if it is large enough for the whole need;
a smaller one is ignored. With the workspace the product is also faster,
because the allocation itself is slow: 23 ms against 110 ms at 512 bands,
135 ms against 232 ms at 1024. `LinearAlgebra` therefore emulates only when
it was built with a workspace (`LinearAlgebraShape::emulation_workspace_bytes`),
and redoes a product natively if cuBLAS reports that it could not allocate.
cuBLAS cannot be asked how much it will need, and the need may depend on the
values in the matrices, which here were artificial.

## Applying the inverse Cholesky factor

`benchmarks/orthonormalize.cpp`: a triangular solve over the block against
inverting the small factor and multiplying.

| Coefficients x bands | Precision | Solve | Product | Emulated product |
|---|---|---|---|---|
| 17,845 x 128 | single | 0.18 ms | 0.17 ms | |
| 17,845 x 128 | double | 3.7 ms | 3.1 ms | 3.1 ms |
| 71,380 x 512 | single | 9.3 ms | 12.8 ms | |
| 71,380 x 512 | double | 125 ms | 181 ms | 29 ms |
| 142,760 x 1024 | single | 59 ms | 95 ms | |
| 142,760 x 1024 | double | 857 ms | 1435 ms | 117 ms |

Product times include inverting the factor. In single precision the solve is
the better choice. In double precision with many bands the emulated product is
4 to 7 times faster than the solve.

## Hermitian eigensolver

`benchmarks/eigensolver.cpp`, complex single precision, one matrix:

| Dimension | GPU | CPU |
|---|---|---|
| 16 | 0.23 ms | 0.02 ms |
| 64 | 1.2 ms | 0.31 ms |
| 128 | 2.9 ms | 0.99 ms |
| 256 | 2.1 ms | 4.3 ms |
| 512 | 4.2 ms | 25 ms |
| 1024 | 9.6 ms | 158 ms |

and 32 matrices, as for 32 k-points:

| Dimension | GPU, one call each | GPU, batched (`cusolverDnXsyevBatched`) | CPU, one call each |
|---|---|---|---|
| 16 | 7.1 ms | 0.10 ms | 0.6 ms |
| 64 | 40 ms | 0.40 ms | 9.8 ms |
| 128 | 94 ms | 1.4 ms | 32 ms |
| 256 | 68 ms | 13 ms | 137 ms |

The batched solver gives the same eigenvalues (to 1e-15 in double) and is 5 to
100 times faster than one call per matrix. For a single matrix it is no faster
than the plain solver, and below a dimension of about 200 the CPU is faster
than the GPU by a few milliseconds at most. The batched Cholesky factorization
gains similarly: 32 matrices of dimension 128 take 0.27 ms against 4.8 ms.
