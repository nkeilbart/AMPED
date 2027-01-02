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
| Overlap, 512 bands, emulated double | not run | 14 ms |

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

## Emulated double precision

Consumer cards are slow in double precision. cuBLAS can compute a double-precision matrix
product with fixed-point numbers instead. `benchmarks/emulation_cuda.cpp`, complex
products of two blocks of bands:

| Bands x bands, coefficients | Native | Emulated in one call | Emulated, 4096 coefficients at a time |
|---|---|---|---|
| 64 x 64, 4,000 | 0.27 ms | 0.47 ms, 128 MB | |
| 512 x 16, 17,845 | 1.7 ms | 4.3 ms, 576 MB | 4.7 ms, 160 MB |
| 144 x 144, 17,845 | 4.5 ms | 2.8 ms, 448 MB | 2.9 ms, 128 MB |
| 512 x 144, 17,845 | 11 ms | 5.0 ms, 576 MB | 5.1 ms, 160 MB |
| 512 x 512, 60,000 | 194 ms | 19 ms, 1.3 GB | 26 ms, 160 MB |
| 2048 x 512, 60,000 | 631 ms | 65 ms, 4.8 GB | 63 ms, 384 MB |

`LinearAlgebra` uses these results in three ways:

- **Pieces.** The memory that cuBLAS needs grows with the number of coefficients in one call. In
  pieces of 4096 it is small, for no more than a third of the speed. For 64 silicon atoms 151 MB
  are reserved. The need was measured from 64 x 64 to 4096 x 1024 (`emulated_product_bytes`), and
  the pieces are made to fit.
- **55 bits.** Left to itself cuBLAS chooses the number of bits for each product, which takes
  14 ms for the two products of the nonlocal potential below, instead of 8.2 ms. With 55 bits
  they differ from native ones by 2e-15 of the largest element, as much as rounding. With 45
  bits it is 2e-13.
- **Only where it pays.** Emulation converts every element first. Small products, and those
  with few bands on one side, stay native. So do all products on cards with fast double precision.

An emulated rotation loses accuracy when the bands have very different norms, about as much as
their norms spread. Filtered bands do. With a strong filter, where the spread could reach a
thousand, they are therefore orthonormalized by the triangular solve.

The environment variable `CUBLAS_EMULATE_DOUBLE_PRECISION` overrides all this: 1 emulates native
products too, 0 turns emulation off.

## Applying the inverse Cholesky factor

`benchmarks/orthonormalize.cpp`: a triangular solve over the block against
inverting the small factor and multiplying.

| Coefficients x bands | Precision | Solve | Product | Emulated product |
|---|---|---|---|---|
| 17,845 x 128 | single | 0.18 ms | 0.17 ms | |
| 17,845 x 128 | double | 3.7 ms | 3.2 ms | 2.1 ms |
| 71,380 x 512 | single | 9.3 ms | 12.8 ms | |
| 71,380 x 512 | double | 125 ms | 180 ms | 21 ms |
| 142,760 x 1024 | single | 59 ms | 95 ms | |
| 142,760 x 1024 | double | 851 ms | 1424 ms | 91 ms |

Product times include inverting the factor. In single precision the solve is
the better choice. In double precision the emulated product is faster from 128 bands on, and
6 to 9 times faster with many.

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

## Bands from coefficients to the grid and back

`benchmarks/basis.cpp`, the cases with 16.8 million grid points:

| Part | Single | Double |
|---|---|---|
| Coefficients to grid | 0.18 to 0.20 ms | 0.35 to 0.38 ms |
| Two FFTs, unscaled | 0.95 to 0.98 ms | 4.5 to 7.9 ms |
| Grid to coefficients, with 1/N | 0.01 ms | 0.01 to 0.02 ms |
| Whole trip | 1.1 to 1.2 ms | 4.9 to 8.2 ms |
| Whole trip with a local potential | 1.5 ms | 5.5 to 8.9 ms |

Almost all of "coefficients to grid" is clearing the grid first.

Compared with Quantum ESPRESSO 7.6 (GPU build, same card): 64-atom
silicon, 25 Ry, 72^3 grid, 17,845 plane waves, 128 bands, one k-point. QE's
`vloc_psi` does this trip with the potential for 16 bands per call, in double
precision. Its timing report gives 1.20 s for about 414 such calls, 2.9 ms per
call. The number of calls is derived from the `fftw` count, and not every call
holds a full 16 bands, so per band it is 0.18 to 0.22 ms.

| 16 bands, trip with potential | Per call | Per band |
|---|---|---|
| QE `vloc_psi`, double | 2.9 ms | 0.18 to 0.22 ms |
| AMPED, double | 2.6 ms | 0.16 ms |
| AMPED, single | 0.31 ms | 0.019 ms |

In double precision the two are close, as expected: both spend the time in the
same cuFFT. The gain is in single precision, about ten times per band. With all
128 bands in one call AMPED takes 20.5 ms in double (0.16 ms per band) but
7.2 ms in single (0.056 ms per band), slower per band than calls of 16: this is
the step at 64 MB per call described above.

## Applying the Hamiltonian

`benchmarks/hamiltonian.cpp`: 64 silicon atoms, 25 Ry, 72^3 grid, 17,845 plane waves,
512 projectors, 128 bands, one k-point.

| | Whole | Kinetic and local | Nonlocal | Per band |
|---|---|---|---|---|
| AMPED, single, 16 bands on the grid | 3.5 ms | 2.4 ms | 1.1 ms | 0.027 ms |
| AMPED, single, 128 bands on the grid | 5.1 ms | 4.0 ms | 1.1 ms | 0.040 ms |
| AMPED, double, 16 bands on the grid | 30 ms | 21 ms | 9.2 ms | 0.23 ms |
| AMPED, double, native products | 42 ms | 21 ms | 21 ms | 0.33 ms |
| Quantum ESPRESSO `h_psi`, double | | | | about 0.37 ms |

The number for Quantum ESPRESSO is an estimate from an earlier run: 2.42 s in `h_psi`,
divided by about 6,600 applications to one band. That count is derived from the number of
FFTs in its timing report. Single precision is about eight times faster than double.

Only 829 of the 5184 columns of the grid along z hold plane waves, and 33 of its 72 planes
along x. Transforming only these was tried. In double precision it takes the local term from 19
to 14 ms, but in single from 2.5 to 3.0 ms. It is not used: it needs a second way of doing FFTs, for
the precision that is to do the smaller part of the work.

## One iteration of the eigensolver

`benchmarks/chebyshev.cpp`: the same system, 16 bands on the grid at once, a filter of
degree 10.

| | Single | Double |
|---|---|---|
| One iteration | 43 ms | 349 ms |
| of which the filter (10 applications of H) | 36 ms | 301 ms |
| orthonormalization | 0.6 ms | 6 ms |
| Rayleigh-Ritz step, with the residual | 7 ms | 42 ms |
| Top of the spectrum (6 Lanczos steps), after large changes of the potential only | 1.7 ms | 4.3 ms |

Starting from noise, the residual per band falls from 3.3 to 1e-3 hartree in 7 iterations,
in both precisions. It then falls slowly, because of the highest bands of the block.

## The density and its potentials

`benchmarks/density.cpp`: the same system. Each is computed once per step of the
self-consistent loop, except the starting density.

| | Single | Double |
|---|---|---|
| Density of 128 bands, 16 on the grid at once | 1.4 ms | 10 ms |
| Hartree potential | | 0.3 ms |
| LDA | | 0.2 ms |
| PBE | | 1.2 to 1.4 ms |
| Starting density, once | | 26 ms |

This is small next to an iteration of the eigensolver. The potentials need scratch for two
complex fields on the density grid, 12 MB here, and for their plane-wave coefficients.

## A whole ground state

`benchmarks/silicon_scf.cpp`: 64 silicon atoms, 25 Ry, 144 bands, from random bands to
self-consistency. Quantum ESPRESSO 7.6 is the GPU build on the same card with the same grid
and number of bands, one process.

| | Iterations | Time | GPU memory |
|---|---|---|---|
| AMPED, mixed precision (the default), density to 1e-7 | 11 | 1.5 s | 1.27 GB |
| AMPED, all in double precision, density to 1e-7 | 11 | 4.9 s | 1.25 GB |
| AMPED, all in single precision, density to 1e-5 | 7 | 0.6 s | 0.97 GB |
| Quantum ESPRESSO, double, to 1e-8 Ry | 12 | 5.9 s | 1.45 GB |

Mixed precision gives the total energy of double precision to 1e-8 Ry. Seven of its iterations
are wholly in single precision, at 47 ms each. The other four have the bands in double and the
corrections in single. About 0.3 s of the 1.5 s are spent once, when the CUDA libraries are first
used in double precision: a second run in the same process takes 1.1 s.

The memory is what `nvidia-smi` shows above the idle card, including the CUDA runtime and
151 MB for emulated products. The projectors in
single precision take 76 MB. Otherwise single precision works in the scratch of double.

With the Chebyshev filter instead of [Davidson](#chebyshev-or-davidson), and all in double
precision, Quantum ESPRESSO is faster. The reason is the solver, not the cost of applying the
Hamiltonian: it applies it to a band about 6,300 times (estimated from its timing
report), the Chebyshev filter here about 25,000 times. The degree of the filter makes little
difference here: with 8 to 12 the time of the whole run changes by 7 % at most.

The [rule](theory/self_consistency.md#precision) for the change of precision was, with the
Chebyshev filter, compared with fixed
thresholds on the density change, for silicon cells of 8 to 64 atoms. For the 64 atoms here the time
hardly depends on it. A threshold of 1e-6 was never reached in two of four systems, because
rounding stops the density before that. The rule has a cost too: in a row of 64 atoms the
density stalls at 2e-7, and the last five to seven iterations are done in double precision. That
run takes 4 to 5 s, against 11.6 s in double, but would also have finished with the filter in single, in 2.5 s.

(chebyshev-or-davidson)=
## Chebyshev or Davidson

Time of the self-consistent loop in seconds, with the iterations in brackets, for silicon with PBE.
The density converges to 1e-7 per electron. The time of Quantum ESPRESSO 7.6 is that of its
`electrons` routine.

| | Davidson, mixed (the default) | Chebyshev, mixed | Davidson, double | Chebyshev, double | Quantum ESPRESSO, double |
|---|---|---|---|---|---|
| 64 atoms, 25 Ry | 1.1 (11) | 1.1 (13) | 4.6 (11) | 6.5 (13) | 5.0 (12) |
| 64 atoms in a row, 25 Ry | 1.7 (16) | 4.8 (30) | 6.0 (15) | 11.4 (25) | 11.3 (29) |
| 8 atoms, 14 k-points, 25 Ry | 0.4 (11) | 1.6 (37) | 1.6 (11) | 4.2 (29) | 4.8 (12) |
| The same, 80 Ry | 1.7 (12) | not in 60 | 7.7 (11) | not in 60 | 8.1 (11) |

`conv_thr` is 1e-8 for the 64 atoms and 1e-10 for the 8. The 8 atoms are displaced by up to
0.2 bohr. Times of AMPED are those of a second run in the same process, without the 0.3 s that the
CUDA libraries take to start, except for the filter with the 80 Ry cell. A filter of a higher degree
converges there, but takes longer: degree 40 needs 14 iterations and 44 s in double.

Most of the gain in mixed precision comes from the corrections, which are in
[single precision](theory/eigensolver.md#corrections-in-single-precision) also when the bands are in double. For the
64 atoms an iteration with all in double takes 330 ms, with the corrections in single 160 ms, and with
all in single 47 ms. It took as many iterations: 11 in each case.

Of the 330 ms, four applications of $H$ are 131 ms and the small eigenproblems about 70 ms. Of the 160 ms,
$H$ is 46 ms, 33 of them for the one application in double. The small eigenproblems, which stay in
double, are now the largest part.

Davidson takes more memory than the filter: 1.27 GB for the 64 atoms in mixed precision and 1.25 GB in
double, against 1.09 and 1.01 GB. It borrows five scratch blocks of 41 MB in mixed precision and seven
in double, the filter two.

With two corrections per iteration instead of three, the 64 atoms take 0.9 s in mixed precision, with
60 MB less memory, and the row 1.3 s. The smaller cells then need over twice the iterations: 27 at 25 Ry
and 29 at 80 Ry, for 0.8 and 2.9 s. Three is the default because it is never far from the best.

### Converged bands, triangular solves and the spectrum bound

The tables above and the one under [Symmetry](#symmetry) were measured before three later improvements.
These are the times before and after, in seconds, in mixed precision. Another job kept half of the
processor busy. That slows both versions, so these times are longer than those above and only
their ratios count. The 64 atoms ran twelve times with each version, in turns: 1.23 to
1.31 s before and 1.15 to 1.22 s after. The other systems ran less often.

| | Before | After | |
|---|---|---|---|
| 64 atoms, 25 Ry | 1.26 (11) | 1.18 (11) | -6 % |
| 64 atoms in a row, 25 Ry | 2.00 (16) | 1.75 (15) | -13 % |
| 8 atoms, 14 k-points, 25 Ry | 0.61 (11) | 0.43 (11) | -30 % |
| The same, 80 Ry | 1.99 (12) | 1.72 (12) | -13 % |
| 2 atoms, 512 k-points | 4.6 (10) | 0.66 (10) | 7 times faster |

- **Triangular solves.** The small eigenproblem needs the inverse of a triangular matrix per k-point.
  Inverting them one after another took 37 ms for 512 matrices of dimension 8. One call
  that solves for all of them takes 0.05 ms. It also saves one of three work arrays.
- **[Converged bands](theory/eigensolver.md#bands-that-have-converged).** For the 64 atoms, 11 ms of
  an iteration in mixed precision, which takes about 160 ms. The iterations all in single precision come
  before any band is dropped. The Fourier transforms hardly gain: they always transform all the bands that
  fit on the grid at once.
- **[The spectrum bound](theory/eigensolver.md#the-top-of-the-spectrum)** without new Lanczos steps: 5 ms per
  iteration in mixed precision and 2 ms in single.

Two other ideas were tried and not kept. Small eigenproblems in single precision, except the last of an
iteration, save 13 ms, but slow the convergence once the density changes by less than 1e-6, which is where
mixed precision begins. And no rule was found that chooses between two and three
corrections: dropping finished bands from the first iteration on helps some cells and
harms others.

The factor 1.5 in the [preconditioner](#block-davidson) was compared with 1,
which needs as many iterations, and 3, which needs more.

## Symmetry

`benchmarks/silicon_kpoints.cpp`, silicon ground states, time of the self-consistent loop:

| | All k-points, mixed | Reduced, mixed | All k-points, double | Reduced, double | Quantum ESPRESSO, reduced |
|---|---|---|---|---|---|
| 2 atoms, 4 x 4 x 4 | 0.36 s (64) | 0.32 s (8) | 0.66 s (64) | 0.46 s (8) | 1.4 s |
| 2 atoms, 8 x 8 x 8 | 2.5 s (512) | 0.41 s (29) | 4.7 s (512) | 0.62 s (29) | 4.7 s |
| 8 atoms, 4 x 4 x 4 | 1.5 s (64) | 0.62 s (10) | 3.6 s (64) | 1.4 s (10) | 4.4 s |

The numbers of k-points are in brackets. AMPED stops at a density change of 1e-7 per electron and
Quantum ESPRESSO at `conv_thr = 1e-10`, which is not the same accuracy. All times include the 0.3 to
0.4 s that the CUDA libraries take to start.

Most of the 2.5 s for 512 k-points was spent on inverting small matrices one after another, which
[no longer happens](#converged-bands-triangular-solves-and-the-spectrum-bound).

Averaging the density over 48 operations takes 1.1 ms for 144,000 plane waves (64 silicon atoms at
25 Ry), once per iteration. It
needs no table: which coefficient an operation moves where is worked out in the loop. Finding the
operations took 0.04 s for a perfect crystal of 1000 atoms, and grows with the square of their
number. Both were timed with a program that is not in the repository.

## Which grid sizes are fast

FFT time is not proportional to the number of grid points. A sweep over every
grid size (`benchmarks/fft_sizes.cpp`) shows that in double precision the time
per point differs by up to a factor of two between neighbouring sizes with
factors 2, 3, 5 and 7, reproducibly and independent of batch size: 64 costs
0.36 ns per point against 0.49 for 63, 80 costs 0.39 against 0.70 for 75, and
100 costs 0.42 against 0.80 for 98. `fft_grid_for` therefore picks the grid with
the lowest estimated FFT time from the measured table in
`basis/fft_size_costs.hpp`, not the smallest that fits. The table is from cuFFT
on the RTX 5080 and is used on every backend, so that a calculation gets the
same grid wherever it runs. `GridChoice::smallest`, or building with
`-DAMPED_DEFAULT_GRID_CHOICE=smallest`, gives the smallest grid with factors 2, 3,
5 and 7 instead; a grid can also be passed to the basis directly.

In single precision the time per point is about the same, 0.05 ns, for almost all
of these sizes. A grid larger than necessary then only costs time and memory, up to
about a quarter more. The default is a choice for double precision; whether it is
right for calculations that do most of their FFTs in single is an open question.
