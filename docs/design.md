# Design

What AMPED is meant to be, the decisions behind it, and the order in which it is
built. Parts that exist are marked as done in the build order (section 10);
everything else is planned. Numbers marked *measured* come from short tests on
an NVIDIA RTX 5080; all others are estimates.

## 1. Goals

1. **Speed** on GPUs, for both small cells with many k-points and large supercells.
2. **Readability.** A newcomer should be able to follow the flow of the code.
3. **Broad features**, added without slowing the baseline path.

## 2. Decisions

| Topic | Decision |
|---|---|
| Language | C++20 core; a Python front end is planned |
| GPU layer | Kokkos from the start; CUDA backend first, the CPU as reference |
| Basis | Plane waves |
| Pseudopotentials | One generalized-eigenproblem interface; norm-conserving, then ultrasoft, then PAW. PAW is the production path. Files in UPF |
| Default eigensolver | Block Davidson, with the corrections in single precision |
| Precision | Mixed: single for the bulk, emulated or native double where needed |
| Memory | Allocate once; no allocation or deep copy inside the self-consistent (SCF) loop |
| Reference | The all-double CPU build |
| Target hardware | One consumer GPU with 16 GB; no cluster target yet |

Internal units are Hartree atomic units: energies in hartree, lengths in bohr.
Conversion to rydberg, electronvolt or angstrom happens only at input and output.

## 3. Core algorithms

- **Kernel:** apply the Hamiltonian to a whole block of bands, batched across
  k-points, in one call. Everything else is built on it.
- **Eigensolvers,** all selectable, on the shared kernel:
  1. Block Davidson (default; done)
  2. Chebyshev filtering (done)
  3. Preconditioned conjugate gradient (PPCG or LOBPCG)
  4. RMM-DIIS
  5. Band-by-band conjugate gradient
- **SCF:** density mixing with more weight on long wavelengths, and a starting
  density made of atomic densities.
- **Symmetry:** full k-point reduction.
- **Large cells:** real arithmetic for calculations with the gamma point alone,
  and real-space projectors, chosen at run time.
- **Coarse-to-fine:** converge at a low cutoff and coarse k-mesh, then refine.

## 4. Precision

*Measured*, double against single, same data size:

| Operation | Double is slower by |
|---|---|
| Batched 3D FFT (cuFFT) | 5 to 8 times |
| Pointwise kernel | 2 times |
| Matrix product (cuBLAS gemm) | 20 to 35 times |

Consumer cards have few double-precision units, which is why the last row is so
large. cuBLAS can emulate double-precision products with fixed-point arithmetic.
*Measured*, that is 7 to 14 times faster than native double for 4096 x 4096
products and 2 to 3 times faster for the overlap of two blocks of bands, and
agrees with native double to 1e-13 or better. It needs gigabytes of temporary
memory.

| Data | Precision |
|---|---|
| Everything about the bands in the first SCF iterations | Single |
| The bands in the last SCF iterations | Double; the corrections to them, or their Chebyshev filter, still in single |
| The filter, if a tight tolerance needs it | Double |
| Energy sums, density, potential, mixing history | Double throughout |

The loop moves on when rounding limits the bands, which it sees from their residual
([theory](theory/self_consistency.md#precision)).

Precision is a template parameter. A calculation wholly in double precision is
always available and is the reference for every mixed-precision result.

## 5. Variable-cell relaxation without restarts

- The plane-wave set is fixed over a stretch of steps, so energy and stress stay
  consistent.
- When the cell has changed enough, the basis and FFT grid are rebuilt for the
  current cell, and the density and the bands are carried across.
- Convergence is declared only on a freshly built basis.

## 6. Hybrid functionals

- Adaptively compressed exchange, rebuilt once per outer iteration.
- Pair FFTs batched on the GPU, in single precision where safe.
- Small cells: a coarser k-mesh for exchange; proper Coulomb singularity treatment.
- Large cells: interpolative separable density fitting or localized orbitals.
- With PAW, pair densities need augmentation terms.

## 7. Architecture

Modules depend only on those above them:

1. **Device layer:** arrays, parallel loops, FFTs, linear algebra, scratch
   memory. The only code that calls vendor libraries.
2. **Basis:** cell, plane waves, grids, k-points.
3. **Pseudopotentials:** file reading, projectors, augmentation.
4. **Hamiltonian:** kinetic, local and nonlocal terms, applied to a block of bands.
5. **Eigensolvers.**
6. **Density, potentials and energies.**
7. **Symmetry** of the crystal, the k-points and the density.
8. **SCF loop,** including mixing and the change of precision.
9. **Forces and stress.**
10. **Geometry:** relaxation of atoms and cell, molecular dynamics.
11. **Input, output, Python interface.**

Some modules are written to stand alone, so that other codes can use them: the
pseudopotential file reader and the exchange-correlation functionals need only
the C++ standard library.

Boundary rules, so that modularity does not cost speed:

- Every interface operates on a whole block of bands and k-points.
- Compile-time selection inside the hot path; run-time choices at the SCF level.
- One shared set of array types. Layout: k-point and band first, grid axes last.

Memory rules:

- One workspace object allocates the scratch for the bands at setup. The density grid
  keeps its own: it is always in double precision, the workspace in that of the bands.
- Single precision borrows the scratch memory of double precision and has none of its own.
- Functions write into storage the caller provides and never return new arrays.
- Slices are subviews; work blocks rotate by swapping handles.
- Only scalars return to the host during the SCF loop.
- Tests fail if a component of the SCF loop allocates or makes a deep copy. So far they
  cover the device layer, the Hamiltonian, the density and its potentials, and the whole loop.

## 8. Readability rules

- Names say what the physics is, without abbreviations; units are stated.
- Comments give the equation and cite the original paper.
- Concise files, short functions; the top-level flow reads as named steps.
- C++20 concepts in place of opaque template tricks.
- Unit tests sit next to the code they test.
- Formatting and static checks are the same for all code (clang-format, clang-tidy).

## 9. Libraries

| Need | Choice |
|---|---|
| FFT | kokkos-fft (cuFFT, FFTW) |
| Matrix products, factorizations | The vendor library of each backend, called directly (cuBLAS and cuSOLVER; BLAS and LAPACK) |
| Symmetry | Own finder |
| Pseudopotential files | Own reader for UPF version 2 |
| Dispersion | simple-dftd3 (planned) |
| Less common functionals | libxc (planned) |

Kokkos Kernels is not used. It has no Hermitian eigensolver and cannot request
emulated double precision, so the device layer would need direct vendor calls
anyway, and leaving it out shortens the build.

We found no existing pseudopotential reader that reads the PAW sections of UPF
files and can be used on its own, so AMPED has its own. It reads norm-conserving files
so far; ultrasoft and PAW are planned.

## 10. Build order

| Step | Content |
|---|---|
| 1 | Device layer, workspace, allocation test (done) |
| 2 | Ground states with norm-conserving pseudopotentials: plane-wave basis (done), pseudopotential files (done), local potential and projectors (done), batched kernel (done), Chebyshev solver (done), density and potentials (done), self-consistent loop (done), symmetry (done) |
| 3 | Forces, stress, collinear spin, metals, relaxation of atoms and cell |
| 4 | Mixed precision (done), gamma-point calculations, real-space projectors |
| 5 | Ultrasoft, then PAW |
| 6 | Remaining eigensolvers |
| 7 | Hybrid functionals |
| 8 | DFT+U, meta-GGA, spin-orbit coupling |
| 9 | Perturbation theory (optional) |

## 11. Validation

No code is ground truth. Evidence comes from independent sources:

1. **Internal consistency:** forces and stress equal finite-difference
   derivatives of the energy; a supercell matches its primitive cell with
   k-points.
2. **Analytic cases** for individual modules.
3. **Other codes** run with the identical pseudopotential file. Quantum ESPRESSO
   is the main one.
4. **All-electron reference** equations of state (planned).

Speed is measured at three levels: against the raw vendor library, to see what
our own layers cost; kernel against kernel with other codes; and time to the
same SCF convergence, the only fair comparison between different eigensolvers.
Our numbers are given in single and in double precision, so that the gain from
precision is separated from the gain from design.

## 12. Hardware limits on 16 GB

Rough estimate for silicon at 40 Ry, per block of wave functions:

| Atoms | Complex double | Real, single |
|---|---|---|
| 250 | 1.2 GB | 0.3 GB |
| 500 | 4.6 GB | 1.2 GB |
| 1,000 | 18 GB | 4.6 GB |

The lower cutoff of PAW reduces these by a factor of 2 to 4.
