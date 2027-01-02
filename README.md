# AMPED

**A**ccelerated **M**ixed-**P**recision **E**lectronic-structure **D**FT.

A plane-wave density functional theory code for periodic systems, written in C++
on Kokkos and designed for GPUs. It has two goals of equal weight:

1. **Speed.** Batched GPU kernels, mixed precision, and algorithms chosen for the
   hardware.
2. **Readability.** Short functions, concise files, and comments that cite the
   original papers, so that someone new can follow the flow of the code.

## Status

Under construction. It computes the ground state of systems with a gap, from C++: there is
no input file or program yet. There so far:

- the device layer: arrays, parallel loops, batched FFTs, dense linear algebra, scratch
  memory,
- the plane-wave basis,
- norm-conserving pseudopotentials: the file reader, the local potential and the
  projectors,
- the Hamiltonian, applied to all bands at all k-points,
- two eigensolvers to choose from: block Davidson (the default) and a Chebyshev filter,
- the density, and the Hartree and exchange-correlation potentials (LDA and PBE),
- the self-consistent loop with the total energy, in single precision as far as rounding
  allows and then in double,
- symmetry: the operations of the crystal, and fewer k-points because of them.

The design and the build order are in [docs/design.md](docs/design.md), timings in
[docs/performance.md](docs/performance.md).

## Building

With the CUDA toolkit (13.0 Update 2 or newer), or for the CPU with BLAS, LAPACK and
FFTW:

```sh
cmake --preset cuda            # or cpu
cmake --build build-cuda
ctest --preset cuda
```

[docs/building.md](docs/building.md) has the requirements and the options.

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
| `src/amped/density/` | The density of the bands, the starting density, and the grid they live on |
| `src/amped/eigensolver/` | The eigensolvers: Chebyshev-filtered subspace iteration and block Davidson |
| `src/amped/energy/` | The parts of the total energy, and the Ewald energy of the ions |
| `src/amped/hamiltonian/` | The Hamiltonian applied to a block of bands |
| `src/amped/potential/` | The Hartree and exchange-correlation potentials on the grid |
| `src/amped/pseudopotential/` | The local potential on the grid and the projectors on plane waves |
| `src/amped/pseudopotential_reader/` | Reader for pseudopotential files (UPF); needs only the C++ standard library |
| `src/amped/symmetry/` | Symmetry operations, irreducible k-points and the symmetrized density |
| `src/amped/scf/` | The self-consistent loop, density mixing, occupations and the change of precision |
| `src/amped/xc/` | Exchange-correlation functionals; needs only the C++ standard library |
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
