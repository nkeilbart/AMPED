# Working in this repository

AMPED is a GPU plane-wave DFT code with two goals of equal weight: speed and
readability. The design, the reasons behind it and the build order are in
`docs/design.md`. Read it before starting work, and update it when a decision
changes.

## Git workflow

- **Never push directly to `main`.** Every change goes on a branch and reaches
  `main` through a pull request.
- One branch and one pull request per piece of work.
- Pull requests may be stacked. They are merged from the bottom up, with merge
  commits: squashing would break the branches above.
- Never rewrite history on a pushed branch without asking first.

## Build and test

- Configure and build with the presets in `README.md`. Machine-specific paths
  live in the untracked `CMakeUserPresets.json`.
- Tests must pass on both the GPU build and the CPU build before a commit.
- The GPU build compiles the unit tests several files at a time
  (`AMPED_UNITY_TESTS`, on in the `cuda` preset), which saves most of their
  compile time. The CPU build compiles them one by one, which the static checks
  need and which shows a test file that only compiles next to another.
- Run `scripts/lint.sh --fix --changed <CPU build directory>` before a commit.
  It must report no formatting differences and no static-check findings.
  `--changed` checks only the sources that the uncommitted work can affect;
  leave it out, for the whole tree, after a change to `.clang-tidy` or to the
  compiler flags.

## Documentation

- The files in `docs/` are a site, built with Sphinx and published from `main`.
- Each pull request brings its documentation up to date: the equations it adds with
  the papers they come from in `docs/theory/`, and every comparison with another code
  in `docs/validation.md`.
- A page can link to other pages of `docs/`. Anything else, such as a source file,
  needs its full address on GitHub.
- `sphinx-build -W --keep-going docs build-docs` must pass. CI runs it.

## GPU use

- Run timing programs only on an idle GPU: the numbers are not reliable
  otherwise, and the programs use several gigabytes.

## Code style

- Short functions and concise files. The top-level flow should read as a
  sequence of named steps.
- Names say what the physics is, without abbreviations. State units.
- Internal units are Hartree atomic units (hartree, bohr). Convert only at
  input and output.
- Every source file starts with `// SPDX-License-Identifier: Apache-2.0`.
- Comments explain why, give the equation where there is one, and cite the
  original paper.
- Unit tests sit next to the code they test, as `<name>.test.cpp`. Everything
  in such a file is inside `namespace amped::<name>_test`, so that helpers in
  different test files can have the same name when the files are compiled
  together.
- Prefer C++20 concepts to opaque template tricks.
- Macros only where the language offers no alternative.

## Architecture rules

- Only `src/amped/device/` calls vendor libraries (cuBLAS, cuSOLVER, BLAS and
  so on). A timing program may, to measure one of them.
- Loops are written with `for_each`, `sum_over` and `max_over` from
  `device/parallel.hpp`, and arrays are the types of `device/types.hpp`.
- Beyond that, any code may use Kokkos where it serves well: its math
  functions, `deep_copy` at setup, `fence`, timers.
- Modules depend one way, in the order listed in `docs/design.md`.
- Every interface operates on a whole block of bands and k-points, never on one
  band or one grid point.
- Inside the hot path, variants (real or complex, single or double) are chosen
  at compile time. Run-time choices belong at the SCF level.
- Use the array types in `device/types.hpp`. Do not introduce others.

## Memory rules

- Allocate at setup only. Nothing in the SCF loop allocates an array or copies
  one.
- Temporary arrays are borrowed from the `Workspace`.
- Functions write into storage the caller provides. They do not return new
  arrays.
- `no_allocation.test.cpp` enforces this for the device layer. Extend the same
  check to each new component.

## Precision

- Precision is a template parameter. Never hard-code `float` or `double` in a
  kernel.
- The all-double path must always work. It is the reference for every
  mixed-precision result.

## Validation

- Do not call a result correct without a comparison: an analytic case, an
  internal consistency check, or another code run with the same input.
- When reporting, say what was checked and what was not.
- Do not translate code from other programs. Work from the papers, and use
  other codes only to compare results.

## Ask first

- Adding a dependency.
- Installing anything system-wide.
- Anything that rewrites history or deletes work.

## Decisions already made

These are settled. Do not reopen them without a new reason.

- C++20 with Kokkos; CUDA is the first backend, CPU the reference.
- No Python reference implementation.
- Pseudopotentials in the order norm-conserving, ultrasoft, PAW, behind one
  generalized-eigenproblem interface.
- Chebyshev filtering is the default eigensolver; the others are selectable.
- Dense linear algebra calls each backend's vendor library directly. Kokkos
  Kernels is not used.
- Exchange-correlation functionals are a standalone module that uses only the
  C++ standard library.
- Pseudopotential files are read by our own standalone module,
  `pseudopotential_reader/`, which uses only the C++ standard library.
