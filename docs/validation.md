# Validation

What has been compared with another code, and how it came out. The approach is described
in [the design](design.md#11-validation). The other code is Quantum ESPRESSO 7.6, given
the same cell, cutoff and pseudopotential file.

| What | System | Result |
|---|---|---|
| Number of plane waves of the density and at each k-point | fcc silicon, a hexagonal cell, two skewed cells | Same counts |
| FFT grid | The same | Same, when the smallest grid is rounded up by the rule of Quantum ESPRESSO |
| Contents of pseudopotential files | 13 norm-conserving files, ten from ONCVPSP and three from `ld1.x`; four have a core density | All 112,469 numbers identical |
| Local potential of each species in reciprocal space | Silicon from ONCVPSP and iron from `ld1.x`, up to 15 hartree | Within 5e-10 Ry; values up to 0.5 Ry |
| Matrix of the nonlocal potential between all pairs of 775 plane waves | Three atoms of the same two species, a skewed cell, a general k-point | Within 4e-10 Ry; elements up to 0.5 Ry |
| Matrix of the whole Hamiltonian, with the local potential of the ions, between the same plane waves | The same | Within 6e-10 Ry in double and 3e-6 Ry in single precision; elements up to 30 Ry |
| Lowest 16 eigenvalues of that Hamiltonian, from the Chebyshev solver with 24 bands | The same; the matrix of Quantum ESPRESSO was diagonalized as a whole | Within 3e-9 Ry in double and 3e-6 Ry in single precision |
| Hartree and PBE potential on every grid point, and their energies, for the density of a finished `pw.x` run | Two silicon atoms, a skewed cell, 8 k-points | Potentials within 6e-15 Ry; energies within 1e-13 Ry |
| Sum of atomic densities in reciprocal space | The same | Within 7e-11; values up to 0.03 |
| One turn of the self-consistent loop: the potential of that density, its bands, and their density | The same | Occupied eigenvalues within 7e-10 Ry; density within 1.5e-9 of at most 0.093 electrons per bohr³ |
| Self-consistent ground state | Two silicon atoms, a skewed cell, 8 k-points, 30 Ry | One-electron, Hartree and exchange-correlation energy within 5e-9 Ry, eigenvalues within 9e-10 Ry, Ewald energy within 4e-8 Ry |
| Self-consistent ground state | 64 silicon atoms, 25 Ry, 144 bands | The same three energies within 1e-6 Ry and their sum within 3e-8 Ry, at a density converged to 1e-7; Ewald energy 2.88e-6 Ry higher, see below |

The first two are unit tests, in `src/amped/basis/plane_waves.test.cpp`. They compare
with numbers that `pw.x` printed. A unit test in `src/amped/xc/xc.test.cpp` compares the LDA and
PBE functionals with Quantum ESPRESSO at six densities, to 12 digits. To run only the tests of this kind:

```sh
build-cpu/src/amped_tests "[validation]"
```

The others cannot be repeated from this repository. They were separate programs that call
the routines of Quantum ESPRESSO.

## Known differences

- **Ewald energy:** Quantum ESPRESSO ends its two sums earlier. It drops real-space terms
  beyond erfc(4) and reciprocal-space terms beyond the density cutoff. Added up, the
  dropped terms are 2.885e-6 Ry for the 64 atoms and 3.85e-8 Ry for the two, which are the
  differences seen. AMPED sums until the terms are below rounding.
- **A cutoff exactly on a group of equivalent plane waves:** AMPED takes the whole group.
  Quantum ESPRESSO compares without a tolerance, so rounding can split it.
- **Weights of the k-points:** they sum to one in AMPED and to two in Quantum ESPRESSO,
  which counts the two spins there.
- **Gradient corrections in thin density:** Quantum ESPRESSO switches the gradient
  correction off where the density is below 1e-6 electrons per bohr³ (or its squared
  gradient below 1e-10). AMPED keeps it down to a density of 1e-10. The step disturbs the
  potential, also where the density is high. In bulk silicon no point is that thin. For one
  silicon atom in a cube of 16 bohr the exchange-correlation energy differs by 1.4e-5 Ry
  and the potential by up to 0.05 Ry. With the same step in AMPED the potentials agree
  within 2e-14 Ry, so this is the whole difference.
- **Grid sizes:** Quantum ESPRESSO allows the factors 2, 3 and 5; AMPED also allows 7, and
  prefers sizes with a fast FFT.

## Density mixing

Iterations until the density changes by less than 1e-7 per electron, from the same start, with
one solver pass each. The model cell holds two model atoms and is repeated along one axis; the
slabs have as much vacuum as material. A dash means not converged in 60
iterations, an empty field that it was not run.

| Pulay's method, damping: | none | Kerker | Thomas-Fermi | local Thomas-Fermi |
|---|---|---|---|---|
| Model cell | 14 | 16 | 18 | 15 |
| 3 cells, 25 bohr | 30 | 20 | 21 | 17 |
| 6 cells, 51 bohr | – | 21 | 22 | 21 |
| 10 cells, 85 bohr | | 52 | – | 54 |
| Slab of 2 cells | 25 | 27 | 29 | 17 |
| Slab of 4 cells | | 60 | – | 30 |
| 64 silicon atoms, cube | | 13 | 15 | 13 |
| 64 silicon atoms in a row, 82 bohr | | 24 | 26 | 25 |

Broyden's method takes the same number of iterations to within one wherever it was run with
damping, except two more for the 10 cells. Linear mixing needs damping to converge and takes 34 to 43
iterations where it does. With damping, periodic Pulay
mixing takes up to 10 more than Pulay's method. All runs
that converge give the same energy to 1e-10 hartree or better. A slab of 6 cells does not converge
with any choice: its gap is 0.0003 hartree, which needs fractional occupations.

Quantum ESPRESSO 7.6 with `conv_thr = 1e-8` takes 12, 9 and 9 iterations for the cube with its modes
`plain`, `TF` and `local-TF`, and 29, 16 and 16 for the row. The criteria differ, so the numbers
cannot be compared directly. But it also solves for the bands more accurately in each iteration:
with three solver passes AMPED takes 19 (Thomas-Fermi) and 18 (local) for the row instead of 26
and 25. The extra passes cost more time than they save.

The energy of the row is -502.5565467 Ry here and -502.5565496 Ry there, on the same FFT grid. The
difference of 2.9e-6 Ry is that of the Ewald energy, as for the cube. On the grid that AMPED chooses for speed,
288 instead of 270 points along the row, the energy is higher by 9e-5 Ry.

## Symmetry

Silicon, PBE, 25 Ry, with the k-points reduced by symmetry in both codes
(`benchmarks/silicon_kpoints.cpp`). The same FFT grid is used.

| | Operations | k-points | AMPED (Ry) | Quantum ESPRESSO 7.6 (Ry) |
|---|---|---|---|---|
| 2 atoms, 4 x 4 x 4 | 48 | 8 of 64 | -15.74870536 | -15.74870539 |
| 2 atoms, 8 x 8 x 8 | 48 | 29 of 512 | -15.76259336 | -15.76259338 |
| 8 atoms in a cube, 4 x 4 x 4 | 48 | 10 of 64 | -63.05001553 | -63.05001554 |
| The same, one atom moved by 0.2 bohr | 4 | 21 of 64 | -63.04389731 | -63.04389732 |

In each case AMPED gives the same energy to 1e-8 Ry with all k-points and no symmetry. Quantum
ESPRESSO finds the same numbers of k-points. For the cube it uses 24 of the 48 operations,
because the cell is a multiple of a smaller one.

## Mixed precision

Silicon, PBE, one k-point unless stated, the density to 1e-7 per electron. Total energies in rydberg,
with the iterations of the Davidson solver in brackets:

| | Mixed | All double | Quantum ESPRESSO 7.6 |
|---|---|---|---|
| 64 atoms, 25 Ry | -503.8961513614 (11) | -503.8961513614 (11) | -503.89615422 |
| 64 atoms displaced by up to 0.3 bohr, 25 Ry | -502.6956561805 (13) | -502.6956561805 (13) | -502.69565835 |
| 8 atoms displaced by up to 0.2 bohr, 40 Ry | -62.2458441576 (20) | -62.2458441576 (20) | -62.24584416 |
| The same, 25 Ry, 14 k-points | -62.9543584704 (11) | -62.9543584704 (11) | -62.95435850 |

The Chebyshev filter gives the same energies to 2e-10 Ry, in either precision.

The difference of 2 to 3e-6 Ry to Quantum ESPRESSO for 64 atoms is that of the Ewald energy
([known differences](#known-differences)). The parts of the energy are more sensitive than their
sum. For the first system the Hartree energy differs by 1.7e-6 Ry between mixed and double
precision, both at a density change of 1e-7. Quantum ESPRESSO with `conv_thr = 1e-12` is 1.0e-6 Ry above
the value in double precision.

The rest of this section is about the Chebyshev filter, with which the change of precision was
studied. The residual of the occupied bands levels off at 0.2 to 1.5 times $\epsilon E_\text{cut}$ in
single precision, in seven silicon cells of 8 to 64 atoms with cutoffs of 25 to 80 Ry. With only
the filter in single precision, the density settles to between 3e-8 and 2e-7 per electron. In
the 40 Ry cell above that is not enough for the default tolerance, and the last iterations are
done in double.

At low cutoffs the rounding is worse for its size: at 12 to 14 Ry the residual with the filter
in single levels off at one to two times $2\epsilon\lambda_\text{top}$, the limit at which bands
leave single precision, against 0.3 to 0.8 times at 25 Ry and above. So the loop looks for the
levelling off itself. 64 atoms at 12 Ry then take 17 iterations, against 11 in double, and give the same
energy to 1e-10 Ry.

Small cells with few empty bands take many iterations, in either precision: the 14 k-points take 29
in double and 37 in mixed precision. The filter of degree 10 improves the bands too slowly there;
with degree 20 it takes 13 and about 20. The Davidson solver does not have this problem (next
section).

## The Davidson solver

Silicon, PBE, all in double precision, the density to 1e-7 per electron. Total energies in rydberg,
iterations in brackets:

| | Davidson | Chebyshev filter, degree 10 | Quantum ESPRESSO 7.6 |
|---|---|---|---|
| 8 atoms displaced by up to 0.2 bohr, 14 k-points, 25 Ry | -62.9543584704 (11) | -62.9543584703 (29) | -62.95435850 (12) |
| The same, 80 Ry | -62.9635416914 (11) | not in 60 iterations | -62.96354163 (11) |
| 64 atoms, 25 Ry | -503.8961513614 (10) | -503.8961513614 (13) | -503.89615422 (12) |
| 64 atoms in a row, 25 Ry | -502.5564574870 (15) | -502.5564574870 (25) | -502.55646035 (30) |

The Davidson column is all in double precision. In mixed precision, the default, the iterations are
11, 12, 11 and 15 and the energies the same to 1e-10 Ry. Corrections in single precision do not limit the
bands: the 64 atoms and both cells of 8 converge to a density change of 1e-12 per electron with them.

The iterations of the three columns are not the same amount of work, and the codes stop by different
criteria. Quantum ESPRESSO ran with `conv_thr = 1e-10` for the 8 atoms and 1e-8 for the 64.
For the row it was given the FFT grid of AMPED, 36 x 36 x 288. On its own, 36 x 36 x 270, its energy is
9e-5 Ry lower, because the exchange-correlation energy depends on the grid.

In the unit tests the eigenvalues of a model Hamiltonian agree with those of the full matrix to
1e-8 hartree, with one to four corrections per iteration, also long after the bands have converged
and the corrections are only rounding. They follow a shift of all energies by 300 hartree either way.
