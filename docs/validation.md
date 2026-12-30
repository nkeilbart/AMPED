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
