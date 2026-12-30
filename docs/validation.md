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

The first two are unit tests, in `src/amped/basis/plane_waves.test.cpp`. They compare
with numbers that `pw.x` printed. To run only the tests of this kind:

```sh
build-cpu/src/amped_tests "[validation]"
```

The others cannot be repeated from this repository. They were separate programs that call
the routines of Quantum ESPRESSO.

## Known differences

- **A cutoff exactly on a group of equivalent plane waves:** AMPED takes the whole group.
  Quantum ESPRESSO compares without a tolerance, so rounding can split it.
- **Weights of the k-points:** they sum to one in AMPED and to two in Quantum ESPRESSO,
  which counts the two spins there.
- **Grid sizes:** Quantum ESPRESSO allows the factors 2, 3 and 5; AMPED also allows 7, and
  prefers sizes with a fast FFT.
