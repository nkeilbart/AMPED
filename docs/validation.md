# Validation

What has been compared with another code, and how it came out. The approach is described
in [the design](design.md#11-validation). The other code is Quantum ESPRESSO 7.6, given
the same cell, cutoff and pseudopotential file.

| What | System | Result |
|---|---|---|
| Plane waves of the density and of each k-point | fcc silicon, a hexagonal cell, two skewed cells | Same numbers |
| FFT grid | The same | Same, when the smallest grid is rounded up by the rule of Quantum ESPRESSO |
| Contents of pseudopotential files | 13 norm-conserving files, ten from ONCVPSP and three from `ld1.x` | All 112,469 numbers identical |

The first two are unit tests, in `basis/plane_waves.test.cpp`. The third was a separate
program that calls the reader of Quantum ESPRESSO.

## Known differences

- **A cutoff exactly on a group of equivalent plane waves:** AMPED takes the whole group.
  Quantum ESPRESSO compares without a tolerance, so rounding can split it.
- **Grid sizes:** Quantum ESPRESSO allows the factors 2, 3 and 5; AMPED also allows 7, and
  prefers sizes with a fast FFT.
