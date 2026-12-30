# Pseudopotentials

The potential that an electron feels from one ion has a local part and a short-ranged
nonlocal part in separable form [1, 2],

$$\hat V = V_\text{loc}(r) + \sum_{ij} |\beta_i\rangle\, D_{ij}\, \langle\beta_j|,
\qquad \beta_i(\mathbf r) = \beta_i(r)\, Y_{lm}(\hat{\mathbf r}).$$

Far from the nucleus $V_\text{loc}(r)$ approaches $-Z/r$, with $Z$ the number of valence
electrons.

## Files

AMPED reads the Unified Pseudopotential Format (UPF), version 2. The files store energies
in rydberg, which the reader converts to hartree. So far it accepts norm-conserving
pseudopotentials without spin-orbit coupling and refuses all others.

The scale of $\beta_i$ is a convention of the program that wrote the file: ONCVPSP
normalizes the projectors, `ld1.x` does not. $D_{ij}$ is scaled to match, so only the
products $\beta_i D_{ij} \beta_j$ have a meaning of their own.

## References

1. L. Kleinman and D. M. Bylander, Phys. Rev. Lett. **48**, 1425 (1982).
2. D. R. Hamann, Phys. Rev. B **88**, 085117 (2013).
