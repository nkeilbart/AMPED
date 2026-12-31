# Pseudopotentials

The potential that an electron feels from one ion has a local part and a short-ranged
nonlocal part in separable form [1, 2],

$$\hat V = V_\text{loc}(r) + \sum_{ij} \sum_m
|\beta_i Y_{l_i m}\rangle\, D_{ij}\, \langle\beta_j Y_{l_j m}|.$$

Here $i$ and $j$ count the radial functions $\beta_i(r)$ of the file, each with its
angular momentum $l_i$. A radial function stands for $2 l_i + 1$ projectors, one for each
spherical harmonic $Y_{l_i m}$. $D_{ij}$ is zero unless $l_i = l_j$. Far from the nucleus
$V_\text{loc}(r)$ approaches $-Z/r$, with $Z$ the number of valence electrons.

## Files

AMPED reads the Unified Pseudopotential Format (UPF), version 2. So far it accepts
norm-conserving pseudopotentials without spin-orbit coupling and refuses all others.

- The files hold $r \beta_i(r)$, not $\beta_i(r)$, and AMPED keeps it that way.
- Energies in the files are in rydberg. The reader converts $V_\text{loc}$ and $D_{ij}$
  to hartree and leaves the projectors as they are.
- The scale of $\beta_i$ is a convention of the program that wrote the file: ONCVPSP
  normalizes the projectors, `ld1.x` does not. Only the products
  $\beta_i D_{ij} \beta_j$ can be compared between files.

Code: [`pseudopotential_reader/pseudopotential.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/pseudopotential_reader/pseudopotential.hpp),
[`pseudopotential_reader/upf.cpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/pseudopotential_reader/upf.cpp).

## References

1. L. Kleinman and D. M. Bylander, Phys. Rev. Lett. **48**, 1425 (1982).
2. D. R. Hamann, Phys. Rev. B **88**, 085117 (2013).
