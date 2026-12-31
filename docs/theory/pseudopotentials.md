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

## The local potential on the grid

The potential of all ions has the Fourier coefficients

$$V(\mathbf G) = \frac1\Omega \sum_a v_{s(a)}(|\mathbf G|)\, e^{-i\mathbf G\cdot\boldsymbol\tau_a},$$

with $\Omega$ the volume of the cell, $\boldsymbol\tau_a$ the position of atom $a$ and
$v_s$ the form factor of its species. The tail $-Z/r$ cannot be integrated on a radial
mesh. The potential $-Z\,\mathrm{erf}(r)/r$ of a Gaussian charge is taken out and its known
transform added back:

$$v_s(q) = 4\pi\left[\int \bigl(r V_\text{loc}(r) + Z\,\mathrm{erf}(r)\bigr)
\frac{\sin qr}{q}\,dr - \frac{Z}{q^2}\,e^{-q^2/4}\right].$$

At $q = 0$ the divergent $-4\pi Z/q^2$ is left out. In a neutral cell it cancels against
the electron-electron and ion-ion energies.

Code: [`pseudopotential/local_potential.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/pseudopotential/local_potential.hpp).

## The projectors on plane waves

For the projector with radial function $\beta_i$ and harmonic $Y_{lm}$ on atom $a$,

$$\langle\mathbf k+\mathbf G|\beta_i Y_{lm}\rangle = \frac{4\pi}{\sqrt\Omega}\,(-i)^l\,
Y_{lm}(\mathbf k+\mathbf G)\, \beta_i(|\mathbf k+\mathbf G|)\,
e^{-i(\mathbf k+\mathbf G)\cdot\boldsymbol\tau_a},
\qquad \beta_i(q) = \int r^2 \beta_i(r)\, j_l(qr)\,dr.$$

$Y_{lm}$ are real spherical harmonics up to $l = 3$, and $j_l$ is a spherical Bessel
function.

Code: [`pseudopotential/projectors.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/pseudopotential/projectors.hpp),
[`pseudopotential/spherical_harmonics.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/pseudopotential/spherical_harmonics.hpp).

## Radial integrals

The integrals use Simpson's rule. They depend only on $q$, so each is tabulated once on a
fine mesh and interpolated with cubic polynomials. Two of them end early, at the same
points as in Quantum ESPRESSO, because files hold rounding errors beyond:

- the projectors where the file says that the last one ends,
- the local potential without its tail at 10 bohr.

Code: [`pseudopotential/radial.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/pseudopotential/radial.hpp).

## References

1. L. Kleinman and D. M. Bylander, Phys. Rev. Lett. **48**, 1425 (1982).
2. D. R. Hamann, Phys. Rev. B **88**, 085117 (2013).
