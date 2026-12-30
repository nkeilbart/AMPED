# The density and its potentials

The electrons enter the Hamiltonian through their density. It determines the Hartree
potential and the exchange-correlation potential, and these change the bands, which make
the density.

## The density of the bands

With $w_{n\mathbf k}$ electrons in band $n$ at k-point $\mathbf k$ (occupation times the
weight of the k-point) and the cell volume $\Omega$,

$$n(\mathbf r) = \frac1\Omega \sum_{n\mathbf k} w_{n\mathbf k}\,|u_{n\mathbf k}(\mathbf r)|^2 .$$

The bands go to the grid a few at a time, one FFT each. The sum is kept in double
precision whatever the precision of the bands.

A product of two waves has a wave vector up to twice as long as theirs, so the density
has a cutoff energy four times that of the bands. The grid holds all of it.

Code: [`density/density.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/density/density.hpp),
[`density/density_grid.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/density/density_grid.hpp).

## The density a calculation starts from

The first density is the sum of the densities $\rho_s$ of the free atoms, which
pseudopotential files contain:

$$n(\mathbf G) = \frac1\Omega \sum_{\text{atoms}} \rho_s(|\mathbf G|)\,
e^{-i\mathbf G\cdot\boldsymbol\tau}, \qquad
\rho_s(q) = \int 4\pi r^2 \rho_s(r)\,\frac{\sin qr}{qr}\,dr .$$

The cutoff leaves small negative ripples between the atoms. They are set to zero, and the
result is scaled to the right number of electrons.

Code: [`density/atomic_density.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/density/atomic_density.hpp).

## Hartree potential

Poisson's equation is a division in reciprocal space:

$$V_\text H(\mathbf G) = \frac{4\pi\,n(\mathbf G)}{|\mathbf G|^2}, \qquad
E_\text H = \frac\Omega2 \sum_{\mathbf G\ne0} \frac{4\pi\,|n(\mathbf G)|^2}{|\mathbf G|^2} .$$

The term $\mathbf G=0$ is infinite for the electrons alone. In a neutral cell it cancels
against the same term of the ions, and it is left out of both.

Code: [`potential/hartree.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/potential/hartree.hpp).

## Exchange and correlation

For an energy per volume $f(n, \sigma)$ with $\sigma = |\nabla n|^2$,

$$E_\text{xc} = \int f\,d\mathbf r, \qquad
V_\text{xc} = \frac{\partial f}{\partial n}
 - \nabla\cdot\Big(2\,\frac{\partial f}{\partial\sigma}\,\nabla n\Big) .$$

The functionals are the local density approximation (LDA) with the correlation of Perdew
and Wang, and PBE. Only the energy is written down. The derivatives come from *dual
numbers*, which carry the derivatives of a value through every operation, so energy and
potential cannot disagree.

The gradient and the divergence are taken in reciprocal space. The functions are real and
the FFT is complex, so two components of a vector share one transform: with
$a = a_x + i a_y$,

$$(\partial_x + i\,\partial_y) f = (\nabla f)_x + i\,(\nabla f)_y, \qquad
\mathrm{Re}\,(\partial_x - i\,\partial_y)\,a = \partial_x a_x + \partial_y a_y .$$

A potential with gradients takes 6 FFTs, and scratch for 2 complex fields with their
plane-wave coefficients.

**The first parameter of PW92.** The paper prints 0.031091, a rounding of
$(1-\ln 2)/\pi^2 = 0.0310907$. The default is the printed value, as in Quantum ESPRESSO.
The variants `PBE-exact-PW92` and `LDA-exact-PW92` use the exact one.

**Names.** In a pseudopotential file, `LDA` and `PZ` mean the correlation of Perdew and
Zunger (1981). AMPED does not have it and refuses these names. The LDA with PW92 is
called `PW`.

Code: [`xc/`](https://github.com/nkeilbart/AMPED/tree/main/src/amped/xc) (needs only the
C++ standard library),
[`potential/exchange_correlation.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/potential/exchange_correlation.hpp).

## References

- P. A. M. Dirac, Proc. Cambridge Philos. Soc. 26, 376 (1930): exchange of the uniform gas.
- J. P. Perdew and Y. Wang, Phys. Rev. B 45, 13244 (1992): its correlation (PW92).
- J. P. Perdew, K. Burke and M. Ernzerhof, Phys. Rev. Lett. 77, 3865 (1996): PBE.
- J. A. White and D. M. Bird, Phys. Rev. B 50, 4954 (1994): gradient corrections on a grid.
