# Self-consistency and the total energy

The potential depends on the density of the electrons, and the density on the bands in
that potential. The ground state is the density that reproduces itself. It is found by
iterating:

1. improve the bands in the potential of the input density, with one pass of the
   [eigensolver](eigensolver.md),
2. compute the [density](density.md) of the bands, the output density,
3. compute the total energy,
4. mix input and output into the next input density, and build its potential,

until input and output agree. The bands are not converged in each step. They improve
together with the density.

The loop ends when $\int |n_\text{out} - n_\text{in}|\,d\mathbf r$ per electron is below a
tolerance: by default 1e-7 with bands in double precision and 1e-5 in single, where rounding
keeps the density from settling much further.

Code: [`scf/ground_state.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/scf/ground_state.hpp).

## Total energy

$$E = \underbrace{\sum_{n\mathbf k} w_{n\mathbf k}\,\varepsilon_{n\mathbf k}
 - \int (V_\text{in} - V_\text{ion})\,n_\text{out}\,d\mathbf r}_\text{one-electron}
 + E_\text H[n_\text{out}] + E_\text{xc}[n_\text{out}] + E_\text{Ewald} .$$

The eigenvalues $\varepsilon$ contain the Hartree and exchange-correlation potentials of the
input density. The integral takes these out, and the energies of the output density take
their place. The result is the energy of the current bands, so it approaches the ground
state from above.

These four parts are the ones Quantum ESPRESSO prints.

## Energy of the ions

The ions are point charges $Z_i$, repeated periodically, in a uniform background that makes
the cell neutral. Ewald's method splits the sum into one that converges quickly in real space
and one that does so in reciprocal space:

$$E_\text{Ewald} = \frac12\sum_{ij\mathbf R}{}' Z_i Z_j\,\frac{\operatorname{erfc}(\eta d)}{d}
 + \frac{2\pi}\Omega\sum_{\mathbf G\ne0}\frac{e^{-G^2/4\eta^2}}{G^2}
   \Big|\sum_i Z_i e^{i\mathbf G\cdot\boldsymbol\tau_i}\Big|^2
 - \frac{\eta}{\sqrt\pi}\sum_i Z_i^2 - \frac{\pi}{2\Omega\eta^2}\Big(\sum_i Z_i\Big)^2,$$

with $d = |\boldsymbol\tau_i - \boldsymbol\tau_j + \mathbf R|$. The result does not depend on
$\eta$. Both sums run until the dropped terms are below the rounding of double precision. Positions
may lie outside the cell: the nearest periodic image is used.

Code: [`energy/ewald.cpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/energy/ewald.cpp).

## Mixing

Using the output density directly as the next input usually diverges. Pulay's method keeps
the last inputs $n_i$ and residuals $R_i = n_{\text{out},i} - n_i$, eight of each. It looks
for the combination of residuals with the smallest norm,

$$\min_c \Big\|\sum_i c_i R_i\Big\|^2 \quad\text{with}\quad \sum_i c_i = 1, \qquad
n_\text{next} = \sum_i c_i\,(n_i + P R_i) .$$

Charge that moves over a long distance changes the potential most, as $4\pi/G^2$. In a long
cell with a small gap it can slosh from end to end and never settle. Two things prevent it:

$$\|R\|^2 = \sum_{\mathbf G\ne0} \frac{|R(\mathbf G)|^2}{G^2}, \qquad
P(\mathbf G) = 0.7\,\frac{G^2}{G^2 + q^2}, \quad q = 0.8\ \text{bohr}^{-1}.$$

The norm is the electrostatic energy of the residual, so long wavelengths count more. The
step $P$ is shorter for them, as proposed by Kerker. In a test cell of 25 bohr with a gap of
0.2 eV the loop does not converge in 60 iterations without the two, and takes 20 with them.

The densities are kept as plane-wave coefficients. A density is real, so half of them are
enough.

Code: [`scf/mixer.cpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/scf/mixer.cpp).

## Occupations

The lowest bands hold two electrons each and the others none. This is right for systems
with a gap. Metals need fractional occupations, which are not there yet. Ask for a few more
bands than are occupied: without them the loop may not converge. The highest empty bands are
not converged at the end.

## References

- P. P. Ewald, Ann. Phys. 369, 253 (1921).
- P. Pulay, Chem. Phys. Lett. 73, 393 (1980).
- G. P. Kerker, Phys. Rev. B 23, 3082 (1981): the shorter step at long wavelengths.
- G. Kresse and J. Furthmüller, Phys. Rev. B 54, 11169 (1996): Pulay's method for densities.
