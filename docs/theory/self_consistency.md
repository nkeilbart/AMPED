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

Using the output density directly as the next input usually diverges. Every method here takes a
combination of the last inputs $n_i$ and residuals $R_i = n_{\text{out},i} - n_i$, and a step
along the residual:

$$n_\text{next} = \sum_i c_i\,n_i + 0.7\,D\Big[\sum_i c_i R_i\Big], \qquad \sum_i c_i = 1 .$$

Two settings choose the weights $c_i$ and the damping $D$. Any two can be combined.

| `MixingMethod` | Weights |
|---|---|
| `linear` | The newest iteration alone |
| `pulay` (default) | The combination of residuals with the smallest norm |
| `periodic_pulay` | Pulay's in every third iteration, linear in between (Banerjee, 2016) |
| `broyden` | Johnson's modified Broyden method, also used by Quantum ESPRESSO |

Broyden's weights solve the same equations as Pulay's with a small term added on the diagonal.
In practice the two take the same number of iterations.

Charge that moves over a long distance changes the potential most, as $4\pi/G^2$. In a long
cell with a small gap it can slosh from end to end and never settle. So the norm is the
electrostatic energy of the residual, $\|R\|^2 = \sum_{\mathbf G\ne0} |R(\mathbf G)|^2/G^2$, and
$D$ keeps only what is left of the residual once the electrons have screened it:

| `DampingMethod` | $D(\mathbf G)$ |
|---|---|
| `none` | 1 |
| `kerker` | $G^2/(G^2+k^2)$, $k = 0.8$ bohr⁻¹ unless set |
| `thomas_fermi` | The same, with $k^2 = \frac4\pi(3\pi^2\bar n)^{1/3}$ from the mean density $\bar n$ |
| `local_thomas_fermi` (default) | $k^2(\mathbf r)$ from the density at each point |

The last one suits surfaces: electrons screen inside the slab and not in the vacuum. It solves

$$\big(-\nabla^2 + k^2(\mathbf r)\big)\,v = 4\pi R, \qquad D[R] = -\frac{\nabla^2 v}{4\pi},$$

by conjugate gradients, until the residual of this equation has fallen by a factor of $10^3$.
Raczkowski, Canning and Wang, whose idea this is, also include the gradient term of von
Weizsäcker. The
[comparison](../validation.md) shows how many iterations each choice takes.

The densities are kept as plane-wave coefficients. A density is real, so half of them are
enough.

Code: [`scf/mixer.cpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/scf/mixer.cpp),
[`scf/mixing_coefficients.cpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/scf/mixing_coefficients.cpp),
[`scf/damping.cpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/scf/damping.cpp).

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
- D. D. Johnson, Phys. Rev. B 38, 12807 (1988): the modified Broyden method.
- D. Raczkowski, A. Canning and L. W. Wang, Phys. Rev. B 64, 121101 (2001): screening by the
  local density.
- A. S. Banerjee, P. Suryanarayana and J. E. Pask, Chem. Phys. Lett. 647, 31 (2016): Pulay's
  method in some of the iterations.
