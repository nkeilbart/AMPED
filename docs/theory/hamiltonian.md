# The Hamiltonian

Every eigensolver is built on one operation: the Hamiltonian applied to all bands at
all k-points,

$$H\psi = T\psi + V\psi + V_\text{nl}\psi.$$

## Kinetic energy and local potential

The kinetic energy is diagonal in the plane waves, the local potential on the real-space
grid. With $\psi(\mathbf r) = e^{i\mathbf k\cdot\mathbf r}\,u(\mathbf r)$ and
$u(\mathbf r) = \sum_{\mathbf G} c(\mathbf G)\,e^{i\mathbf G\cdot\mathbf r}$,

$$(T\psi)(\mathbf G) = \tfrac12|\mathbf k+\mathbf G|^2\, c(\mathbf G), \qquad
(V\psi)(\mathbf G) = \frac1N\sum_{\mathbf r} V(\mathbf r)\,u(\mathbf r)\,
e^{-i\mathbf G\cdot\mathbf r},$$

with $N$ the number of grid points. $V\psi$ costs two FFTs per band. The bands go to the
grid a few at a time, which needs less memory and is faster, because the data stay in the
cache of the GPU ([measurements](../performance.md)).

Code: [`hamiltonian/local_term.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/hamiltonian/local_term.hpp).

## Nonlocal potential

With the projectors $\beta_p$ of all atoms and their couplings $D_{pq}$,

$$V_\text{nl}\psi = \sum_{pq} |\beta_p\rangle\, D_{pq}\, \langle\beta_q|\psi\rangle.$$

This is a product of large matrices, a sum of a few terms for $D$, and a second product.
$D$ couples only projectors on the same atom with the same angular momentum.

The projectors are the largest array: 16 bytes in double precision for each projector and
plane wave. The Hamiltonian in double precision uses the array of the pseudopotentials
and does not copy it. In single precision it holds a second one of half the size.

Code: [`hamiltonian/nonlocal_term.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/hamiltonian/nonlocal_term.hpp),
[`hamiltonian/hamiltonian.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/hamiltonian/hamiltonian.hpp).

## References

- L. Kleinman and D. M. Bylander, Phys. Rev. Lett. 48, 1425 (1982): the separable form.
- D. R. Hamann, Phys. Rev. B 88, 085117 (2013): several projectors per angular momentum.
