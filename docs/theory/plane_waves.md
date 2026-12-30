# Plane waves

AMPED uses Hartree atomic units: energies in hartree, lengths in bohr.

## The cell

The lattice vectors $\mathbf a_i$ and the reciprocal lattice vectors $\mathbf b_j$
satisfy

$$\mathbf a_i \cdot \mathbf b_j = 2\pi\,\delta_{ij}.$$

Code: [`basis/cell.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/basis/cell.hpp).

## The basis

At k-point $\mathbf k$ a wave function is expanded as

$$\psi(\mathbf r) = \sum_{\mathbf G} c(\mathbf G)\, e^{i(\mathbf k + \mathbf G)\cdot\mathbf r},
\qquad \tfrac12 |\mathbf k + \mathbf G|^2 \le E_\text{cut},$$

where $\mathbf G = m_1 \mathbf b_1 + m_2 \mathbf b_2 + m_3 \mathbf b_3$ with integer
$m_i$. The set of $\mathbf G$ differs from one k-point to the next.

Plane waves related by symmetry have the same kinetic energy, but only up to rounding.
When the cutoff falls exactly on such a group, a plain comparison would take some and
leave others. The cutoff therefore has a relative tolerance of $10^{-10}$.

Code: [`basis/plane_waves.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/basis/plane_waves.hpp),
[`basis/cutoff.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/basis/cutoff.hpp).

## k-points

Along each reciprocal lattice vector a uniform grid with $N$ divisions has the
coordinates

$$f = \frac{n + s/2}{N}, \qquad n = 0, \dots, N - 1,$$

brought into $(-\tfrac12, \tfrac12]$. With shift $s = 0$ it contains the $\Gamma$ point,
with $s = 1$ it is moved by half a step. The grid of Monkhorst and Pack [1] is $s = 0$
for odd $N$ and $s = 1$ for even $N$. The weights sum to one.

Code: [`basis/kpoints.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/basis/kpoints.hpp).

## The FFT grid

The density holds products of two wave functions, so its wave vectors are up to twice as
long and its cutoff is $4 E_\text{cut}$. The grid must hold every $\mathbf G$ within that
cutoff: $2 m_i^\text{max} + 1$ points along axis $i$, where $m_i^\text{max}$ is the
largest index that occurs.

A slightly larger grid can have a faster FFT. By default AMPED looks up to a quarter
above the smallest suitable size along each axis and takes the grid with the lowest
estimated time; see [which grid sizes are fast](../performance.md#which-grid-sizes-are-fast).

Code: [`basis/fft_grid.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/basis/fft_grid.hpp).

## References

1. H. J. Monkhorst and J. D. Pack, Phys. Rev. B **13**, 5188 (1976).
