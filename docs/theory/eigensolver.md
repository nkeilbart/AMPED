# The eigensolver

The bands are the eigenvectors of the Hamiltonian with the lowest eigenvalues,

$$H\psi_n = \varepsilon_n\psi_n.$$

A calculation has thousands of plane waves and needs a few hundred bands, so $H$ is never
stored or diagonalized as a whole. AMPED improves all bands together by Chebyshev-filtered
subspace iteration (Zhou, Saad, Tiago and Chelikowsky, 2006). One iteration has three steps:

1. **Filter** the bands with a polynomial of $H$ that damps the unwanted, higher states.
2. **Orthonormalize** them.
3. **Rayleigh-Ritz:** find the best eigenvectors within the space that the bands span.

Nearly all the time goes into applying $H$ to a whole block of bands, which suits a GPU.

## The filter

A polynomial $p(H)$ multiplies the part of a band along an eigenvector by
$p(\varepsilon)$. The Chebyshev polynomial stays between $-1$ and $1$ on one interval and
grows faster than any other of its degree outside. That interval, with centre $c$ and
half-width $e$, is laid over the unwanted part of the spectrum. The filtered block follows
from a recurrence:

$$Y_1 = \frac{\sigma_1}{e}(H-c)X, \qquad
Y_{i+1} = \frac{2\sigma_{i+1}}{e}(H-c)Y_i - \sigma_i\sigma_{i+1}Y_{i-1}.$$

The factors $\sigma_i$ keep the numbers near one. A filter of degree $m$ applies $H$ $m$
times and needs no inner products.

A filter can be too strong. All bands then turn so close to the lowest state that rounding hides
what is left between them, and the orthonormalization fails. The polynomial at the lowest
eigenvalue, where 1 is its size on the damped interval, may be at most $1/\sqrt\epsilon$: 3e3 in
single precision and 7e7 in double. The solver lowers the degree where needed. Silicon at
25 Ry with degree 10 is far from this, at 15 to 40.

The interval starts at the highest eigenvalue of the block. The highest bands sit at its
edge and converge slowly, so a calculation needs a few more bands than it uses.

Code: [`eigensolver/chebyshev_filter.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/eigensolver/chebyshev_filter.hpp),
[`eigensolver/chebyshev_solver.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/eigensolver/chebyshev_solver.hpp).

## The top of the spectrum

The interval has to reach above the highest eigenvalue. If it does not, the filter
amplifies the highest states and the iteration diverges. A few Lanczos steps on a single
band give a bound (Zhou and Li, 2011). They build a small tridiagonal matrix. Its largest
eigenvalue $\theta$ approaches the top from below, and

$$\lambda_\text{top} \lesssim 1.05\,(\theta + \beta_m |y_m|),$$

where $\beta_m$ is the norm of what the last step left over and $y_m$ the last component of the
eigenvector that belongs to $\theta$. The sum alone was up to 3.4 % too low in tests with random
starting vectors, hence the margin.

Code: [`eigensolver/spectrum_bound.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/eigensolver/spectrum_bound.hpp).

## Orthonormalization and Rayleigh-Ritz

With the Cholesky factor $R$ of the overlap matrix, $\psi^H\psi = R^H R$, the bands
$\psi R^{-1}$ are orthonormal. The small matrix $\psi^H H\psi = Q\varepsilon Q^H$ then gives
the eigenvalues $\varepsilon$ and the improved bands $\psi Q$.

The solver reports the root-mean-square of $\lVert H\psi_n - \varepsilon_n\psi_n\rVert$ over
all bands. It is zero for exact eigenvectors.

Code: [`eigensolver/subspace.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/eigensolver/subspace.hpp).

## References

- Y. Zhou, Y. Saad, M. L. Tiago and J. R. Chelikowsky, J. Comput. Phys. 219, 172 (2006).
- Y. Zhou and R.-C. Li, Linear Algebra Appl. 435, 480 (2011): bounds from Lanczos steps.
