# The eigensolver

The bands are the eigenvectors of the Hamiltonian with the lowest eigenvalues,

$$H\psi_n = \varepsilon_n\psi_n.$$

A calculation has thousands of plane waves and needs a few hundred bands, so $H$ is never
stored or diagonalized as a whole. AMPED improves all bands together, in one of two ways:

- [**Block Davidson**](#block-davidson) (the default) applies $H$ a few times and does more with each
  result.
- **Chebyshev-filtered subspace iteration** applies $H$ many times and does little else. It
  takes less memory.

`BandSolverOptions::method` selects one. [Davidson is faster](#chebyshev-or-davidson) or as fast
in every system compared.

Code: [`eigensolver/make_band_solver.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/eigensolver/make_band_solver.hpp).

(block-davidson)=
## Block Davidson

A [filter](#chebyshev-filtered-subspace-iteration) of fixed degree gains less the wider the spectrum is, so a calculation with a high
cutoff needs more iterations. Davidson's method (1975) avoids that by dividing out the large
kinetic energies. One iteration starts from the bands $\psi_n$ and repeats, three times by
default:

1. Take the best approximate eigenvectors so far and their residuals
   $R_n = H\psi_n - \varepsilon_n\psi_n$.
2. Turn the residuals into corrections $W_n = K_n R_n$, where $K_n$ is a rough inverse of
   $H - \varepsilon_n$.
3. Add the corrections to the space and find the best eigenvectors within all of it.

Far above the energy of a band, $H$ is nearly the kinetic energy $T = |\mathbf k+\mathbf G|^2/2$,
and the inverse is easy. Near it, the residual is best left alone. The preconditioner of Teter,
Payne and Allan (1989) goes smoothly from one to the other:

$$K = \frac{p}{p + 16x^4}, \qquad p = 27 + 18x + 12x^2 + 8x^3, \qquad
x = \frac{T}{\tfrac32 T_n},$$

with $T_n$ the kinetic energy of band $n$ at the start of the iteration. The factor 3/2 is the one
VASP uses, there with the kinetic energy of the residual.

The vectors of the space, $V$, are not orthonormal. The best eigenvectors within it are $Vc$ with

$$V^HHV\,c = \varepsilon\,V^HV\,c,$$

a small eigenproblem of up to four times the number of bands. $V^HV = R^HR$ turns it into an
ordinary one. Only small matrices are orthonormalized, never the vectors themselves.

Corrections can be linearly dependent up to rounding. To keep the factorization stable their norms are
taken to be slightly larger, by $1000\epsilon$ in the precision of the corrections, and what is added gets an energy at the top of the
spectrum. Otherwise a combination that cancels would appear as a false eigenvector at energy zero.

With $m$ corrections an iteration applies $H$ $m+1$ times and borrows $2m+1$ blocks of scratch of
the size of all bands, or $m+2$ with corrections in single precision. The filter applies it about
eleven times and borrows two.

### Bands that have converged

Some bands converge sooner than others. Each time new residuals are known, the bands that are good
enough leave the iteration, and only the others get further corrections. The small
eigenproblem gets smaller, and there are fewer products and applications of $H$. The finished bands still take part in
it, so they stay orthogonal to the others and can still improve a little.

Good enough depends on the density, which is not exact before self-consistency. Its error
is about its change in the last iteration, $\Delta n$ per electron. An occupied band is finished
when its residual is below $0.05\,\Delta n$ hartree. A residual $r$ changes the density by about $r$
divided by the distance in energy to the empty bands, so this suits gaps of 0.05 hartree and more.
It has not been tested with smaller ones, or with metals. An empty band does not enter the density and gets
one correction per iteration, so that it does not fall behind. While $\Delta n$ is above $10^{-5}$, all
bands get all corrections.

Each k-point has its own finished bands. The unfinished ones are kept side by side at the front of a
block, and the block is as wide as the k-point with the most of them needs.

Code: [`eigensolver/band_selection.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/eigensolver/band_selection.hpp).

### Corrections in single precision

Corrections are small compared with the bands, and so is their rounding error. Single precision
loses digits of the correction and not of the band, if the bands enter in the right way. An
iteration starts by making them orthonormal eigenvectors $\psi$ within the space they span, with
energies $\varepsilon$ and residuals $R$, in double precision. The small eigenproblem needs the
elements between them and the corrections $W$. It gets them as

$$\psi^H H W = R^H W + \varepsilon\,\psi^H W .$$

What makes the bands change is $\psi^H(H-\varepsilon)W = R^HW$. It vanishes along with the residual,
and its rounding error does so too. Had $(H\psi)^HW$ been computed in single precision, an error of
$10^{-7}$ would remain however small the residual.

In double precision remain one application of $H$, the small eigenproblem and the sum of the old bands
and the corrections. The bands converge as far as with everything in double precision, in as many
iterations.

Until they have converged, the bands are slightly less orthonormal than in double precision. The
deviation grows with the square of the corrections: in a cell of 8 silicon atoms it was 1e-5 in the first
iteration, 2e-8 in the fourth and 5e-13 at convergence.

The residual reported is that of each band before its last correction, since the final one would need more
products of whole blocks.

Code: [`eigensolver/davidson_solver.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/eigensolver/davidson_solver.hpp),
[`eigensolver/correction_space.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/eigensolver/correction_space.hpp),
[`eigensolver/subspace_problem.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/eigensolver/subspace_problem.hpp).

## Chebyshev-filtered subspace iteration

This is the method of Zhou, Saad, Tiago and Chelikowsky (2006). One iteration has three steps:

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

$$\lambda_\text{top} \lesssim b + 0.05\,|b|, \qquad b = \theta + \beta_m |y_m|,$$

where $\beta_m$ is the norm of what the last step left over and $y_m$ the last component of the
eigenvector that belongs to $\theta$. The sum alone was up to 3.4 % too low in tests with random
starting vectors, hence the margin.

In the self-consistent loop only the local potential $V$ changes. No eigenvalue then moves by more
than the largest change of $V$ at any point (Weyl's inequality), so the old bound plus that change is
a bound again. The Lanczos steps are repeated only when the change exceeds 1 % of the bound.

Code: [`eigensolver/spectrum_bound.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/eigensolver/spectrum_bound.hpp).

## Orthonormalization and Rayleigh-Ritz

With the Cholesky factor $R$ of the overlap matrix, $\psi^H\psi = R^H R$, the bands
$\psi R^{-1}$ are orthonormal. The small matrix $\psi^H H\psi = Q\varepsilon Q^H$ then gives
the eigenvalues $\varepsilon$ and the improved bands $\psi Q$.

The solver reports the root-mean-square of $\lVert H\psi_n - \varepsilon_n\psi_n\rVert$ over
all bands. It is zero for exact eigenvectors.

Code: [`eigensolver/subspace.hpp`](https://github.com/nkeilbart/AMPED/blob/main/src/amped/eigensolver/subspace.hpp).

## References

- E. R. Davidson, J. Comput. Phys. 17, 87 (1975).
- M. P. Teter, M. C. Payne and D. C. Allan, Phys. Rev. B 40, 12255 (1989).
- Y. Zhou, Y. Saad, M. L. Tiago and J. R. Chelikowsky, J. Comput. Phys. 219, 172 (2006).
- Y. Zhou and R.-C. Li, Linear Algebra Appl. 435, 480 (2011): bounds from Lanczos steps.
