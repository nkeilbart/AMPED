// SPDX-License-Identifier: Apache-2.0
//
// Chebyshev-filtered subspace iteration: the default eigensolver.
//
// Zhou, Saad, Tiago and Chelikowsky, J. Comput. Phys. 219, 172 (2006). The
// lowest eigenvectors of H are found by repeating three steps on a block of
// bands:
//     1. filter          psi <- p(H) psi, damping the unwanted, higher states
//                        (chebyshev_filter.hpp)
//     2. orthonormalize  the filtered bands (subspace.hpp)
//     3. Rayleigh-Ritz   the best eigenvectors and eigenvalues within the
//                        space the bands span (subspace.hpp)
// Nearly all the time goes into applying H, a whole block at a time, and into
// a few large matrix products, which is what a GPU does best.
//
// The filter damps the interval from the highest eigenvalue of the block, as
// found by the previous Rayleigh-Ritz step, to the top of the spectrum. The
// highest bands of the block therefore sit at the edge of that interval and
// converge slowly: ask for a few more bands than are needed.
//
// One interval is used for all k-points.
#pragma once

#include "amped/eigensolver/chebyshev_filter.hpp"
#include "amped/eigensolver/spectrum_bound.hpp"
#include "amped/eigensolver/subspace.hpp"

#include <cmath>
#include <concepts>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>

namespace amped {

struct ChebyshevOptions {
    /// Degree of the filter polynomial: applications of H per band and iteration.
    /// The solver uses a lower one where this would be too strong (see iterate()).
    int degree = 10;

    /// Lanczos steps for the upper bound of the spectrum. A handful suffices,
    /// since the bound only has to be safe, not sharp.
    int lanczos_steps = 6;

    /// From this many bands on, bands are orthonormalized by a matrix product
    /// instead of a triangular solve, provided products are emulated in double
    /// precision. Below, and in every other case, the solve is faster.
    int product_orthonormalization_from = 128;
};

namespace detail {

/// The smallest and the largest value of a batch of eigenvalues.
template <RealScalar Real>
std::pair<double, double> range_of(const VectorBatch<Real>& eigenvalues) {
    const auto extent = extents(eigenvalues.extent(0), eigenvalues.extent(1));
    const auto largest = max_over<double>(
        "largest_eigenvalue", extent, AMPED_KERNEL(int band, int k, double& current) {
            current = Kokkos::max(current, static_cast<double>(eigenvalues(band, k)));
        });
    const double smallest = -max_over<double>(
        "smallest_eigenvalue", extent, AMPED_KERNEL(int band, int k, double& current) {
            current = Kokkos::max(current, -static_cast<double>(eigenvalues(band, k)));
        });
    return {smallest, largest};
}

}  // namespace detail

template <RealScalar Real>
class ChebyshevSolver {
public:
    using Block = CoefficientBlock<Complex<Real>>;
    using Eigenvalues = VectorBatch<Real>;

    /// Replaces psi by p(H) psi, as chebyshev_filter does for an interval and a degree.
    using Filter = std::function<void(const FilterInterval&, int, Block&)>;

    /// The bands must have the shape of the coefficient blocks of the workspace.
    /// The Hamiltonian, workspace and linear algebra must outlive the solver.
    /// The linear algebra must have been built for as many matrices per call
    /// as there are k-points. `precision` is how matrix products are done.
    ChebyshevSolver(const Hamiltonian<Real>& hamiltonian, Workspace<Real>& workspace,
                    LinearAlgebra& linear_algebra, const ChebyshevOptions& options = {},
                    ProductPrecision precision = ProductPrecision::native)
        : hamiltonian_(hamiltonian),
          workspace_(workspace),
          linear_algebra_(linear_algebra),
          options_(options),
          precision_(precision) {}

    /// Makes the residuals that prepare() and iterate() return count each band with its weight,
    /// indexed (band, k-point), for example the electrons it holds. Until then all count alike.
    void weigh_residual(const VectorBatch<double>& weights) { residual_weights_ = weights; }

    /// Turns any linearly independent starting bands into orthonormal ones
    /// with eigenvalues, as iterate() needs them. Returns the residual, as
    /// iterate() does. Padding entries need not be zero; they are set to zero here.
    double prepare(Block& psi, const Eigenvalues& eigenvalues) {
        require_usable(psi);
        clear_padding(hamiltonian_.basis(), psi);
        // The solve, because nothing is known about the norms of the starting bands.
        orthonormalize(linear_algebra_, workspace_, OrthonormalizeBy::triangular_solve, precision_,
                       psi);
        return rayleigh_ritz(hamiltonian_, linear_algebra_, workspace_, precision_, psi,
                             eigenvalues, residual_weights_);
    }

    /// One iteration: filter, orthonormalize, Rayleigh-Ritz.
    ///
    /// `psi` must be orthonormal and `eigenvalues`, indexed (band, k-point),
    /// must hold its eigenvalues, as left by prepare() or the previous
    /// iterate(). Both are improved in place; the handle `psi` may afterwards
    /// refer to different memory (see Lease::exchange).
    ///
    /// The stronger the filter, the more all bands turn toward the lowest state. A Cholesky
    /// factorization can only separate them if the square of the amplification times the
    /// rounding error is below one, so the degree is lowered where it would not be.
    ///
    /// `filter`, if given, is used in place of chebyshev_filter, for example to work in
    /// another precision.
    ///
    /// Returns the residual in hartree (see rayleigh_ritz).
    double iterate(Block& psi, const Eigenvalues& eigenvalues, const Filter& filter = {}) {
        require_usable(psi);
        if (!upper_bound_known_) refresh_upper_bound();
        const auto [smallest, largest] = detail::range_of(eigenvalues);
        const FilterInterval interval{
            .damped_from = largest, .damped_to = upper_bound_, .lowest = smallest};
        if (!(smallest < largest)) {
            throw std::runtime_error("ChebyshevSolver: needs at least two distinct eigenvalues");
        }
        const double strongest = 1 / std::sqrt(std::numeric_limits<Real>::epsilon());
        const int degree = degree_within(interval, options_.degree, strongest);
        if (filter) {
            filter(interval, degree, psi);
        } else {
            chebyshev_filter(hamiltonian_, interval, degree, workspace_, psi);
        }
        const double norm_spread = filter_amplification(interval, degree);
        orthonormalize(linear_algebra_, workspace_, method_for(psi, norm_spread), precision_, psi);
        return rayleigh_ritz(hamiltonian_, linear_algebra_, workspace_, precision_, psi,
                             eigenvalues, residual_weights_);
    }

    /// Recomputes the upper bound of the spectrum. Call it whenever the
    /// potential of the Hamiltonian has changed; the first iterate() calls it
    /// by itself.
    void refresh_upper_bound() {
        upper_bound_ = spectrum_upper_bound(hamiltonian_, options_.lanczos_steps, workspace_);
        upper_bound_known_ = true;
    }

    /// The upper bound of the spectrum in use, in hartree.
    [[nodiscard]] double upper_bound() const { return upper_bound_; }

private:
    /// Throws if `psi` cannot be worked on. Its memory is traded with scratch, so another
    /// handle to it, or an array it is a part of, would be left with scratch.
    static void require_usable(const Block& psi) {
        if (psi.extent(1) < 2) {
            throw std::invalid_argument("ChebyshevSolver: needs at least two bands");
        }
        if (psi.use_count() > 1) {
            throw std::invalid_argument(
                "ChebyshevSolver: psi must be the only handle to its bands");
        }
    }

    /// How to orthonormalize bands whose norms differ by up to `norm_spread`.
    [[nodiscard]] OrthonormalizeBy method_for(const Block& psi, double norm_spread) const {
        const bool product_is_faster =
            std::same_as<Real, double> && precision_ == ProductPrecision::emulated &&
            linear_algebra_.can_emulate() &&
            std::cmp_greater_equal(psi.extent(1), options_.product_orthonormalization_from);
        // An emulated product loses accuracy with the spread (see ProductPrecision). At 1e3
        // the error is still about 1e-14.
        const bool product_is_accurate = norm_spread < 1e3;
        return product_is_faster && product_is_accurate ? OrthonormalizeBy::product
                                                        : OrthonormalizeBy::triangular_solve;
    }

    const Hamiltonian<Real>& hamiltonian_;
    Workspace<Real>& workspace_;
    LinearAlgebra& linear_algebra_;
    ChebyshevOptions options_;
    ProductPrecision precision_;
    VectorBatch<double> residual_weights_;
    double upper_bound_ = 0;
    bool upper_bound_known_ = false;
};

}  // namespace amped
