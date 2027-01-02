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

#include "amped/eigensolver/band_solver.hpp"
#include "amped/eigensolver/chebyshev_filter.hpp"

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
class ChebyshevSolver final : public BandSolver<Real> {
public:
    using typename BandSolver<Real>::Block;
    using typename BandSolver<Real>::Eigenvalues;

    /// Replaces psi by p(H) psi, as chebyshev_filter does for an interval and a degree.
    using Filter = std::function<void(const FilterInterval&, int, Block&)>;

    /// As BandSolver. The bands must have the shape of the coefficient blocks of the workspace.
    ChebyshevSolver(const Hamiltonian<Real>& hamiltonian, Workspace<Real>& workspace,
                    LinearAlgebra& linear_algebra, const ChebyshevOptions& options = {},
                    ProductPrecision precision = ProductPrecision::native)
        : BandSolver<Real>(hamiltonian, workspace, linear_algebra, precision), options_(options) {}

    /// Uses `filter` in place of chebyshev_filter from now on, for example to work in another
    /// precision. An empty one ends that.
    void filter_with(Filter filter) { filter_ = std::move(filter); }

    /// One pass: filter, orthonormalize, Rayleigh-Ritz.
    ///
    /// The stronger the filter, the more all bands turn toward the lowest state. A Cholesky
    /// factorization can only separate them if the square of the amplification times the
    /// rounding error is below one, so the degree is lowered where it would not be.
    ///
    /// Returns the residual of the bands it leaves.
    double iterate(Block& psi, const Eigenvalues& eigenvalues) override {
        this->require_usable(psi);
        if (this->upper_bound() == 0) this->refresh_upper_bound();
        const auto [smallest, largest] = detail::range_of(eigenvalues);
        const FilterInterval interval{
            .damped_from = largest, .damped_to = this->upper_bound(), .lowest = smallest};
        if (!(smallest < largest)) {
            throw std::runtime_error("ChebyshevSolver: needs at least two distinct eigenvalues");
        }
        const double strongest = 1 / std::sqrt(std::numeric_limits<Real>::epsilon());
        const int degree = degree_within(interval, options_.degree, strongest);
        if (filter_) {
            filter_(interval, degree, psi);
        } else {
            chebyshev_filter(this->hamiltonian(), interval, degree, this->workspace(), psi);
        }
        const double norm_spread = filter_amplification(interval, degree);
        orthonormalize(this->linear_algebra(), this->workspace(), method_for(psi, norm_spread),
                       this->precision(), psi);
        return rayleigh_ritz(this->hamiltonian(), this->linear_algebra(), this->workspace(),
                             this->precision(), psi, eigenvalues, this->residual_weights());
    }

private:
    /// How to orthonormalize bands whose norms differ by up to `norm_spread`.
    [[nodiscard]] OrthonormalizeBy method_for(const Block& psi, double norm_spread) const {
        const bool product_is_faster =
            std::same_as<Real, double> && this->precision() == ProductPrecision::emulated &&
            this->linear_algebra().can_emulate() &&
            std::cmp_greater_equal(psi.extent(1), options_.product_orthonormalization_from);
        // An emulated product loses accuracy with the spread (see ProductPrecision). At 1e3
        // the error is still about 1e-14.
        const bool product_is_accurate = norm_spread < 1e3;
        return product_is_faster && product_is_accurate ? OrthonormalizeBy::product
                                                        : OrthonormalizeBy::triangular_solve;
    }

    ChebyshevOptions options_;
    Filter filter_;
};

}  // namespace amped
