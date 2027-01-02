// SPDX-License-Identifier: Apache-2.0
//
// An upper bound on the eigenvalues of the Hamiltonian.
//
// The Chebyshev filter damps everything between the wanted bands and the top
// of the spectrum, so it needs to know where the top is. An estimate that is
// too low makes the filter amplify the highest states instead of damping them,
// and the iteration diverges; one that is too high only costs a little speed.
//
// The bound comes from a few steps of the Lanczos iteration, following Zhou,
// Saad, Tiago and Chelikowsky, J. Comput. Phys. 219, 172 (2006), section 3.3,
// and Zhou and Li, Linear Algebra Appl. 435, 480 (2011). Lanczos builds a small
// tridiagonal matrix T with diagonal alpha_j and off-diagonal beta_j whose
// largest eigenvalue theta approaches the largest eigenvalue of H from below. The
// bound returned is, after m steps,
//     b + 0.05 |b|,   b = theta + beta_m |y_m|,
// with y the normalized eigenvector of T that belongs to theta. The second term is the
// norm of H x - theta x for the approximate eigenvector x: how far theta can still move.
//
// The bound is safe in practice, not in theory. The margin assumes that the zero of energy is not
// chosen so that the top lies close to it. Without the margin of 5 %, the sum was between
// 3.4 % too low and 4.3 % too high in 240 runs from random vectors, with 2 to 10 steps, for
// silicon in cells of 2 and 64 atoms.
//
// The vectors hold one band at every k-point, so one run bounds the
// Hamiltonians of all k-points together.
#pragma once

#include "amped/device/parallel.hpp"
#include "amped/eigensolver/block_operations.hpp"
#include "amped/hamiltonian/hamiltonian.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace amped {

namespace detail {

/// The tridiagonal matrix of a Lanczos run. off_diagonal[j] couples j to j + 1; its last
/// entry is the norm of the residual that the next step would start from.
struct Tridiagonal {
    std::vector<double> diagonal;
    std::vector<double> off_diagonal;
};

/// Whether every eigenvalue of T lies below x: all pivots of T - x are then negative.
inline bool all_below(const Tridiagonal& t, double x) {
    double pivot = t.diagonal[0] - x;
    for (std::size_t j = 1; j < t.diagonal.size() && pivot < 0; ++j) {
        pivot = t.diagonal[j] - x - t.off_diagonal[j - 1] * t.off_diagonal[j - 1] / pivot;
    }
    return pivot < 0;
}

/// The largest eigenvalue of T, by bisection, from above.
inline double largest_eigenvalue(const Tridiagonal& t) {
    double low = t.diagonal[0];
    double high = low;
    for (std::size_t j = 0; j < t.diagonal.size(); ++j) {
        const double row = t.diagonal[j] + t.off_diagonal[j] + (j > 0 ? t.off_diagonal[j - 1] : 0);
        low = std::max(low, t.diagonal[j]);
        high = std::max(high, row);  // no eigenvalue is above the largest row (Gershgorin)
    }
    for (int halving = 0; halving < 60; ++halving) {
        const double middle = (low + high) / 2;
        (all_below(t, middle) ? high : low) = middle;
    }
    return high;
}

/// The last component of the normalized eigenvector of T for its largest eigenvalue. The
/// rows of T y = eigenvalue * y are solved from the last one up, starting with y = 1.
inline double last_component(const Tridiagonal& t, double eigenvalue) {
    double below = 0;
    double current = 1;
    double squared_norm = 1;
    for (std::size_t j = t.diagonal.size() - 1; j > 0; --j) {
        const double above = ((eigenvalue - t.diagonal[j]) * current - t.off_diagonal[j] * below) /
                             t.off_diagonal[j - 1];
        below = current;
        current = above;
        squared_norm += above * above;
    }
    return 1 / std::sqrt(squared_norm);
}

/// The largest |a(i) - b(i)|.
template <RealScalar Real>
double largest_difference(const Vector<double>& a, const Vector<Real>& b) {
    return max_over<double>(
        "largest_difference", extents(a.extent(0)), AMPED_KERNEL(int i, double& largest) {
            largest = Kokkos::max(largest, Kokkos::abs(a(i) - static_cast<double>(b(i))));
        });
}

/// to(i) = from(i) in the precision of `to`.
template <RealScalar Real>
void copy_rounded(const Vector<double>& from, const Vector<Real>& to) {
    for_each(
        "copy_rounded", extents(from.extent(0)),
        AMPED_KERNEL(int i) { to(i) = static_cast<Real>(from(i)); });
}

}  // namespace detail

/// A number above every eigenvalue of the Hamiltonian, in hartree, from `steps` Lanczos
/// steps. Applies the Hamiltonian steps + 1 times to one band.
///
/// Borrows three blocks of one band.
template <RealScalar Real>
double spectrum_upper_bound(const Hamiltonian<Real>& hamiltonian, int steps,
                            Workspace<Real>& workspace) {
    if (steps < 2) throw std::invalid_argument("spectrum_upper_bound: needs two steps or more");
    const auto first = workspace.one_band_blocks.borrow();
    const auto second = workspace.one_band_blocks.borrow();
    const auto third = workspace.one_band_blocks.borrow();
    CoefficientBlock<Complex<Real>> previous = first.view();
    CoefficientBlock<Complex<Real>> current = second.view();
    CoefficientBlock<Complex<Real>> next = third.view();

    // The start is H applied to noise rather than noise itself. That makes it zero at
    // padding entries, as every vector of the iteration must be, and leans it toward the
    // top of the spectrum, the part being bounded.
    fill_with_noise(previous);
    hamiltonian.apply(previous, current);
    scale(current, 1.0 / std::sqrt(inner_product(current, current)));

    detail::Tridiagonal lanczos;
    double beta = 0;  // couples the current vector to the previous one
    for (int step = 0; step < steps; ++step) {
        // next = H current - alpha current - beta previous
        hamiltonian.apply(current, next);
        const double alpha = inner_product(current, next);
        combine(1.0, next, -alpha, current, -beta, previous, next);

        beta = std::sqrt(inner_product(next, next));
        lanczos.diagonal.push_back(alpha);
        lanczos.off_diagonal.push_back(beta);
        // A vanishing residual means the vectors so far span an invariant
        // subspace: T is exact there and there is nothing to continue with.
        if (beta < 1e-10 * std::abs(alpha)) break;

        // Rename the vectors; the old `previous` is free to be overwritten.
        scale(next, 1.0 / beta);
        std::swap(previous, current);
        std::swap(current, next);
    }
    const double largest = detail::largest_eigenvalue(lanczos);
    const double bound = largest + beta * detail::last_component(lanczos, largest);
    const double margin = 0.05;
    return bound + margin * std::abs(bound);
}

/// An upper bound of the spectrum that follows the local potential from one self-consistent
/// iteration to the next.
///
/// If no value of the potential changes by more than d, no eigenvalue of H does (Weyl's
/// inequality). The bound of an earlier potential plus d is therefore still a bound, and costs
/// nothing compared with new Lanczos steps.
template <RealScalar Real>
class SpectrumBound {
public:
    /// For Hamiltonians whose local potential has `points` values.
    explicit SpectrumBound(std::size_t points)
        : potential_("amped::SpectrumBound::potential", points) {}

    /// Updates the bound to the present potential of the Hamiltonian, which must not have
    /// changed in any other way since the last call.
    void follow(const Hamiltonian<Real>& hamiltonian, Workspace<Real>& workspace) {
        if (at_potential_ != 0) {
            const double change =
                detail::largest_difference(hamiltonian.local_potential(), potential_);
            value_ = at_potential_ + change;
            // A bound that is too high weakens a Chebyshev filter slightly.
            const double acceptable = 0.01 * std::abs(at_potential_);
            if (change <= acceptable) return;
        }
        const int lanczos_steps = 6;  // a handful suffices: the bound has to be safe, not sharp
        at_potential_ = spectrum_upper_bound(hamiltonian, lanczos_steps, workspace);
        value_ = at_potential_;
        detail::copy_rounded(hamiltonian.local_potential(), potential_);
    }

    /// In hartree, or zero before the first call of follow().
    [[nodiscard]] double value() const { return value_; }

private:
    /// The potential in which Lanczos steps were last done, and the bound they gave. Rounding
    /// it to single precision is harmless: the bound has a margin of 5 %.
    Vector<Real> potential_;
    double at_potential_ = 0;
    double value_ = 0;
};

}  // namespace amped
