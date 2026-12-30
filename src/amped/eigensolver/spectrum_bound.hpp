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
// largest eigenvalue approaches the largest eigenvalue of H from below. The
// bound returned is
//     max_j (beta_{j-1} + alpha_j + beta_j) + beta_m    after m steps.
// The maximum bounds the largest eigenvalue of T (Gershgorin). It counts the last
// residual norm beta_m as part of the last row, and beta_m is added once more to cover
// what T has not captured. That is about 30 % too high, and was never too low in tests.
// It is safe in practice, not in theory: a starting vector without any part along the
// highest state would miss it.
//
// The vectors hold one band at every k-point, so one run bounds the
// Hamiltonians of all k-points together.
#pragma once

#include "amped/eigensolver/block_operations.hpp"
#include "amped/hamiltonian/hamiltonian.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace amped {

/// A number above every eigenvalue of the Hamiltonian, in hartree, from `steps` Lanczos
/// steps. Applies the Hamiltonian steps + 1 times to one band.
///
/// Borrows three blocks of one band.
template <RealScalar Real>
double spectrum_upper_bound(const Hamiltonian<Real>& hamiltonian, int steps,
                            Workspace<Real>& workspace) {
    if (steps < 1) throw std::invalid_argument("spectrum_upper_bound: needs at least one step");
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

    double largest_row = std::numeric_limits<double>::lowest();
    double beta = 0;  // couples the current vector to the previous one
    for (int step = 0; step < steps; ++step) {
        // next = H current - alpha current - beta previous
        hamiltonian.apply(current, next);
        const double alpha = inner_product(current, next);
        combine(1.0, next, -alpha, current, -beta, previous, next);
        const double next_beta = std::sqrt(inner_product(next, next));

        largest_row = std::max(largest_row, beta + alpha + next_beta);
        beta = next_beta;
        // A vanishing residual means the vectors so far span an invariant
        // subspace: T is exact there and there is nothing to continue with.
        if (beta < 1e-10 * std::abs(largest_row)) break;

        // Rename the vectors; the old `previous` is free to be overwritten.
        scale(next, 1.0 / beta);
        std::swap(previous, current);
        std::swap(current, next);
    }
    return largest_row + beta;
}

}  // namespace amped
