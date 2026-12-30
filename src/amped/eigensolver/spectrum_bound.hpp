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
//     (largest row sum of |T|) + (norm of the last Lanczos residual),
// where the row sum bounds the largest eigenvalue of T (Gershgorin) and the
// residual norm covers what T has not captured yet. This is safe in practice, not in
// theory: a starting vector without any part along the highest state would miss it.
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

template <RealScalar Real>
class SpectrumBound {
public:
    using Block = CoefficientBlock<Complex<Real>>;

    /// Allocates the three Lanczos vectors: one band at each of `kpoints`
    /// k-points with `coefficients` plane-wave coefficients.
    SpectrumBound(int kpoints, int coefficients)
        : previous_("amped::SpectrumBound::previous", kpoints, 1, coefficients),
          current_("amped::SpectrumBound::current", kpoints, 1, coefficients),
          next_("amped::SpectrumBound::next", kpoints, 1, coefficients) {}

    /// A number above every eigenvalue of the Hamiltonian, in hartree, from
    /// `steps` Lanczos steps. Applies the Hamiltonian steps + 1 times to one
    /// band.
    double upper_bound(const Hamiltonian<Real>& hamiltonian, int steps) {
        if (steps < 1) throw std::invalid_argument("SpectrumBound: needs at least one step");
        start(hamiltonian);

        double largest_row = std::numeric_limits<double>::lowest();
        double beta = 0;  // couples the current vector to the previous one
        for (int step = 0; step < steps; ++step) {
            // next = H current - alpha current - beta previous
            hamiltonian.apply(current_, next_);
            const double alpha = inner_product(current_, next_);
            combine(1.0, next_, -alpha, current_, -beta, previous_, next_);
            const double next_beta = std::sqrt(inner_product(next_, next_));

            largest_row = std::max(largest_row, alpha + beta + next_beta);
            beta = next_beta;
            // A vanishing residual means the vectors so far span an invariant
            // subspace: T is exact there and there is nothing to continue with.
            if (beta < 1e-10 * std::abs(largest_row)) break;

            scale(next_, 1.0 / beta);
            advance();
        }
        return largest_row + beta;
    }

private:
    /// Sets the current vector to a normalized starting vector.
    ///
    /// It is H applied to noise rather than noise itself. That makes it zero
    /// in the padding of the block, as every vector of the iteration must be,
    /// and leans it toward the top of the spectrum, the part being bounded.
    void start(const Hamiltonian<Real>& hamiltonian) {
        fill_with_noise(previous_);
        hamiltonian.apply(previous_, current_);
        scale(current_, 1.0 / std::sqrt(inner_product(current_, current_)));
    }

    /// Renames the vectors for the next step: current becomes previous, next
    /// becomes current, and the old previous is free to be overwritten.
    void advance() {
        std::swap(previous_, current_);
        std::swap(current_, next_);
    }

    Block previous_;
    Block current_;
    Block next_;
};

}  // namespace amped
