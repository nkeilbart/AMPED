// SPDX-License-Identifier: Apache-2.0
//
// The Chebyshev polynomial filter.
//
// Applying a polynomial p(H) to a block of bands multiplies the component of
// each band along an eigenvector with eigenvalue e by p(e). The Chebyshev
// polynomial of degree m stays between -1 and 1 on one interval and grows
// faster than any other polynomial of that degree outside it. Mapping the
// interval onto the unwanted part of the spectrum therefore damps the unwanted
// states relative to the wanted ones, which lie below it: after filtering, the
// block is much closer to the space of the lowest eigenvectors.
//
// The filter costs m applications of H and nothing else, and needs no inner
// products, which is why it suits GPUs and many bands.
//
// This is the scaled filter of Zhou, Saad, Tiago and Chelikowsky, J. Comput.
// Phys. 219, 172 (2006), Algorithm 4.3. With c the centre and e the half-width
// of the damped interval, the Chebyshev three-term recurrence gives
//     Y_1     = (sigma_1 / e) (H - c) X
//     Y_{i+1} = (2 sigma_{i+1} / e) (H - c) Y_i - sigma_i sigma_{i+1} Y_{i-1},
// where the factors sigma_i scale the polynomial to 1 at the lowest eigenvalue
// so that the numbers neither overflow nor underflow at high degree.
#pragma once

#include "amped/eigensolver/block_operations.hpp"
#include "amped/hamiltonian/hamiltonian.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace amped {

/// Where the filter acts, in hartree.
struct FilterInterval {
    double damped_from = 0;  ///< lower end of the damped interval: just above the wanted bands
    double damped_to = 0;    ///< upper end: an upper bound on the whole spectrum
    double lowest = 0;       ///< an estimate of the lowest eigenvalue, where the filter is 1
};

/// How much more the filter keeps of the lowest state than of one at the edge of the damped
/// interval: the Chebyshev polynomial at the lowest eigenvalue. Bands of norm one leave the
/// filter with norms that differ by up to this factor.
inline double filter_amplification(const FilterInterval& interval, int degree) {
    const double half_width = (interval.damped_to - interval.damped_from) / 2;
    const double centre = (interval.damped_to + interval.damped_from) / 2;
    return std::cosh(degree * std::acosh((centre - interval.lowest) / half_width));
}

/// The highest degree, up to `wanted`, whose amplification stays below `limit`; at least 1.
inline int degree_within(const FilterInterval& interval, int wanted, double limit) {
    int degree = wanted;
    while (degree > 1 && filter_amplification(interval, degree) > limit) --degree;
    return degree;
}

/// psi <- p(H) psi, with p the scaled Chebyshev polynomial of the given degree.
///
/// Borrows two wavefunction-sized scratch blocks. The handle `psi` may be
/// exchanged with scratch (see Lease::exchange), so that no block is copied.
template <RealScalar Real>
void chebyshev_filter(const Hamiltonian<Real>& hamiltonian, const FilterInterval& interval,
                      int degree, Workspace<Real>& workspace,
                      CoefficientBlock<Complex<Real>>& psi) {
    if (degree < 1) throw std::invalid_argument("chebyshev_filter: the degree must be positive");
    if (interval.lowest >= interval.damped_from || interval.damped_from >= interval.damped_to) {
        throw std::invalid_argument("chebyshev_filter: the interval is not ordered");
    }
    const double half_width = (interval.damped_to - interval.damped_from) / 2;
    const double centre = (interval.damped_to + interval.damped_from) / 2;
    const double sigma_first = half_width / (interval.lowest - centre);

    const auto scratch = workspace.coefficient_blocks.borrow();
    const auto h_scratch = workspace.coefficient_blocks.borrow();
    const auto& h_latest = h_scratch.view();

    // `older` and `newer` are the last two members of the recurrence. They
    // alternate between the memory of psi and of the scratch block.
    CoefficientBlock<Complex<Real>> older = psi;
    CoefficientBlock<Complex<Real>> newer = scratch.view();

    hamiltonian.apply(older, h_latest);
    combine(sigma_first / half_width, h_latest, -sigma_first * centre / half_width, older, newer);

    double sigma = sigma_first;
    for (int i = 2; i <= degree; ++i) {
        const double sigma_next = 1 / (2 / sigma_first - sigma);
        const double factor = 2 * sigma_next / half_width;
        hamiltonian.apply(newer, h_latest);
        // The new member overwrites the older one, which is not needed again.
        combine(factor, h_latest, -factor * centre, newer, -sigma * sigma_next, older, older);
        std::swap(older, newer);
        sigma = sigma_next;
    }

    // After an odd number of steps the result is in the scratch block.
    if (degree % 2 == 1) scratch.exchange(psi);
}

}  // namespace amped
