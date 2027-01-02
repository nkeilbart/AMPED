// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/precision_switch.hpp"

#include <cstddef>
#include <limits>

namespace amped {

void PrecisionSwitch::update(double density_change, double band_residual,
                             double largest_eigenvalue) {
    if (current_ == last_) return;
    done_.push_back({density_change, band_residual});

    if (current_ == SolverPrecision::single_precision && bands_need_double(largest_eigenvalue)) {
        current_ = has_filter_ ? SolverPrecision::single_precision_filter
                               : SolverPrecision::double_precision;
        done_.clear();
    } else if (current_ == SolverPrecision::single_precision_filter && filter_needs_double()) {
        current_ = SolverPrecision::double_precision;
        done_.clear();
    }
}

bool PrecisionSwitch::residual_levels_off() const {
    return done_.size() >= 4 &&
           done_.back().band_residual > 0.8 * done_[done_.size() - 4].band_residual;
}

bool PrecisionSwitch::bands_need_double(double largest_eigenvalue) const {
    const Iteration& last = done_.back();
    // A loop is not over before an iteration with bands in double precision has confirmed it.
    if (last.density_change < density_tolerance_) return true;
    // Leaving here saves the iterations it takes to see the residual level off. At cutoffs of
    // 25 rydberg and above it does so below this limit, at lower ones above it.
    const double rounding = 2 * std::numeric_limits<float>::epsilon() * largest_eigenvalue;
    return last.band_residual < rounding || residual_levels_off();
}

bool PrecisionSwitch::filter_needs_double() const {
    // The density often improves for some iterations after the residual has levelled off, far
    // enough to reach the tolerance. The filter in double precision costs several times more,
    // so wait until the density stalls as well.
    if (!residual_levels_off()) return false;
    const Iteration& last = done_.back();
    if (last.density_change < done_[done_.size() - 3].density_change / 2) return false;
    // A stall at a large density change comes from the mixing and passes. Where rounding
    // caused it, the change per electron was 0.03 to 0.2 times the residual in hartree. That is
    // experience and no bound, so the filter does not wait for it forever.
    const std::size_t patience = 10;
    return last.density_change < last.band_residual || done_.size() >= patience;
}

}  // namespace amped
