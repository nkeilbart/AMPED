// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/precision_switch.hpp"

#include <cstddef>
#include <limits>

namespace amped {

void PrecisionSwitch::update(double density_change, double band_residual,
                             double largest_eigenvalue) {
    if (current_ == last_) return;
    done_.push_back({density_change, band_residual});
    // The residual was seen to level off at 0.1 to 1 times epsilon * largest_eigenvalue.
    const double rounding = 2 * std::numeric_limits<float>::epsilon() * largest_eigenvalue;

    if (current_ == SolverPrecision::single_precision && bands_need_double(rounding)) {
        current_ = SolverPrecision::single_precision_filter;
        done_.clear();
    } else if (current_ == SolverPrecision::single_precision_filter &&
               filter_needs_double(rounding)) {
        current_ = SolverPrecision::double_precision;
        done_.clear();
    }
}

bool PrecisionSwitch::bands_need_double(double rounding) const {
    const Iteration& last = done_.back();
    // A loop is not over before an iteration in double precision has confirmed it.
    if (last.density_change < density_tolerance_) return true;
    if (last.band_residual < rounding) return true;
    // In case rounding is worse than expected: the residual has stopped falling.
    return done_.size() > 3 && last.band_residual >= done_[done_.size() - 4].band_residual;
}

/// The filter in double precision costs several times more, so it has to be worth it. The
/// residual stays where rounding holds it while the density still improves for a few
/// iterations, often enough to reach the tolerance.
bool PrecisionSwitch::filter_needs_double(double rounding) const {
    if (done_.size() < 3) return false;
    const Iteration& last = done_.back();
    const double earlier_change = done_[done_.size() - 3].density_change;
    const bool bands_at_rounding = last.band_residual < rounding;
    // A change of the density that comes from the bands is smaller than their residual in
    // hartree. A larger one that does not fall has another cause: the mixing.
    const bool density_at_rounding = last.density_change < last.band_residual;
    const bool density_stalls = last.density_change > earlier_change / 2;
    return bands_at_rounding && density_at_rounding && density_stalls;
}

}  // namespace amped
