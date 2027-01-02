// SPDX-License-Identifier: Apache-2.0
//
// When a self-consistent loop changes to a higher precision.
//
// Far from the ground state, single precision is good enough and several times faster on many
// GPUs. The loop climbs three steps (SolverPrecision) and leaves each when rounding, and no
// longer the distance from the ground state, limits the bands.
//
// That can be seen from the residual of the occupied bands. Rounding leaves an error in H psi
// of the order of epsilon times the largest eigenvalue of H, with epsilon = 1.2e-7 in single
// precision, and there the residual levels off.
#pragma once

#include <vector>

namespace amped {

/// How the bands are solved for, from the fastest to the most accurate way.
enum class SolverPrecision {
    /// Everything about the bands in single precision. The density and the potential are in
    /// double precision even so.
    single_precision,
    /// The Chebyshev filter in single precision, the bands and all other steps in double.
    single_precision_filter,
    /// Everything in double precision.
    double_precision,
};

/// Follows the iterations of a loop and tells which precision the next one needs.
class PrecisionSwitch {
public:
    /// Starts with `first` and never goes beyond `last`. `density_tolerance` is the density
    /// change at which the loop ends. A solver without a filter goes from single precision
    /// directly to double.
    PrecisionSwitch(SolverPrecision first, SolverPrecision last, double density_tolerance,
                    bool has_filter = true)
        : current_(first),
          last_(last),
          density_tolerance_(density_tolerance),
          has_filter_(has_filter) {}

    [[nodiscard]] SolverPrecision current() const { return current_; }

    /// Takes note of an iteration done in the current precision, and moves on to the next one
    /// if it is time.
    ///
    /// `density_change` is that of ScfIteration, `band_residual` the residual of the occupied
    /// bands and `largest_eigenvalue` an upper bound on the spectrum, both in hartree.
    void update(double density_change, double band_residual, double largest_eigenvalue);

private:
    struct Iteration {
        double density_change;
        double band_residual;
    };

    /// Whether the residual has fallen by less than a fifth in the last three iterations. It
    /// can rise for one or two in the beginning.
    [[nodiscard]] bool residual_levels_off() const;
    [[nodiscard]] bool bands_need_double(double largest_eigenvalue) const;
    [[nodiscard]] bool filter_needs_double() const;

    SolverPrecision current_;
    SolverPrecision last_;
    double density_tolerance_;
    bool has_filter_;
    /// The iterations done in the current precision.
    std::vector<Iteration> done_;
};

}  // namespace amped
