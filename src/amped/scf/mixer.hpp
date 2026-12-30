// SPDX-License-Identifier: Apache-2.0
//
// Density mixing: choosing the density for the next iteration.
//
// A self-consistent calculation looks for the density n that reproduces
// itself: the bands computed in the potential of n must have the density n.
// Feeding the output density of one iteration straight back in overshoots and
// usually diverges, so each iteration starts from a mixture of earlier
// densities.
//
// The method here is that of P. Pulay, Chem. Phys. Lett. 73, 393 (1980), in
// the form used for densities by G. Kresse and J. Furthmueller, Phys. Rev. B
// 54, 11169 (1996), section IV C. With the input densities n_i of the last few
// iterations and their residuals R_i = (output of n_i) - n_i, it finds the
// combination sum_i c_i R_i, with sum_i c_i = 1, of smallest norm: the best
// guess for a zero residual that the history allows, if the residual depends
// linearly on the density. The next input is that combination of the inputs,
// moved a step along the combined residual:
//     n = sum_i c_i (n_i + step * R_i).
#pragma once

#include "amped/device/types.hpp"

#include <cstddef>
#include <vector>

namespace amped {

class PulayMixer {
public:
    /// Reserves room for `history` densities of `points` values each. `step`
    /// is the fraction of the residual that is added.
    explicit PulayMixer(std::size_t points, int history = 8, double step = 0.7);

    /// Given the `output` density computed from `input`, replaces `input` by
    /// the density for the next iteration.
    void mix(const Vector<double>& input, const Vector<double>& output);

    /// Forgets the history, for example after the atoms have moved.
    void reset() { stored_ = 0; }

private:
    /// Solves for the coefficients c_i of the stored iterations. Returns
    /// false if the residuals are too nearly dependent to tell them apart.
    bool solve_for_coefficients();

    int history_;
    double step_;
    int stored_ = 0;  ///< iterations in the history
    int newest_ = 0;  ///< where the latest one is kept

    /// Input densities and their residuals. Indexed (iteration, grid point).
    Table<double> inputs_;
    Table<double> residuals_;

    /// <R_i | R_j>, row after row.
    std::vector<double> overlaps_;
    /// Scratch for the linear system, and its solution.
    std::vector<double> matrix_;
    std::vector<double> coefficients_;
};

}  // namespace amped
