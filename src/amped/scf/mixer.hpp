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
// The method is that of P. Pulay, Chem. Phys. Lett. 73, 393 (1980). With the input
// densities n_i of the last few iterations and their residuals
// R_i = (output of n_i) - n_i, it finds the combination sum_i c_i R_i, with
// sum_i c_i = 1, of smallest norm: the best guess for a zero residual that the
// history allows, if the residual depends linearly on the density. The next input is
// that combination of the inputs, moved a step along the combined residual:
//     n = sum_i c_i (n_i + P R_i).
//
// Charge that moves over a long distance changes the potential most, as 4 pi / G^2. In
// a long cell it can slosh from end to end with a growing amplitude. The densities are
// therefore mixed as plane-wave coefficients, where long wavelengths are treated with
// more care in two ways:
//   - The norm is the electrostatic energy of the residual, sum_G |R(G)|^2 / G^2.
//   - The step is shorter for them: P = step * G^2 / (G^2 + q^2) (G. P. Kerker, Phys.
//     Rev. B 23, 3082 (1981)).
//
// A density is real, so its coefficient at -G is the conjugate of the one at G. Only
// one of each such pair is kept.
#pragma once

#include "amped/density/density_grid.hpp"

#include <vector>

namespace amped {

struct MixingOptions {
    /// Iterations that are remembered.
    int history = 8;

    /// The fraction of the residual that is added at short wavelengths.
    double step = 0.7;

    /// q in 1/bohr: residuals with a smaller wave vector are damped.
    double damping_wave_vector = 0.8;
};

/// The input densities of the last iterations and their residuals, as plane-wave
/// coefficients.
struct MixingHistory {
    /// G = 0, and one of every pair G, -G, as numbers in the basis of the grid.
    Vector<int> half;

    /// Indexed (iteration, position in half).
    Table<Complex<double>> inputs;
    Table<Complex<double>> residuals;

    MixingHistory(const PlaneWaveBasis& basis, int iterations);
};

class PulayMixer {
public:
    /// The grid must outlive the mixer. Its scratch is used by mix().
    explicit PulayMixer(const DensityGrid& grid, const MixingOptions& options = {});

    /// Given the `output` density computed from `input`, replaces `input` by
    /// the density for the next iteration.
    void mix(const Vector<double>& input, const Vector<double>& output);

    /// Forgets the history, for example after the atoms have moved.
    void reset() { stored_ = 0; }

private:
    /// Solves for the coefficients c_i of the stored iterations. Returns
    /// false if the residuals are too nearly dependent to tell them apart.
    bool solve_for_coefficients();

    const DensityGrid& grid_;
    MixingOptions options_;
    int stored_ = 0;  ///< iterations in the history
    int newest_ = 0;  ///< where the latest one is kept

    MixingHistory history_;

    /// <R_i | R_j>, row after row.
    std::vector<double> overlaps_;
    /// Scratch for the linear system, and its solution.
    std::vector<double> matrix_;
    std::vector<double> coefficients_;
};

}  // namespace amped
