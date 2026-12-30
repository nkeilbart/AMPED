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
// Two choices make a method, and any two of them can be combined:
//   - how to use the densities of the last iterations (MixingMethod, mixing_coefficients.hpp),
//   - how to damp the residual at long wavelengths (DampingMethod, damping.hpp).
// With the input densities n_i of the last iterations and their residuals
// R_i = (output of n_i) - n_i, the next input is
//     n = sum_i c_i n_i + step * D(sum_i c_i R_i),   sum_i c_i = 1,
// where the method chooses the weights c_i, and D is the damping.
//
// The size of a residual is measured by its electrostatic energy, sum_G |R(G)|^2 / G^2: charge
// that moves over a long distance changes the potential most.
#pragma once

#include "amped/scf/damping.hpp"
#include "amped/scf/half_basis.hpp"
#include "amped/scf/mixing_coefficients.hpp"

#include <vector>

namespace amped {

enum class MixingMethod {
    linear,  ///< from the newest iteration alone
    pulay,   ///< the combination with the smallest residual
    /// Pulay's method in every few iterations and linear mixing in between: A. S. Banerjee,
    /// P. Suryanarayana and J. E. Pask, Chem. Phys. Lett. 647, 31 (2016)
    periodic_pulay,
    broyden,  ///< Johnson's modified form of Broyden's method
};

struct MixingOptions {
    MixingMethod method = MixingMethod::pulay;
    DampingMethod damping = DampingMethod::local_thomas_fermi;

    /// Iterations that are remembered. Linear mixing always uses one.
    int history = 8;

    /// The fraction of the damped residual that is added.
    double step = 0.7;

    /// For DampingMethod::kerker, in 1/bohr: residuals with a smaller wave vector are damped.
    double kerker_wave_vector = 0.8;

    /// For MixingMethod::periodic_pulay: Pulay's method is used in every iteration whose number
    /// is a multiple of this, counted from the start or the last reset().
    int pulay_period = 3;
};

class DensityMixer {
public:
    /// The grid must outlive the mixer. Its scratch is used by mix().
    explicit DensityMixer(const DensityGrid& grid, const MixingOptions& options = {});

    // The damping refers to the half basis of this object.
    DensityMixer(const DensityMixer&) = delete;
    DensityMixer& operator=(const DensityMixer&) = delete;

    /// Given the `output` density computed from `input`, replaces `input` by
    /// the density for the next iteration.
    void mix(const Vector<double>& input, const Vector<double>& output);

    /// Forgets the history, for example after the atoms have moved.
    void reset();

private:
    /// Keeps input and residual as the newest iteration.
    void remember(const Vector<double>& input, const Vector<double>& output);

    /// The weights of the stored iterations, from the oldest to the newest.
    [[nodiscard]] std::vector<double> weights() const;

    /// Where iteration `age` is kept, counted from the oldest one.
    [[nodiscard]] int slot(int age) const { return (oldest_ + age) % options_.history; }

    MixingOptions options_;
    HalfBasis half_;
    ResidualDamping damping_;

    /// Coefficients of the input densities and their residuals. Indexed (slot, G vector).
    Table<Complex<double>> inputs_;
    Table<Complex<double>> residuals_;
    /// <R_i|R_j> by slot, row after row.
    std::vector<double> overlaps_;
    int stored_ = 0;
    int oldest_ = 0;  ///< the slot of the oldest iteration
    int mixed_ = 0;   ///< iterations since the last reset

    /// The combination of the inputs, and that of the residuals.
    Vector<Complex<double>> best_input_;
    Vector<Complex<double>> best_residual_;
};

}  // namespace amped
