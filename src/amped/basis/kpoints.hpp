// SPDX-License-Identifier: Apache-2.0
//
// k-points for sampling the Brillouin zone.
#pragma once

#include "amped/basis/vector3.hpp"

#include <array>
#include <vector>

namespace amped {

/// A set of k-points and the weight each carries in Brillouin-zone averages.
struct KPoints {
    /// Coordinates along the reciprocal lattice vectors: k = f1 b1 + f2 b2 + f3 b3.
    /// They should lie in [-1/2, 1/2]: a k-point further out has its plane waves at
    /// large G vectors, for which the FFT grid is not made.
    std::vector<Vector3> fractional;

    /// One weight per k-point. The weights sum to one. The two electrons per state
    /// without spin are counted in the occupations, not here. (Quantum ESPRESSO
    /// counts them in the weights, which then sum to two.)
    std::vector<double> weights;

    [[nodiscard]] int count() const { return static_cast<int>(fractional.size()); }
};

/// A uniform grid of k-points.
///
/// Along each reciprocal lattice vector the coordinates are
///     f = (n + shift / 2) / divisions,   n = 0 ... divisions - 1,
/// brought into the interval (-1/2, 1/2]. With shift 0 the grid contains the
/// Gamma point; with shift 1 it is moved by half a step. The grid of
/// H. J. Monkhorst and J. D. Pack, Phys. Rev. B 13, 5188 (1976), is shift 0 for
/// an odd number of divisions and shift 1 for an even number.
///
/// Every point of the grid is returned, with equal weights. Reduction by
/// symmetry is a separate step.
KPoints monkhorst_pack(const std::array<int, 3>& divisions,
                       const std::array<int, 3>& shift = {0, 0, 0});

/// The single k-point at the centre of the Brillouin zone.
KPoints gamma_point();

}  // namespace amped
