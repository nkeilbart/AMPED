// SPDX-License-Identifier: Apache-2.0
//
// The Hartree potential: the electrostatic potential of the electron density.
//
// It solves Poisson's equation, which is a division in reciprocal space:
//     V_H(G) = 4 pi n(G) / |G|^2,
//     E_H    = (volume / 2) sum_G 4 pi |n(G)|^2 / |G|^2.
// The term G = 0 is left out. It is infinite for the electrons alone and
// cancels against the same term of the ions in a neutral cell (see
// pseudopotential/local_potential.hpp).
#pragma once

#include "amped/density/density_grid.hpp"

namespace amped {

/// Adds the Hartree potential of `density` to `potential`, both with one
/// value per grid point, and returns the Hartree energy in hartree.
///
/// Uses field 0 of the grid's scratch.
double add_hartree(const DensityGrid& grid, const Vector<double>& density,
                   const Vector<double>& potential);

}  // namespace amped
