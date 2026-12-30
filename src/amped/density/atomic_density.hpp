// SPDX-License-Identifier: Apache-2.0
//
// The density a calculation starts from: the densities of the free atoms,
// placed at the positions of the atoms and added up.
//
// In reciprocal space,
//     n(G) = (1/volume) sum_atoms rho_s(|G|) exp(-i G . tau),
// with the transform of the spherical density of species s,
//     rho_s(q) = integral of 4 pi r^2 rho_s(r) sin(q r) / (q r) dr.
#pragma once

#include "amped/basis/atoms.hpp"
#include "amped/density/density_grid.hpp"
#include "amped/pseudopotential_reader/pseudopotential.hpp"

#include <vector>

namespace amped {

/// The number of valence electrons of all atoms together.
double electron_count(const Atoms& atoms, const std::vector<Pseudopotential>& pseudopotentials);

/// Fills `density` with the superposition of atomic densities, in electrons
/// per bohr^3, one value per grid point.
///
/// The result is made non-negative and scaled to hold exactly the valence
/// electrons of the atoms. Species whose pseudopotential carries no atomic
/// density contribute a uniform density instead.
void atomic_starting_density(const DensityGrid& grid, const Atoms& atoms,
                             const std::vector<Pseudopotential>& pseudopotentials,
                             const Vector<double>& density);

}  // namespace amped
