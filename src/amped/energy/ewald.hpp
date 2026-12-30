// SPDX-License-Identifier: Apache-2.0
//
// The electrostatic energy of the ions: point charges repeated periodically,
// in a uniform background of opposite charge that makes the cell neutral.
//
// The sum of 1/r over a lattice converges too slowly to be done directly. The
// method of P. P. Ewald, Ann. Phys. 369, 253 (1921), splits each point charge
// into a Gaussian charge of width 1/eta, whose energy converges quickly in
// reciprocal space, and the remainder, whose energy converges quickly in real
// space:
//     E = 1/2 sum_ij Z_i Z_j sum_R' erfc(eta |tau_i - tau_j + R|) / |tau_i - tau_j + R|
//       + (2 pi / volume) sum_{G != 0} exp(-G^2 / (4 eta^2)) / G^2 * |sum_i Z_i exp(i G . tau_i)|^2
//       - eta / sqrt(pi) * sum_i Z_i^2
//       - pi (sum_i Z_i)^2 / (2 volume eta^2).
// The primed sum leaves out the term of an ion with itself. The third term
// removes the interaction of each Gaussian with itself, and the last is the
// interaction with the background. The result does not depend on eta.
//
// The background is the G = 0 term that is left out of the Hartree energy and
// of the local pseudopotential (see pseudopotential/local_potential.hpp).
#pragma once

#include "amped/basis/atoms.hpp"
#include "amped/basis/cell.hpp"

#include <vector>

namespace amped {

/// The Ewald energy in hartree. `charges` holds the charge of each ion in
/// units of the elementary charge. Throws if two ions are at the same place.
///
/// `eta`, in 1/bohr, sets where the sum is split between real and reciprocal
/// space; zero picks a value that balances the two. It is an argument only so
/// that tests can check that the result does not depend on it.
double ewald_energy(const Cell& cell, const Atoms& atoms, const std::vector<double>& charges,
                    double eta = 0);

}  // namespace amped
