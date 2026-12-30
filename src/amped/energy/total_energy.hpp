// SPDX-License-Identifier: Apache-2.0
//
// The total energy and its parts, in hartree.
//
// The parts are those Quantum ESPRESSO prints, so that a calculation can be
// compared term by term:
//     one-electron: kinetic energy, nonlocal pseudopotential, and the density
//                   in the local pseudopotential
//     Hartree:      electrostatic energy of the density with itself
//     exchange-correlation
//     Ewald:        electrostatic energy of the ions with each other
// The divergent G = 0 parts of the three electrostatic terms cancel in a
// neutral cell and are left out of each.
#pragma once

namespace amped {

struct Energies {
    double one_electron = 0;
    double hartree = 0;
    double exchange_correlation = 0;
    double ewald = 0;

    [[nodiscard]] double total() const {
        return one_electron + hartree + exchange_correlation + ewald;
    }
};

}  // namespace amped
