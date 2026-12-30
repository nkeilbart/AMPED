// SPDX-License-Identifier: Apache-2.0
//
// Atom positions on the device, and the phase a plane wave picks up when a
// function is moved from the origin to an atom.
#pragma once

#include "amped/basis/atoms.hpp"
#include "amped/device/parallel.hpp"

#include <numbers>
#include <vector>

namespace amped {

/// A copy of the atoms that loops on the device can read.
struct DeviceAtoms {
    /// The species of each atom.
    Vector<int> species;

    /// Fractional coordinates. Indexed (atom, component).
    Table<double> fractional;

    explicit DeviceAtoms(const Atoms& atoms)
        : species("atom_species", atoms.count()), fractional("atom_positions", atoms.count(), 3) {
        std::vector<double> coordinates;
        coordinates.reserve(3 * atoms.fractional().size());
        for (const Vector3& f : atoms.fractional()) {
            coordinates.insert(coordinates.end(), f.begin(), f.end());
        }
        copy_from_host(atoms.species(), species);
        copy_from_host(coordinates, fractional);
    }
};

/// The components of a wave vector along b1, b2 and b3, for use in loop bodies.
using FractionalWaveVector = Kokkos::Array<double, 3>;

/// k + G for plane wave `g` of k-point `k`, whose own components are `fractional_k`.
AMPED_DEVICE_FUNCTION FractionalWaveVector plane_wave(const FractionalWaveVector& fractional_k,
                                                      const PlaneWaveVectorTable<int>& miller,
                                                      int k, int g) {
    return {fractional_k[0] + miller(k, g, 0), fractional_k[1] + miller(k, g, 1),
            fractional_k[2] + miller(k, g, 2)};
}

/// exp(-i q . tau) for the wave vector q and the atom at tau.
///
/// With q = m1 b1 + m2 b2 + m3 b3 and tau = f1 a1 + f2 a2 + f3 a3 the product
/// q . tau is 2 pi (m1 f1 + m2 f2 + m3 f3), whatever the shape of the cell.
AMPED_DEVICE_FUNCTION Complex<double> structure_phase(const FractionalWaveVector& q,
                                                      const Table<double>& position, int atom) {
    const double turns =
        q[0] * position(atom, 0) + q[1] * position(atom, 1) + q[2] * position(atom, 2);
    const double angle = -2 * std::numbers::pi * turns;
    return {Kokkos::cos(angle), Kokkos::sin(angle)};
}

}  // namespace amped
