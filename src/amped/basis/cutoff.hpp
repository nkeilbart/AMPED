// SPDX-License-Identifier: Apache-2.0
//
// What it means for a plane wave to lie within a cutoff.
//
// Plane waves related by symmetry have the same kinetic energy, but only up to
// rounding. If the cutoff falls exactly on such a group, a plain comparison would
// take some of them and leave the others, and the basis would not have the
// symmetry of the crystal. The cutoff is therefore raised by a relative amount far
// above rounding and far below anything physical.
#pragma once

namespace amped {

inline constexpr double relative_cutoff_tolerance = 1e-10;

/// Whether a kinetic energy lies within the cutoff, both in hartree.
constexpr bool within_cutoff(double kinetic_energy, double cutoff) {
    return kinetic_energy <= cutoff * (1 + relative_cutoff_tolerance);
}

/// An energy that every plane wave within the cutoff lies well below. Bounds on
/// the size of a grid or of a search are computed from it.
constexpr double bounding_cutoff(double cutoff) {
    return cutoff * (1 + 2 * relative_cutoff_tolerance);
}

}  // namespace amped
