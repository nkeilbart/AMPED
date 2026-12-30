// SPDX-License-Identifier: Apache-2.0
//
// The symmetry operations of a crystal.
//
// A symmetry operation moves every atom onto an atom of the same species. In
// fractional coordinates, where a position is x = (x1, x2, x3) along the three
// lattice vectors, it reads
//     x' = R x + t,
// with R a matrix of integers (a rotation, a reflection or the inversion,
// which must map the lattice onto itself) and t a translation by a fraction of the lattice
// vectors. t depends on where the origin is. For many crystals it is zero for every R if the
// origin is chosen well; with screw axes and glide planes it cannot be.
//
// Symmetry saves work in two ways. The bands at two k-points that an
// operation maps onto each other have the same energies, so only one of them
// is computed (irreducible_kpoints.hpp), and the density that is then missing
// its symmetric partners is restored by averaging (density_symmetrizer.hpp).
//
// The operations are found as in most plane-wave codes: first every R that
// preserves the lengths of and angles between the lattice vectors, then, for
// each, a translation t that puts all atoms onto atoms.
#pragma once

#include "amped/basis/atoms.hpp"
#include "amped/basis/cell.hpp"

#include <array>
#include <vector>

namespace amped {

using IntegerMatrix3 = std::array<std::array<int, 3>, 3>;

struct SymmetryOperation {
    /// R, acting on fractional coordinates.
    IntegerMatrix3 rotation = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
    /// t, in fractions of the lattice vectors, each component in (-1/2, 1/2].
    Vector3 translation = {0, 0, 0};
};

/// R x + t.
Vector3 transformed(const SymmetryOperation& operation, const Vector3& fractional);

/// Whether two fractional positions are the same point of the crystal: equal
/// up to whole lattice vectors, within `tolerance`.
bool same_site(const Vector3& a, const Vector3& b, double tolerance);

/// Every R that maps the lattice onto itself: between 2 (a lattice without
/// special angles) and 48 (cubic), with zero translations. The identity comes
/// first. `tolerance` is relative to the lengths of the lattice vectors.
std::vector<SymmetryOperation> lattice_symmetries(const Cell& cell, double tolerance = 1e-6);

/// The symmetry operations of the atoms in the cell, the identity first. `tolerance` is how
/// far, in fractional coordinates, an atom may be from where an operation puts it.
///
/// The rotations always form a group: one after the other, two of them make a third one of the
/// set. If atoms are about as far off as the tolerance, some rotations of a group pass and others
/// do not. The density averaged over them would be wrong. The tolerance is then lowered until
/// the rotations that are left form a group.
///
/// One operation is returned per R, with the shortest of its possible translations, measured in
/// fractional coordinates. If the cell is a multiple of a smaller one, the translations of the
/// smaller cell are symmetries too. They are not returned.
std::vector<SymmetryOperation> find_symmetries(const Cell& cell, const Atoms& atoms,
                                               double tolerance = 1e-5);

}  // namespace amped
