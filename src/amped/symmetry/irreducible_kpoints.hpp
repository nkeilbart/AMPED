// SPDX-License-Identifier: Apache-2.0
//
// Reducing a set of k-points by symmetry.
//
// If x' = R x + t is a symmetry of the crystal, the bands at the k-point k
// and at its image R^T k (in coordinates along the reciprocal lattice
// vectors) have the same energies, and their wave functions differ only by
// the operation. Without magnetism the same holds for k and -k (time
// reversal). It is therefore enough to compute one k-point of each set of
// images, with the weights of the whole set, and to symmetrize the density
// afterwards (density_symmetrizer.hpp).
#pragma once

#include "amped/basis/kpoints.hpp"
#include "amped/symmetry/operations.hpp"

#include <vector>

namespace amped {

/// One k-point of each set of images, in the order of their first appearance,
/// each with the summed weight of its set. Images that are not in `kpoints`
/// are not added: for a grid that the operations do not map onto itself, the
/// result stands for the grid together with all its images.
///
/// `tolerance` is how far, in fractional coordinates, an image may be from a k-point: at most
/// 1/1024. The rotations of the operations must form a group.
KPoints irreducible_kpoints(const KPoints& kpoints,
                            const std::vector<SymmetryOperation>& operations,
                            bool time_reversal = true, double tolerance = 1e-8);

}  // namespace amped
