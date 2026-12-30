// SPDX-License-Identifier: Apache-2.0
//
// Giving a density the symmetry of the crystal.
//
// The density of the bands at an irreducible set of k-points lacks the contributions of
// the k-points that were left out. They are the same density moved by the symmetry
// operations x' = R x + t, so the full density is the average over the N operations
//     n_s(x) = (1 / N) sum_(R,t) n(R x + t).
// In Fourier coefficients, with G given by its Miller indices m, this reads
//     n_s(m) = (1 / N) sum_(R,t) n(m') exp(2 pi i m' . t),   m' = R^-T m.
// It is exact for every operation, also where the translation does not fall on a grid point.
#pragma once

#include "amped/density/density_grid.hpp"
#include "amped/symmetry/operations.hpp"

#include <vector>

namespace amped {

class DensitySymmetrizer {
public:
    /// The operations must be a group up to lattice translations, as find_symmetries returns
    /// them for a primitive cell. The grid must outlive this object.
    DensitySymmetrizer(const DensityGrid& grid, const std::vector<SymmetryOperation>& operations);

    /// Replaces `density`, one value per grid point, by its average over the operations.
    /// Uses field 0 of the grid's scratch.
    void symmetrize(const Vector<double>& density) const;

private:
    const DensityGrid& grid_;
    /// R^-T of each operation, row after row. Indexed (operation, 3 * row + column).
    Table<int> inverse_transposes_;
    /// t of each operation. Indexed (operation, axis).
    Table<double> translations_;
};

}  // namespace amped
