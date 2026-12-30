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
    /// The operations must keep the lattice of the grid, and their rotations must form a group, as
    /// those of find_symmetries do. The grid must outlive this object.
    ///
    /// If the cell is a multiple of a smaller one, the density must have the translations of the
    /// smaller cell already. In the self-consistent loop it does, but for the errors of the bands,
    /// because it starts from the atoms. Then it does not matter which of its possible
    /// translations an operation has.
    DensitySymmetrizer(const DensityGrid& grid, const std::vector<SymmetryOperation>& operations);

    /// Replaces `density`, one value per grid point, by its average over the operations.
    /// Uses field 0 of the grid's scratch.
    void symmetrize(const Vector<double>& density) const;

    [[nodiscard]] const DensityGrid& grid() const { return grid_; }

private:
    const DensityGrid& grid_;
    /// R^-T of each operation, row after row. Indexed (operation, 3 * row + column).
    Table<int> inverse_transposes_;
    /// t of each operation. Indexed (operation, axis).
    Table<double> translations_;
};

}  // namespace amped
