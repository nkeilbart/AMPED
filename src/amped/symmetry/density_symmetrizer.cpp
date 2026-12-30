// SPDX-License-Identifier: Apache-2.0
#include "amped/symmetry/density_symmetrizer.hpp"

#include "amped/device/parallel.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace amped {

namespace {

/// Whether R keeps the lengths of the lattice vectors and the angles between them. R moves
/// lattice vector j to sum_i R_ij a_i.
bool keeps_lattice(const Cell& cell, const IntegerMatrix3& r) {
    constexpr double tolerance = 1e-3;
    const Matrix3& a = cell.lattice_vectors();
    Matrix3 moved{};
    for (int j = 0; j < 3; ++j) {
        const Vector3 column = {static_cast<double>(r[0][j]), static_cast<double>(r[1][j]),
                                static_cast<double>(r[2][j])};
        moved[j] = combination(column, a);
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double change = std::abs(dot(moved[i], moved[j]) - dot(a[i], a[j]));
            if (change > tolerance * norm(a[i]) * norm(a[j])) return false;
        }
    }
    return true;
}

/// The inverse of the transpose of an integer matrix whose determinant is 1 or -1: its
/// cofactors times the determinant.
IntegerMatrix3 inverse_transpose(const IntegerMatrix3& r) {
    IntegerMatrix3 result{};
    for (int i = 0; i < 3; ++i) {
        const auto& a = r[(i + 1) % 3];
        const auto& b = r[(i + 2) % 3];
        for (int j = 0; j < 3; ++j) {
            result[i][j] = a[(j + 1) % 3] * b[(j + 2) % 3] - a[(j + 2) % 3] * b[(j + 1) % 3];
        }
    }
    const int determinant =
        r[0][0] * result[0][0] + r[0][1] * result[0][1] + r[0][2] * result[0][2];
    for (auto& row : result) {
        for (int& element : row) element *= determinant;
    }
    return result;
}

/// coefficients(m) = the average over the operations of n(m') exp(2 pi i m' . t). The n are
/// read from the FFT grid, where they stand multiplied by the number of grid points and m' is
/// found without a search.
void average(const PlaneWaveBasis& basis, const Table<int>& inverse_transposes,
             const Table<double>& translations, const DensityGrid::Fields& fields,
             const DensityGrid::Coefficients& coefficients) {
    const auto& miller = basis.miller_indices();
    const int operations = static_cast<int>(translations.extent(0));
    const Kokkos::Array<int, 3> grid = {basis.grid()[0], basis.grid()[1], basis.grid()[2]};
    const double scale = 1.0 / (static_cast<double>(operations) * grid[0] * grid[1] * grid[2]);
    for_each(
        "average_over_operations", extents(basis.size()), AMPED_KERNEL(int g) {
            Complex<double> sum(0, 0);
            for (int operation = 0; operation < operations; ++operation) {
                Kokkos::Array<int, 3> point{};
                double turns = 0;  // m' . t
                for (int row = 0; row < 3; ++row) {
                    int m = 0;
                    for (int column = 0; column < 3; ++column) {
                        m += inverse_transposes(operation, 3 * row + column) * miller(0, g, column);
                    }
                    turns += m * translations(operation, row);
                    point[row] = m < 0 ? m + grid[row] : m;
                }
                const double angle = 2 * std::numbers::pi * turns;
                sum += fields(0, 0, point[0], point[1], point[2]) *
                       Complex<double>(Kokkos::cos(angle), Kokkos::sin(angle));
            }
            coefficients(0, 0, g) = scale * sum;
        });
}

}  // namespace

DensitySymmetrizer::DensitySymmetrizer(const DensityGrid& grid,
                                       const std::vector<SymmetryOperation>& operations)
    : grid_(grid),
      inverse_transposes_("amped::DensitySymmetrizer::inverse_transposes", operations.size(), 9),
      translations_("amped::DensitySymmetrizer::translations", operations.size(), 3) {
    if (operations.empty()) {
        throw std::invalid_argument("DensitySymmetrizer: at least the identity is needed");
    }
    std::vector<int> matrices;
    std::vector<double> translations;
    for (const SymmetryOperation& operation : operations) {
        if (!keeps_lattice(grid.basis().cell(), operation.rotation)) {
            throw std::invalid_argument("DensitySymmetrizer: an operation is not of this lattice");
        }
        for (const auto& row : inverse_transpose(operation.rotation)) {
            matrices.insert(matrices.end(), row.begin(), row.end());
        }
        translations.insert(translations.end(), operation.translation.begin(),
                            operation.translation.end());
    }
    copy_from_host(matrices, inverse_transposes_);
    copy_from_host(translations, translations_);
}

void DensitySymmetrizer::symmetrize(const Vector<double>& density) const {
    grid_.load(density, 0);
    grid_.to_reciprocal(1);
    average(grid_.basis(), inverse_transposes_, translations_, grid_.fields(),
            grid_.coefficients());
    grid_.to_real(1);
    fill("clear_density", density, 0.0);
    grid_.add_real_part(0, 1.0, density);
}

}  // namespace amped
