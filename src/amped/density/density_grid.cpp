// SPDX-License-Identifier: Apache-2.0
#include "amped/density/density_grid.hpp"

#include "amped/basis/transfer.hpp"
#include "amped/device/parallel.hpp"

#include <stdexcept>

namespace amped {

namespace {

std::size_t points_of(const GridShape& grid) {
    return static_cast<std::size_t>(grid[0]) * grid[1] * grid[2];
}

void check_field(int field) {
    if (field < 0 || field >= DensityGrid::field_count) {
        throw std::invalid_argument("DensityGrid: no such field");
    }
}

void check_count(int count) {
    if (count < 0 || count > DensityGrid::field_count) {
        throw std::invalid_argument("DensityGrid: there are not so many fields");
    }
}

}  // namespace

DensityGrid::DensityGrid(const Cell& cell, const GridShape& grid, double cutoff)
    : basis_(cell, grid, gamma_point(), cutoff),
      point_count_(points_of(grid)),
      fields_("amped::DensityGrid::fields", 1, field_count, grid[0], grid[1], grid[2]),
      coefficients_("amped::DensityGrid::coefficients", 1, field_count, basis_.size()),
      fft_(field(0)) {}

WaveVectors DensityGrid::wave_vectors() const {
    WaveVectors vectors{.miller = basis_.miller_indices(), .reciprocal = {}};
    const auto& reciprocal = basis_.cell().reciprocal_vectors();
    for (int i = 0; i < 3; ++i) {
        for (int axis = 0; axis < 3; ++axis) vectors.reciprocal[i][axis] = reciprocal[i][axis];
    }
    return vectors;
}

DensityGrid::Fields DensityGrid::field(int number) const {
    const GridShape& grid = basis_.grid();
    return Fields(fields_.data() + number * point_count_, 1, 1, grid[0], grid[1], grid[2]);
}

void DensityGrid::load(const Vector<double>& values, int field) const {
    check_field(field);
    if (values.extent(0) != point_count_) {
        throw std::invalid_argument("DensityGrid: the function does not match the grid");
    }
    const auto points = flattened(fields_);
    for_each(
        "load_field", extents(point_count_),
        AMPED_KERNEL(int point) { points(0, field, point) = Complex<double>(values(point), 0); });
}

void DensityGrid::add_real_part(int field, double factor, const Vector<double>& values) const {
    check_field(field);
    if (values.extent(0) != point_count_) {
        throw std::invalid_argument("DensityGrid: the function does not match the grid");
    }
    const auto points = flattened(fields_);
    for_each(
        "add_real_part", extents(point_count_),
        AMPED_KERNEL(int point) { values(point) += factor * points(0, field, point).real(); });
}

void DensityGrid::to_reciprocal(int count) const {
    check_count(count);
    for (int i = 0; i < count; ++i) fft_.to_reciprocal_unscaled(field(i));
    grid_to_coefficients<double>(basis_, fields_, BatchedFft<double>::inverse_grid_size(fields_),
                                 BandRange{.first = 0, .count = count}, coefficients_);
}

void DensityGrid::to_real(int count) const {
    check_count(count);
    coefficients_to_grid<double>(basis_, coefficients_, BandRange{.first = 0, .count = count},
                                 fields_);
    for (int i = 0; i < count; ++i) fft_.to_real(field(i));
}

}  // namespace amped
