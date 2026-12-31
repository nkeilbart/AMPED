// SPDX-License-Identifier: Apache-2.0
#include "amped/basis/plane_waves.hpp"

#include "amped/basis/cutoff.hpp"
#include "amped/device/parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace amped {

namespace {

/// One plane wave of one k-point.
struct PlaneWave {
    std::array<int, 3> miller;
    double kinetic_energy;
    int grid_index;
};

void require_valid(const GridShape& grid, const KPoints& kpoints, double cutoff) {
    const auto require = [](bool condition, const char* message) {
        if (!condition) throw std::invalid_argument(std::string("PlaneWaveBasis: ") + message);
    };
    require(cutoff > 0, "the cutoff must be positive");
    require(kpoints.count() > 0, "no k-points were given");
    require(kpoints.weights.size() == kpoints.fractional.size(), "each k-point needs one weight");
    require(std::ranges::all_of(grid, [](int points) { return points > 0; }),
            "the grid needs at least one point along each axis");
    const double points = static_cast<double>(grid[0]) * grid[1] * grid[2];
    require(points <= std::numeric_limits<int>::max(),
            "the grid has more points than an int can count");
}

/// The largest |m_i| that any plane wave within the cutoff can have.
///
/// (k + G) . a_i = 2 pi (f_i + m_i), where f is the fractional k-point, so
/// |m_i| <= |k + G| |a_i| / (2 pi) + |f_i|.
std::array<int, 3> search_range(const Cell& cell, const Vector3& fractional_k, double cutoff) {
    const double largest_wave_vector = std::sqrt(2 * bounding_cutoff(cutoff));
    std::array<int, 3> range{};
    for (int axis = 0; axis < 3; ++axis) {
        const double lattice_length = norm(cell.lattice_vectors()[axis]);
        const double bound = largest_wave_vector * lattice_length / (2 * std::numbers::pi) +
                             std::abs(fractional_k[axis]);
        range[axis] = static_cast<int>(std::ceil(bound));
    }
    return range;
}

/// The position along one grid axis of Miller index m: negative indices wrap
/// around to the upper half of the axis.
int wrapped(int m, int points) {
    return (m >= 0) ? m : m + points;
}

int grid_index_of(const std::array<int, 3>& miller, const GridShape& grid) {
    const int x = wrapped(miller[0], grid[0]);
    const int y = wrapped(miller[1], grid[1]);
    const int z = wrapped(miller[2], grid[2]);
    return (x * grid[1] + y) * grid[2] + z;
}

bool fits_on_grid(const std::array<int, 3>& miller, const GridShape& grid) {
    const GridShape largest = largest_miller_index(grid);
    return std::abs(miller[0]) <= largest[0] && std::abs(miller[1]) <= largest[1] &&
           std::abs(miller[2]) <= largest[2];
}

/// The plane waves of one k-point, in grid order.
std::vector<PlaneWave> plane_waves_at(const Cell& cell, const GridShape& grid,
                                      const Vector3& fractional_k, double cutoff) {
    const std::array<int, 3> range = search_range(cell, fractional_k, cutoff);

    std::vector<PlaneWave> plane_waves;
    for (int m1 = -range[0]; m1 <= range[0]; ++m1) {
        for (int m2 = -range[1]; m2 <= range[1]; ++m2) {
            for (int m3 = -range[2]; m3 <= range[2]; ++m3) {
                const Vector3 k_plus_g = cell.wave_vector(
                    {fractional_k[0] + m1, fractional_k[1] + m2, fractional_k[2] + m3});
                const double kinetic_energy = 0.5 * dot(k_plus_g, k_plus_g);
                if (!within_cutoff(kinetic_energy, cutoff)) continue;

                const std::array<int, 3> miller{m1, m2, m3};
                if (!fits_on_grid(miller, grid)) {
                    throw std::invalid_argument(
                        "PlaneWaveBasis: the FFT grid is too small for the cutoff, or a k-point "
                        "lies outside [-1/2, 1/2]");
                }
                plane_waves.push_back({miller, kinetic_energy, grid_index_of(miller, grid)});
            }
        }
    }

    std::ranges::sort(plane_waves, [](const PlaneWave& a, const PlaneWave& b) {
        return a.grid_index < b.grid_index;
    });
    return plane_waves;
}

/// One property of every plane wave as a rectangular table, a row per k-point.
/// Rows shorter than `length` are filled up with `padding`.
template <typename T>
std::vector<T> padded_rows(const std::vector<std::vector<PlaneWave>>& lists, int length,
                           T PlaneWave::* property, T padding) {
    std::vector<T> table;
    table.reserve(lists.size() * length);
    for (std::size_t k = 0; k < lists.size(); ++k) {
        for (const PlaneWave& plane_wave : lists[k]) table.push_back(plane_wave.*property);
        table.resize((k + 1) * length, padding);
    }
    return table;
}

/// The same for the three Miller indices, padded with zeros.
std::vector<int> padded_miller_rows(const std::vector<std::vector<PlaneWave>>& lists, int length) {
    std::vector<int> table;
    table.reserve(3 * lists.size() * length);
    for (std::size_t k = 0; k < lists.size(); ++k) {
        for (const PlaneWave& plane_wave : lists[k]) {
            table.insert(table.end(), plane_wave.miller.begin(), plane_wave.miller.end());
        }
        table.resize(3 * (k + 1) * length, 0);
    }
    return table;
}

}  // namespace

PlaneWaveBasis::PlaneWaveBasis(const Cell& cell, const GridShape& grid, const KPoints& kpoints,
                               double cutoff)
    : cell_(cell), grid_(grid), kpoints_(kpoints), cutoff_(cutoff) {
    require_valid(grid, kpoints, cutoff);

    std::vector<std::vector<PlaneWave>> lists;
    for (const Vector3& fractional_k : kpoints.fractional) {
        lists.push_back(plane_waves_at(cell, grid, fractional_k, cutoff));
        counts_.push_back(static_cast<int>(lists.back().size()));
        if (lists.back().empty()) {
            throw std::invalid_argument(
                "PlaneWaveBasis: a k-point has no plane wave in the cutoff");
        }
    }
    size_ = *std::ranges::max_element(counts_);

    grid_index_ = PlaneWaveTable<int>("grid_index", kpoints.count(), size_);
    kinetic_energy_ = PlaneWaveTable<double>("kinetic_energy", kpoints.count(), size_);
    miller_indices_ = PlaneWaveVectorTable<int>("miller_indices", kpoints.count(), size_, 3);
    copy_from_host(padded_rows(lists, size_, &PlaneWave::grid_index, padding), grid_index_);
    copy_from_host(padded_rows(lists, size_, &PlaneWave::kinetic_energy, 0.0), kinetic_energy_);
    copy_from_host(padded_miller_rows(lists, size_), miller_indices_);
}

}  // namespace amped
