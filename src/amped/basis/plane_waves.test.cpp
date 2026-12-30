// SPDX-License-Identifier: Apache-2.0
#include "amped/basis/plane_waves.hpp"

#include "amped/device/parallel.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace amped::plane_waves_test {

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

namespace {

Cell fcc_cell(double a) {
    const double h = a / 2;
    return Cell({{{0, h, h}, {h, 0, h}, {h, h, 0}}});
}

/// A cell with no symmetry, so that mistakes in one axis cannot cancel.
Cell skewed_cell() {
    return Cell({{{6.1, 0.3, -0.2}, {0.9, 7.4, 0.5}, {-0.4, 1.1, 8.3}}});
}

double kinetic_energy(const Cell& cell, const Vector3& k, int m1, int m2, int m3) {
    const Vector3 k_plus_g = cell.wave_vector({k[0] + m1, k[1] + m2, k[2] + m3});
    return 0.5 * dot(k_plus_g, k_plus_g);
}

/// Counts plane waves by searching a cube of Miller indices far larger than needed.
int brute_force_count(const Cell& cell, const Vector3& k, double cutoff) {
    const int reach = 25;
    int count = 0;
    for (int m1 = -reach; m1 <= reach; ++m1) {
        for (int m2 = -reach; m2 <= reach; ++m2) {
            for (int m3 = -reach; m3 <= reach; ++m3) {
                if (kinetic_energy(cell, k, m1, m2, m3) <= cutoff) ++count;
            }
        }
    }
    return count;
}

}  // namespace

TEST_CASE("the basis holds exactly the plane waves within the cutoff", "[basis][plane_waves]") {
    const Cell cell = skewed_cell();
    const double cutoff = 6.0;
    const KPoints kpoints = monkhorst_pack({2, 2, 1}, {1, 0, 1});
    const PlaneWaveBasis basis(cell, fft_grid_for(cell, 4 * cutoff), kpoints, cutoff);

    int largest = 0;
    for (int k = 0; k < kpoints.count(); ++k) {
        const int expected = brute_force_count(cell, kpoints.fractional[k], cutoff);
        REQUIRE(basis.counts()[k] == expected);
        largest = std::max(largest, expected);
    }
    REQUIRE(basis.size() == largest);
}

TEST_CASE("the tables describe each plane wave consistently", "[basis][plane_waves]") {
    const Cell cell = skewed_cell();
    const double cutoff = 5.0;
    const KPoints kpoints = monkhorst_pack({2, 1, 2}, {1, 1, 0});
    const GridShape grid = fft_grid_for(cell, 4 * cutoff);
    const PlaneWaveBasis basis(cell, grid, kpoints, cutoff);

    const auto grid_index = host_copy(basis.grid_index());
    const auto energies = host_copy(basis.kinetic_energy());
    const auto miller = host_copy(basis.miller_indices());

    for (int k = 0; k < kpoints.count(); ++k) {
        int previous_index = -1;
        for (int g = 0; g < basis.counts()[k]; ++g) {
            const int m1 = miller(k, g, 0);
            const int m2 = miller(k, g, 1);
            const int m3 = miller(k, g, 2);

            const double expected = kinetic_energy(cell, kpoints.fractional[k], m1, m2, m3);
            REQUIRE_THAT(energies(k, g), WithinAbs(expected, 1e-13));
            REQUIRE(energies(k, g) <= cutoff);

            // Negative Miller indices wrap around to the upper end of each axis.
            const int x = (m1 + grid[0]) % grid[0];
            const int y = (m2 + grid[1]) % grid[1];
            const int z = (m3 + grid[2]) % grid[2];
            REQUIRE(grid_index(k, g) == (x * grid[1] + y) * grid[2] + z);

            // Grid order: strictly increasing, which also rules out duplicates.
            REQUIRE(grid_index(k, g) > previous_index);
            previous_index = grid_index(k, g);
        }
    }
}

TEST_CASE("shorter lists are padded at the end", "[basis][plane_waves]") {
    const Cell cell = skewed_cell();
    const double cutoff = 5.0;
    const KPoints kpoints = monkhorst_pack({2, 2, 2});
    const PlaneWaveBasis basis(cell, fft_grid_for(cell, 4 * cutoff), kpoints, cutoff);

    const auto grid_index = host_copy(basis.grid_index());
    const auto energies = host_copy(basis.kinetic_energy());

    int padded_entries = 0;
    for (int k = 0; k < kpoints.count(); ++k) {
        for (int g = basis.counts()[k]; g < basis.size(); ++g) {
            REQUIRE(grid_index(k, g) == PlaneWaveBasis::padding);
            REQUIRE(energies(k, g) == 0.0);
            ++padded_entries;
        }
    }
    // The test is only meaningful if the k-points really differ in size.
    REQUIRE(padded_entries > 0);
}

TEST_CASE("the number of plane waves approaches the volume of the cutoff sphere",
          "[basis][plane_waves]") {
    // N ~ volume * k_max^3 / (6 pi^2), the number of reciprocal lattice points
    // inside a sphere of radius k_max.
    const Cell cell = fcc_cell(10.2);
    const double cutoff = 40.0;
    const PlaneWaveBasis basis(cell, fft_grid_for(cell, 4 * cutoff), gamma_point(), cutoff);

    const double k_max = std::sqrt(2 * cutoff);
    const double estimate =
        cell.volume() * k_max * k_max * k_max / (6 * std::numbers::pi * std::numbers::pi);
    REQUIRE_THAT(static_cast<double>(basis.size()), WithinRel(estimate, 0.02));
}

TEST_CASE("at the Gamma point the plane waves come in +G, -G pairs", "[basis][plane_waves]") {
    const Cell cell = fcc_cell(10.2);
    const PlaneWaveBasis basis(cell, fft_grid_for(cell, 48.0), gamma_point(), 12.0);

    // G = 0 is its own partner, so the count is odd.
    REQUIRE(basis.size() % 2 == 1);
    const auto grid_index = host_copy(basis.grid_index());
    REQUIRE(grid_index(0, 0) == 0);
}

TEST_CASE("a cutoff exactly at a group of equivalent plane waves takes all of them",
          "[basis][plane_waves]") {
    // The energies of equivalent plane waves differ by rounding, in a way that
    // depends on the lattice constant, so many are tried.
    for (int step = 0; step < 40; ++step) {
        const double a = 5 + 0.15 * step;
        const Cell cell({{{a, 0, 0}, {0, a, 0}, {0, 0, a}}});
        const double cutoff = kinetic_energy(cell, {0, 0, 0}, 3, 0, 0);
        const PlaneWaveBasis basis(cell, fft_grid_for(cell, cutoff), gamma_point(), cutoff);

        // The number of integer triples with m1^2 + m2^2 + m3^2 <= 9. The last
        // group holds the 30 permutations and signs of (3, 0, 0) and (2, 2, 1).
        REQUIRE(basis.size() == 123);
    }
}

TEST_CASE("a grid too small for the cutoff is rejected", "[basis][plane_waves]") {
    const Cell cell = fcc_cell(10.2);
    REQUIRE_THROWS_AS(PlaneWaveBasis(cell, {8, 8, 8}, gamma_point(), 12.0), std::invalid_argument);
    REQUIRE_THROWS_AS(PlaneWaveBasis(cell, {20, 20, 20}, gamma_point(), -1.0),
                      std::invalid_argument);
}

TEST_CASE("grids and k-points that make no sense are rejected", "[basis][plane_waves]") {
    const Cell cell = fcc_cell(10.2);
    const double cutoff = 12.0;
    const GridShape grid = fft_grid_for(cell, 4 * cutoff);
    const auto make = [&](const GridShape& shape, const KPoints& kpoints, double energy) {
        return PlaneWaveBasis(cell, shape, kpoints, energy);
    };
    REQUIRE_THROWS_AS(make({0, 0, 0}, gamma_point(), 1e-3), std::invalid_argument);
    REQUIRE_THROWS_AS(make({2000, 2000, 2000}, gamma_point(), cutoff), std::invalid_argument);

    const KPoints without_weight{.fractional = {{0, 0, 0}}, .weights = {}};
    REQUIRE_THROWS_AS(make(grid, without_weight, cutoff), std::invalid_argument);

    // So low a cutoff that no k + G lies within it.
    const KPoints zone_boundary{.fractional = {{0.5, 0.5, 0.5}}, .weights = {1}};
    REQUIRE_THROWS_AS(make(grid, zone_boundary, 1e-3), std::invalid_argument);
}

TEST_CASE("a left-handed cell and k-points far out are handled", "[basis][plane_waves]") {
    const Cell cell({{{0.9, 7.4, 0.5}, {6.1, 0.3, -0.2}, {-0.4, 1.1, 8.3}}});
    const double cutoff = 6.0;
    const KPoints kpoints{.fractional = {{0.2, -0.4, 0.5}, {1.3, 0, -2.1}}, .weights = {0.5, 0.5}};

    // The second k-point needs a larger grid than the density.
    const PlaneWaveBasis basis(cell, {48, 48, 48}, kpoints, cutoff);
    REQUIRE(basis.counts()[0] == brute_force_count(cell, kpoints.fractional[0], cutoff));
    REQUIRE(basis.counts()[1] == brute_force_count(cell, kpoints.fractional[1], cutoff));
}

namespace {

/// The smallest grid with at least `minimum` points along each axis that Quantum
/// ESPRESSO accepts. It allows the factors 2, 3 and 5, but not 7 as AMPED does.
GridShape quantum_espresso_grid(const GridShape& minimum) {
    GridShape grid = minimum;
    for (int& size : grid) {
        while (!is_fft_friendly(size) || size % 7 == 0) ++size;
    }
    return grid;
}

/// What pw.x of Quantum ESPRESSO reports for a cell. Its cutoffs are in rydberg,
/// half a hartree each, and the one for the density is four times the other.
struct QuantumEspressoReport {
    double wave_cutoff_rydberg;
    GridShape fft_dimensions;
    int density_plane_waves;
    std::vector<int> plane_waves_by_size;  ///< of every k-point, in ascending order
};

void require_same_basis(const Cell& cell, const KPoints& kpoints,
                        const QuantumEspressoReport& expected) {
    const double cutoff = expected.wave_cutoff_rydberg / 2;
    const GridShape grid = quantum_espresso_grid(minimum_grid_for(cell, 4 * cutoff));
    REQUIRE(grid == expected.fft_dimensions);

    const PlaneWaveBasis density_basis(cell, grid, gamma_point(), 4 * cutoff);
    REQUIRE(density_basis.size() == expected.density_plane_waves);

    const PlaneWaveBasis basis(cell, grid, kpoints, cutoff);
    std::vector<int> counts = basis.counts();
    std::ranges::sort(counts);
    REQUIRE(counts == expected.plane_waves_by_size);
}

}  // namespace

// The runs of pw.x use every point of the k-point grid (nosym and noinv).

TEST_CASE("the basis of fcc silicon matches Quantum ESPRESSO", "[basis][plane_waves][validation]") {
    const double h = 10.2 / 2;
    const Cell cell({{{-h, 0, h}, {0, h, h}, {-h, h, 0}}});  // ibrav = 2
    require_same_basis(cell, monkhorst_pack({2, 2, 2}),
                       {.wave_cutoff_rydberg = 25,
                        .fft_dimensions = {24, 24, 24},
                        .density_plane_waves = 4477,
                        .plane_waves_by_size = {537, 556, 556, 556, 568, 568, 568, 568}});
}

TEST_CASE("the basis of a cell without symmetry matches Quantum ESPRESSO",
          "[basis][plane_waves][validation]") {
    // pw.x 7.6.
    require_same_basis(skewed_cell(), monkhorst_pack({2, 2, 1}, {1, 0, 1}),
                       {.wave_cutoff_rydberg = 24,
                        .fft_dimensions = {20, 24, 27},
                        .density_plane_waves = 5863,
                        .plane_waves_by_size = {721, 721, 722, 722}});
}

TEST_CASE("the basis of a hexagonal cell matches Quantum ESPRESSO",
          "[basis][plane_waves][validation]") {
    // pw.x 7.6.
    const double a = 7.3;
    const Cell cell({{{a, 0, 0}, {-a / 2, a * std::numbers::sqrt3 / 2, 0}, {0, 0, 11.8}}});
    require_same_basis(cell, monkhorst_pack({3, 2, 2}, {0, 0, 1}),
                       {.wave_cutoff_rydberg = 30,
                        .fft_dimensions = {25, 25, 45},
                        .density_plane_waves = 12059,
                        .plane_waves_by_size = {1505, 1505, 1505, 1505, 1512, 1512, 1514, 1514,
                                                1514, 1514, 1521, 1521}});
}

TEST_CASE("the basis of a very skewed cell matches Quantum ESPRESSO",
          "[basis][plane_waves][validation]") {
    // pw.x 7.6. The first lattice vector is so far from orthogonal to the others that
    // the largest Miller index stays below the bound from its length, which would
    // give 45 points along it.
    const Cell cell({{{8, 0, 0}, {7, 3, 0}, {6, 2, 4}}});
    const KPoints kpoints{.fractional = {{0, 0, 0}, {0.5, 0.25, -0.25}}, .weights = {0.5, 0.5}};
    require_same_basis(cell, kpoints,
                       {.wave_cutoff_rydberg = 62,
                        .fft_dimensions = {40, 40, 40},
                        .density_plane_waves = 6341,
                        .plane_waves_by_size = {785, 799}});
}

}  // namespace amped::plane_waves_test
