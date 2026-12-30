// SPDX-License-Identifier: Apache-2.0
#include "amped/symmetry/density_symmetrizer.hpp"

#include "amped/basis/fft_grid.hpp"
#include "amped/device/allocation_counter.hpp"
#include "amped/device/parallel.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace amped::density_symmetrizer_test {

using Catch::Approx;

namespace {

Cell cubic_cell(double a) {
    return Cell{{{{a, 0.0, 0.0}, {0.0, a, 0.0}, {0.0, 0.0, a}}}};
}

/// The primitive cell of the face-centred cubic lattice with cube edge a.
Cell fcc_cell(double a) {
    const double h = a / 2;
    return Cell{{{{0.0, h, h}, {h, 0.0, h}, {h, h, 0.0}}}};
}

/// The two atoms of the diamond structure.
Atoms diamond_atoms() {
    return Atoms{{0, 0}, {{0.0, 0.0, 0.0}, {0.25, 0.25, 0.25}}};
}

/// A function on the grid without any symmetry.
Vector<double> uneven_function(const GridShape& grid) {
    std::vector<double> values;
    for (int x = 0; x < grid[0]; ++x) {
        for (int y = 0; y < grid[1]; ++y) {
            for (int z = 0; z < grid[2]; ++z) {
                values.push_back(1.0 + 0.3 * std::sin(0.7 * x + 1.3 * y) +
                                 0.2 * std::cos(0.4 * z - 0.9 * x * y));
            }
        }
    }
    Vector<double> function("function", values.size());
    copy_from_host(values, function);
    return function;
}

}  // namespace

TEST_CASE("a symmetrized density is unchanged by symmetrizing again", "[symmetry]") {
    const double cutoff = 6.0;
    const Cell cell = fcc_cell(10.2);
    const GridShape shape = fft_grid_for(cell, 4 * cutoff);
    const DensityGrid grid(cell, shape, 4 * cutoff);
    const DensitySymmetrizer symmetrizer(grid, find_symmetries(cell, diamond_atoms()));

    const Vector<double> density = uneven_function(shape);
    const auto before = host_copy(density);
    symmetrizer.symmetrize(density);
    const auto once = host_copy(density);
    symmetrizer.symmetrize(density);
    const auto twice = host_copy(density);

    double sum_before = 0;
    double sum_once = 0;
    double changed = 0;
    for (std::size_t point = 0; point < before.extent(0); ++point) {
        sum_before += before(point);
        sum_once += once(point);
        changed = std::max(changed, std::abs(once(point) - before(point)));
        REQUIRE(twice(point) == Approx(once(point)).margin(1e-12));
    }
    // The average keeps the number of electrons, and it did change something.
    REQUIRE(sum_once == Approx(sum_before).epsilon(1e-12));
    REQUIRE(changed > 0.01);
}

TEST_CASE("a symmetrized density has the symmetry of the cube", "[symmetry]") {
    const double cutoff = 6.0;
    const Cell cell = cubic_cell(8.0);
    const GridShape shape = fft_grid_for(cell, 4 * cutoff);
    REQUIRE(shape[0] == shape[1]);
    REQUIRE(shape[1] == shape[2]);
    const int n = shape[0];
    const DensityGrid grid(cell, shape, 4 * cutoff);
    const Atoms atom{{0}, {{0.0, 0.0, 0.0}}};
    const DensitySymmetrizer symmetrizer(grid, find_symmetries(cell, atom));

    const Vector<double> density = uneven_function(shape);
    symmetrizer.symmetrize(density);
    const auto values = host_copy(density);
    const auto at = [&](int x, int y, int z) {
        return values((static_cast<std::size_t>((x + n) % n) * n + (y + n) % n) * n + (z + n) % n);
    };
    // A quarter turn about z, a mirror, the inversion and a cyclic exchange
    // of the axes all map the grid onto itself.
    for (int x = 0; x < n; x += 3) {
        for (int y = 0; y < n; y += 2) {
            for (int z = 0; z < n; z += 5) {
                REQUIRE(at(-y, x, z) == Approx(at(x, y, z)).margin(1e-12));
                REQUIRE(at(x, y, -z) == Approx(at(x, y, z)).margin(1e-12));
                REQUIRE(at(-x, -y, -z) == Approx(at(x, y, z)).margin(1e-12));
                REQUIRE(at(y, z, x) == Approx(at(x, y, z)).margin(1e-12));
            }
        }
    }
}

TEST_CASE("the average agrees with moving every point by hand", "[symmetry]") {
    // A density of a few waves is known at every point, also where the operations put points
    // of the grid between grid points: the quarter translations of diamond do so if the grid
    // is not divisible by four.
    const Cell cell = fcc_cell(10.2);
    const double cutoff = 6.0;
    const GridShape shape = {15, 15, 15};
    const DensityGrid grid(cell, shape, cutoff);
    const auto operations = find_symmetries(cell, diamond_atoms());
    const auto density_at = [](const Vector3& f) {
        constexpr double two_pi = 2 * std::numbers::pi;
        return 1.0 + 0.3 * std::cos(two_pi * f[0] + 0.4) +
               0.2 * std::cos(two_pi * (f[1] - 2 * f[2]) + 1.1) +
               0.1 * std::cos(two_pi * (2 * f[0] + f[1] + f[2]) + 2.0);
    };
    const auto position = [&](int x, int y, int z) {
        return Vector3{static_cast<double>(x) / shape[0], static_cast<double>(y) / shape[1],
                       static_cast<double>(z) / shape[2]};
    };
    std::vector<double> values;
    std::vector<double> expected;
    for (int x = 0; x < shape[0]; ++x) {
        for (int y = 0; y < shape[1]; ++y) {
            for (int z = 0; z < shape[2]; ++z) {
                values.push_back(density_at(position(x, y, z)));
                double sum = 0;
                for (const SymmetryOperation& operation : operations) {
                    sum += density_at(transformed(operation, position(x, y, z)));
                }
                expected.push_back(sum / static_cast<double>(operations.size()));
            }
        }
    }
    const Vector<double> density("density", values.size());
    copy_from_host(values, density);
    DensitySymmetrizer(grid, operations).symmetrize(density);
    const auto found = host_copy(density);
    double largest = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        largest = std::max(largest, std::abs(found(i) - expected[i]));
    }
    REQUIRE(largest < 1e-13);
}

TEST_CASE("symmetrizing does not allocate, and needs operations of the lattice", "[symmetry]") {
    const Cell cell = cubic_cell(8.0);
    const DensityGrid grid(cell, fft_grid_for(cell, 6.0), 6.0);
    const DensitySymmetrizer symmetrizer(grid, lattice_symmetries(cell));
    const Vector<double> density("density", grid.point_count());
    AllocationCounter counter;
    symmetrizer.symmetrize(density);
    REQUIRE(counter.allocations() == 0);
    REQUIRE(counter.deep_copies() == 0);

    REQUIRE_THROWS_AS(DensitySymmetrizer(grid, {}), std::invalid_argument);
    const SymmetryOperation stretch{.rotation = {{{2, 0, 0}, {0, 1, 0}, {0, 0, 1}}}};
    REQUIRE_THROWS_AS(DensitySymmetrizer(grid, {stretch}), std::invalid_argument);
}

}  // namespace amped::density_symmetrizer_test
