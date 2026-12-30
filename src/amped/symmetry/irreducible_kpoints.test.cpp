// SPDX-License-Identifier: Apache-2.0
#include "amped/symmetry/irreducible_kpoints.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <numeric>
#include <stdexcept>
#include <vector>

namespace amped::irreducible_kpoints_test {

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

double total_weight(const KPoints& kpoints) {
    return std::accumulate(kpoints.weights.begin(), kpoints.weights.end(), 0.0);
}

}  // namespace

TEST_CASE("k-point grids reduce to the known number of points", "[symmetry]") {
    const auto cubic = find_symmetries(cubic_cell(7.0), Atoms{{0}, {{}}});
    const KPoints cubic_2 = irreducible_kpoints(monkhorst_pack({2, 2, 2}), cubic);
    const KPoints cubic_4 = irreducible_kpoints(monkhorst_pack({4, 4, 4}), cubic);
    REQUIRE(cubic_2.count() == 4);
    REQUIRE(cubic_4.count() == 10);
    REQUIRE(total_weight(cubic_4) == Approx(1.0));
    // The first point is Gamma, which is its own image: one point of 64.
    REQUIRE(cubic_4.weights.front() == Approx(1.0 / 64));

    const auto diamond = find_symmetries(fcc_cell(10.2), diamond_atoms());
    const KPoints fcc_2 = irreducible_kpoints(monkhorst_pack({2, 2, 2}), diamond);
    const KPoints fcc_4 = irreducible_kpoints(monkhorst_pack({4, 4, 4}), diamond);
    // Gamma, the four L points and the three X points.
    REQUIRE(fcc_2.count() == 3);
    REQUIRE(fcc_2.weights == std::vector<double>{1.0 / 8, 4.0 / 8, 3.0 / 8});
    REQUIRE(fcc_4.count() == 8);
    REQUIRE(total_weight(fcc_4) == Approx(1.0));
}

TEST_CASE("time reversal alone pairs k with -k", "[symmetry]") {
    const std::vector<SymmetryOperation> identity(1);
    const KPoints grid = monkhorst_pack({3, 3, 3});
    REQUIRE(irreducible_kpoints(grid, identity, false).count() == 27);
    // Gamma is its own partner; the other 26 points form 13 pairs.
    REQUIRE(irreducible_kpoints(grid, identity, true).count() == 14);
}

TEST_CASE("images are found across the edges of the boxes and of the cell", "[symmetry]") {
    const std::vector<SymmetryOperation> identity(1);
    const double tiny = 1e-12;
    KPoints kpoints;
    kpoints.fractional = {{0, 0, 0},
                          {1 - tiny, tiny, -tiny},
                          {0.25, 0.25, 0.25},
                          {0.25 - 3e-9, 0.25, 0.25 - 3e-9},
                          {0.25, 0.25 + 3e-9, 0.25}};
    kpoints.weights.assign(5, 0.2);
    const KPoints reduced = irreducible_kpoints(kpoints, identity, false);
    REQUIRE(reduced.count() == 2);
    REQUIRE(reduced.weights[0] == Approx(0.4));
    REQUIRE(reduced.weights[1] == Approx(0.6));
}

TEST_CASE("a tolerance that makes no sense for k-points is refused", "[symmetry]") {
    const std::vector<SymmetryOperation> identity(1);
    REQUIRE_THROWS_AS(irreducible_kpoints(gamma_point(), identity, true, -1e-8),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(irreducible_kpoints(gamma_point(), identity, true, 0.1),
                      std::invalid_argument);
}

}  // namespace amped::irreducible_kpoints_test
