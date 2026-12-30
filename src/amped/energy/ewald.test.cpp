// SPDX-License-Identifier: Apache-2.0
#include "amped/energy/ewald.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <numbers>
#include <vector>

namespace amped::ewald_test {

using Catch::Approx;

namespace {

/// A splitting parameter that balances the two sums for a few atoms.
double balanced_eta(const Cell& cell) {
    return std::sqrt(std::numbers::pi) / std::cbrt(cell.volume());
}

}  // namespace

TEST_CASE("the Ewald energy of rock salt gives its Madelung constant", "[ewald]") {
    // Charges +1 and -1 on a cubic lattice with nearest-neighbour distance d
    // have the energy -M / d per pair of ions, with M = 1.747564594633...
    // (the Madelung constant of the NaCl structure). The cubic cell of edge
    // 2 d holds four pairs.
    const double d = 2.5;
    const Cell cell({{{2 * d, 0, 0}, {0, 2 * d, 0}, {0, 0, 2 * d}}});
    const Atoms atoms({0, 0, 0, 0, 1, 1, 1, 1}, {{0, 0, 0},
                                                 {0, 0.5, 0.5},
                                                 {0.5, 0, 0.5},
                                                 {0.5, 0.5, 0},
                                                 {0.5, 0, 0},
                                                 {0, 0.5, 0},
                                                 {0, 0, 0.5},
                                                 {0.5, 0.5, 0.5}});
    const std::vector<double> charges = {1, 1, 1, 1, -1, -1, -1, -1};

    REQUIRE(ewald_energy(cell, atoms, charges) == Approx(-4 * 1.747564594633 / d).epsilon(1e-11));
}

TEST_CASE("the Ewald energy does not depend on how the sum is split", "[ewald]") {
    // Ions of like charge in a skewed cell, as in a real calculation: the
    // cell is neutral only through the background.
    const Cell cell({{{7.0, 0.4, -0.3}, {0.6, 6.5, 0.5}, {-0.2, 0.7, 8.0}}});
    const Atoms atoms({0, 1, 0}, {{0.1, 0.2, 0.3}, {0.6, 0.55, 0.8}, {0.9, 0.05, 0.45}});
    const std::vector<double> charges = {4, 6, 4};

    const double energy = ewald_energy(cell, atoms, charges);
    REQUIRE(energy < 0);
    for (const double factor : {0.6, 1.7}) {
        REQUIRE(ewald_energy(cell, atoms, charges, factor * balanced_eta(cell)) ==
                Approx(energy).epsilon(1e-11));
    }
}

TEST_CASE("a cubic lattice of equal charges has its known energy", "[ewald]") {
    // Point charges in a uniform background: -2.837297479 Z^2 / (2 L) per ion.
    const double edge = 6.0;
    const Cell cell({{{edge, 0, 0}, {0, edge, 0}, {0, 0, edge}}});
    const Atoms atoms({0}, {{0.3, 0.1, 0.2}});
    REQUIRE(ewald_energy(cell, atoms, {3.0}) ==
            Approx(-2.837297479 * 9 / (2 * edge)).epsilon(1e-9));
}

TEST_CASE("moving an ion by a lattice vector changes nothing", "[ewald]") {
    const Cell cell({{{7.0, 0.4, -0.3}, {0.6, 6.5, 0.5}, {-0.2, 0.7, 8.0}}});
    const std::vector<double> charges = {3, 5};
    const Atoms atoms({0, 1}, {{0.1, 0.2, 0.3}, {0.6, 0.55, 0.8}});
    const Atoms moved({0, 1}, {{1.1, -0.8, 0.3}, {0.6, 0.55, 1.8}});
    const Atoms far_apart({0, 1}, {{10.1, 0.2, -6.7}, {0.6, -7.45, 0.8}});

    const double energy = ewald_energy(cell, atoms, charges);
    REQUIRE(ewald_energy(cell, moved, charges) == Approx(energy).epsilon(1e-11));
    REQUIRE(ewald_energy(cell, far_apart, charges) == Approx(energy).epsilon(1e-11));
}

TEST_CASE("the Ewald energy needs one charge per atom", "[ewald]") {
    const Cell cell({{{5.0, 0, 0}, {0, 5.0, 0}, {0, 0, 5.0}}});
    const Atoms atoms({0}, {{0, 0, 0}});
    REQUIRE_THROWS_AS(ewald_energy(cell, atoms, {1.0, 2.0}), std::invalid_argument);
}

TEST_CASE("two ions at the same place are refused", "[ewald]") {
    const Cell cell({{{5.0, 0, 0}, {0, 5.0, 0}, {0, 0, 5.0}}});
    const Atoms atoms({0, 0}, {{0.2, 0, 0}, {1.2, 0, 0}});
    REQUIRE_THROWS_AS(ewald_energy(cell, atoms, {1.0, 2.0}), std::invalid_argument);
}

}  // namespace amped::ewald_test
