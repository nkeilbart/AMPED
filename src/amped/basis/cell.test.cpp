// SPDX-License-Identifier: Apache-2.0
#include "amped/basis/cell.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <numbers>
#include <stdexcept>

namespace amped::cell_test {

using Catch::Matchers::WithinAbs;

namespace {

/// The primitive cell of a face-centred cubic lattice with cube edge `a`.
Matrix3 fcc_vectors(double a) {
    const double h = a / 2;
    return {{{0, h, h}, {h, 0, h}, {h, h, 0}}};
}

void require_reciprocal_relation(const Cell& cell) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const double expected = (i == j) ? 2 * std::numbers::pi : 0.0;
            const double product = dot(cell.lattice_vectors()[i], cell.reciprocal_vectors()[j]);
            REQUIRE_THAT(product, WithinAbs(expected, 1e-13));
        }
    }
}

}  // namespace

TEST_CASE("a cubic cell has the textbook volume and reciprocal vectors", "[basis][cell]") {
    const double a = 7.5;
    const Cell cell({{{a, 0, 0}, {0, a, 0}, {0, 0, a}}});

    REQUIRE_THAT(cell.volume(), WithinAbs(a * a * a, 1e-12));
    REQUIRE_THAT(cell.reciprocal_vectors()[0][0], WithinAbs(2 * std::numbers::pi / a, 1e-14));
    require_reciprocal_relation(cell);
}

TEST_CASE("an fcc cell has a quarter of the cube volume", "[basis][cell]") {
    const double a = 10.2;
    const Cell cell(fcc_vectors(a));

    REQUIRE_THAT(cell.volume(), WithinAbs(a * a * a / 4, 1e-11));
    require_reciprocal_relation(cell);
}

TEST_CASE("a left-handed cell has a positive volume", "[basis][cell]") {
    const Cell cell({{{0, 4, 0}, {3, 0, 0}, {0.5, 0.25, 5}}});

    REQUIRE_THAT(cell.volume(), WithinAbs(60.0, 1e-12));
    require_reciprocal_relation(cell);
}

TEST_CASE("wave_vector combines the reciprocal vectors", "[basis][cell]") {
    const Cell cell(fcc_vectors(10.2));
    const Vector3 k = cell.wave_vector({0.5, -0.25, 0.125});

    // k . a_i recovers 2 pi times the fractional coordinate.
    REQUIRE_THAT(dot(k, cell.lattice_vectors()[0]), WithinAbs(2 * std::numbers::pi * 0.5, 1e-13));
    REQUIRE_THAT(dot(k, cell.lattice_vectors()[1]), WithinAbs(2 * std::numbers::pi * -0.25, 1e-13));
    REQUIRE_THAT(dot(k, cell.lattice_vectors()[2]), WithinAbs(2 * std::numbers::pi * 0.125, 1e-13));
}

TEST_CASE("vectors that lie in a plane are rejected", "[basis][cell]") {
    REQUIRE_THROWS_AS(Cell({{{1, 0, 0}, {0, 1, 0}, {1, 1, 0}}}), std::invalid_argument);
}

}  // namespace amped::cell_test
