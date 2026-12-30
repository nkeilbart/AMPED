// SPDX-License-Identifier: Apache-2.0
#include "amped/basis/kpoints.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace amped::kpoints_test {

using Catch::Matchers::WithinAbs;

namespace {

/// The coordinates along the first axis of a grid that is uniform only there.
std::vector<double> first_axis_coordinates(int divisions, int shift) {
    const KPoints kpoints = monkhorst_pack({divisions, 1, 1}, {shift, 0, 0});
    std::vector<double> coordinates;
    coordinates.reserve(kpoints.fractional.size());
    for (const Vector3& k : kpoints.fractional) coordinates.push_back(k[0]);
    std::ranges::sort(coordinates);
    return coordinates;
}

void require_equal(const std::vector<double>& actual, const std::vector<double>& expected) {
    REQUIRE(actual.size() == expected.size());
    for (std::size_t i = 0; i < actual.size(); ++i) {
        REQUIRE_THAT(actual[i], WithinAbs(expected[i], 1e-15));
    }
}

}  // namespace

TEST_CASE("the grid has one point per division and weights that sum to one", "[basis][kpoints]") {
    const KPoints kpoints = monkhorst_pack({4, 3, 2});

    REQUIRE(kpoints.count() == 24);
    REQUIRE(kpoints.weights.size() == 24);
    const double total = std::accumulate(kpoints.weights.begin(), kpoints.weights.end(), 0.0);
    REQUIRE_THAT(total, WithinAbs(1.0, 1e-14));
}

TEST_CASE("an unshifted grid contains the Gamma point", "[basis][kpoints]") {
    require_equal(first_axis_coordinates(4, 0), {-0.25, 0.0, 0.25, 0.5});
    require_equal(first_axis_coordinates(3, 0), {-1.0 / 3, 0.0, 1.0 / 3});
}

TEST_CASE("a shifted grid is moved by half a step", "[basis][kpoints]") {
    require_equal(first_axis_coordinates(4, 1), {-0.375, -0.125, 0.125, 0.375});
    require_equal(first_axis_coordinates(3, 1), {-1.0 / 6, 1.0 / 6, 0.5});
}

TEST_CASE("the grid matches the formula of Monkhorst and Pack", "[basis][kpoints]") {
    // u_r = (2r - q - 1) / (2q) for r = 1 ... q.
    for (const int q : {1, 2, 3, 4, 5, 6}) {
        std::vector<double> expected;
        for (int r = 1; r <= q; ++r) expected.push_back((2.0 * r - q - 1) / (2.0 * q));

        const int shift = (q % 2 == 0) ? 1 : 0;
        require_equal(first_axis_coordinates(q, shift), expected);
    }
}

TEST_CASE("gamma_point is a single point at the origin with unit weight", "[basis][kpoints]") {
    const KPoints kpoints = gamma_point();

    REQUIRE(kpoints.count() == 1);
    REQUIRE(kpoints.fractional[0] == Vector3{0, 0, 0});
    REQUIRE(kpoints.weights[0] == 1.0);
}

TEST_CASE("invalid divisions and shifts are rejected", "[basis][kpoints]") {
    REQUIRE_THROWS_AS(monkhorst_pack({0, 1, 1}), std::invalid_argument);
    REQUIRE_THROWS_AS(monkhorst_pack({2, 2, 2}, {0, 2, 0}), std::invalid_argument);
}

}  // namespace amped::kpoints_test
