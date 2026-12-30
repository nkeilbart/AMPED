// SPDX-License-Identifier: Apache-2.0
#include "amped/pseudopotential/spherical_harmonics.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace amped::spherical_harmonics_test {

using Catch::Matchers::WithinAbs;

struct Harmonic {
    int l;
    int m;
};

std::vector<Harmonic> all_harmonics() {
    std::vector<Harmonic> harmonics;
    for (int l = 0; l <= 3; ++l) {
        for (int m = -l; m <= l; ++m) harmonics.push_back({l, m});
    }
    return harmonics;
}

/// The integral of Y_a Y_b over the unit sphere by the midpoint rule in
/// cos(theta) and phi, accurate to a few times 1e-4 with this many steps.
double overlap(const Harmonic& a, const Harmonic& b) {
    const int steps = 200;
    double sum = 0;
    for (int i = 0; i < steps; ++i) {
        const double z = -1 + (i + 0.5) * 2.0 / steps;
        const double s = std::sqrt(1 - z * z);
        for (int j = 0; j < steps; ++j) {
            const double phi = (j + 0.5) * 2 * std::numbers::pi / steps;
            const Vector3 direction = {s * std::cos(phi), s * std::sin(phi), z};
            sum += real_spherical_harmonic(a.l, a.m, direction) *
                   real_spherical_harmonic(b.l, b.m, direction);
        }
    }
    return sum * (2.0 / steps) * (2 * std::numbers::pi / steps);
}

double legendre(int l, double x) {
    switch (l) {
        case 0:
            return 1;
        case 1:
            return x;
        case 2:
            return 0.5 * (3 * x * x - 1);
        default:
            return 0.5 * (5 * x * x * x - 3 * x);
    }
}

TEST_CASE("the real spherical harmonics are orthonormal", "[pseudopotential][harmonics]") {
    const std::vector<Harmonic> harmonics = all_harmonics();
    REQUIRE(harmonics.size() == 16);

    for (const Harmonic& a : harmonics) {
        for (const Harmonic& b : harmonics) {
            const double expected = (a.l == b.l && a.m == b.m) ? 1.0 : 0.0;
            REQUIRE_THAT(overlap(a, b), WithinAbs(expected, 1e-3));
        }
    }
}

TEST_CASE("the harmonics of one l obey the addition theorem", "[pseudopotential][harmonics]") {
    // sum_m Y_lm(a) Y_lm(b) = (2l + 1) / (4 pi) * P_l(cos of the angle between a and b).
    const Vector3 a = {0.3, -0.5, 0.8};
    const Vector3 b = {-0.7, 0.2, 0.4};
    const double cosine = dot(a, b) / (norm(a) * norm(b));

    for (int l = 0; l <= 3; ++l) {
        double sum = 0;
        for (int m = -l; m <= l; ++m) {
            sum += real_spherical_harmonic(l, m, a) * real_spherical_harmonic(l, m, b);
        }
        REQUIRE_THAT(sum,
                     WithinAbs((2 * l + 1) / (4 * std::numbers::pi) * legendre(l, cosine), 1e-14));
    }
}

TEST_CASE("the length of the vector does not matter", "[pseudopotential][harmonics]") {
    const Vector3 direction = {0.3, -0.5, 0.8};
    const Vector3 longer = scaled(7.5, direction);

    for (const Harmonic& h : all_harmonics()) {
        REQUIRE_THAT(real_spherical_harmonic(h.l, h.m, longer),
                     WithinAbs(real_spherical_harmonic(h.l, h.m, direction), 1e-14));
    }
}

TEST_CASE("the zero vector gives the limit used for projectors", "[pseudopotential][harmonics]") {
    REQUIRE_THAT(real_spherical_harmonic(0, 0, {0, 0, 0}),
                 WithinAbs(0.5 / std::sqrt(std::numbers::pi), 1e-15));
    REQUIRE(real_spherical_harmonic(2, 1, {0, 0, 0}) == 0.0);
}

TEST_CASE("indices outside the supported range are rejected", "[pseudopotential][harmonics]") {
    REQUIRE_THROWS_AS(real_spherical_harmonic(4, 0, {0, 0, 1}), std::invalid_argument);
    REQUIRE_THROWS_AS(real_spherical_harmonic(1, 2, {0, 0, 1}), std::invalid_argument);
}

}  // namespace amped::spherical_harmonics_test
