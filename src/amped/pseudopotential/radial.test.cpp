// SPDX-License-Identifier: Apache-2.0
#include "amped/pseudopotential/radial.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace amped::radial_test {

using Catch::Matchers::WithinAbs;
using Catch::Matchers::WithinRel;

/// A uniform mesh from 0 to `end` with `points` points, and its weights.
struct Mesh {
    std::vector<double> radius;
    std::vector<double> weight;

    Mesh(double end, int points) {
        const double step = end / (points - 1);
        for (int i = 0; i < points; ++i) radius.push_back(i * step);
        weight.assign(points, step);
    }

    template <typename Function>
    [[nodiscard]] std::vector<double> sample(Function&& function) const {
        std::vector<double> values;
        values.reserve(radius.size());
        for (const double r : radius) values.push_back(function(r));
        return values;
    }
};

TEST_CASE("Simpson's rule is exact for cubic polynomials", "[pseudopotential][radial]") {
    const Mesh mesh(2.0, 11);
    const auto cubic = mesh.sample([](double r) { return 4 * r * r * r - 3 * r * r + 1; });

    // Integral from 0 to 2 of 4 r^3 - 3 r^2 + 1 is 16 - 8 + 2.
    REQUIRE_THAT(integrate(cubic, mesh.weight), WithinAbs(10.0, 1e-13));
}

TEST_CASE("integration handles an even number of points", "[pseudopotential][radial]") {
    const Mesh mesh(1.0, 1000);
    const auto values = mesh.sample([](double r) { return std::exp(r); });

    REQUIRE_THAT(integrate(values, mesh.weight), WithinAbs(std::numbers::e - 1, 1e-11));
}

TEST_CASE("an even number of points keeps the order of Simpson's rule",
          "[pseudopotential][radial]") {
    const Mesh mesh(2.0, 12);
    const auto parabola = mesh.sample([](double r) { return 3 * r * r - 2 * r + 1; });
    REQUIRE_THAT(integrate(parabola, mesh.weight), WithinAbs(6.0, 1e-13));

    // Two points alone are joined by a straight line.
    const std::vector<double> line = {1.0, 3.0};
    const std::vector<double> weight = {0.5, 0.5};
    REQUIRE_THAT(integrate(line, weight), WithinAbs(1.0, 1e-14));
}

TEST_CASE("integrals of far-reaching functions end at ten bohr", "[pseudopotential][radial]") {
    REQUIRE(far_integration_points(Mesh(20.0, 2001).radius) == 1001);
    REQUIRE(far_integration_points(Mesh(20.0, 1000).radius) == 501);
    // A mesh that ends before is used whole, but for a point if their number is even.
    REQUIRE(far_integration_points(Mesh(8.0, 801).radius) == 801);
    REQUIRE(far_integration_points(Mesh(8.0, 800).radius) == 799);
}

TEST_CASE("integration uses the weights of a nonuniform mesh", "[pseudopotential][radial]") {
    // r = exp(x) on a uniform mesh in x from 0 to 1: dr/di = r * dx.
    const int points = 201;
    const double dx = 1.0 / (points - 1);
    std::vector<double> integrand;
    std::vector<double> weight;
    for (int i = 0; i < points; ++i) {
        const double r = std::exp(i * dx);
        integrand.push_back(r * r);
        weight.push_back(r * dx);
    }

    // Integral of r^2 from 1 to e.
    REQUIRE_THAT(integrate(integrand, weight),
                 WithinAbs((std::pow(std::numbers::e, 3) - 1) / 3, 1e-7));
}

TEST_CASE("spherical Bessel functions match tabulated values", "[pseudopotential][radial]") {
    // Abramowitz and Stegun, Handbook of Mathematical Functions, table 10.1.
    REQUIRE_THAT(spherical_bessel(0, 1.0), WithinAbs(0.841470984807897, 1e-14));
    REQUIRE_THAT(spherical_bessel(1, 1.0), WithinAbs(0.301168678939757, 1e-14));
    REQUIRE_THAT(spherical_bessel(2, 1.0), WithinAbs(0.062035052011374, 1e-14));
    REQUIRE_THAT(spherical_bessel(3, 1.0), WithinAbs(0.009006581117112, 1e-14));

    REQUIRE(spherical_bessel(0, 0.0) == 1.0);
    REQUIRE(spherical_bessel(1, 0.0) == 0.0);
    REQUIRE(spherical_bessel(3, 0.0) == 0.0);
}

TEST_CASE("spherical Bessel functions obey their recurrence", "[pseudopotential][radial]") {
    // j_(l-1)(x) + j_(l+1)(x) = (2l + 1) j_l(x) / x, across the switch from
    // the power series to the closed form.
    for (const double x : {1e-3, 0.3, 0.999, 1.001, 2.0, 2.999, 3.001, 3.999, 4.001, 25.0, 300.0}) {
        for (const int l : {1, 2}) {
            const double left = spherical_bessel(l - 1, x) + spherical_bessel(l + 1, x);
            const double right = (2 * l + 1) * spherical_bessel(l, x) / x;
            REQUIRE_THAT(left, WithinAbs(right, 1e-13 * (1 + std::abs(right))));
        }
    }
}

TEST_CASE("the Bessel transform of a Gaussian is a Gaussian", "[pseudopotential][radial]") {
    // Integral of r^(l+2) exp(-r^2 / 2 s^2) j_l(q r) dr
    //   = sqrt(pi/2) s^(2l+3) q^l exp(-q^2 s^2 / 2).
    const double s = 0.6;
    const Mesh mesh(9.0, 1801);

    for (const int l : {0, 1, 2, 3}) {
        const auto g = mesh.sample(
            [&](double r) { return std::pow(r, l + 2) * std::exp(-r * r / (2 * s * s)); });
        for (const double q : {0.0, 0.4, 1.7, 5.0}) {
            const double expected = std::sqrt(std::numbers::pi / 2) * std::pow(s, 2 * l + 3) *
                                    std::pow(q, l) * std::exp(-q * q * s * s / 2);
            const double actual = bessel_transform(l, q, mesh.radius, mesh.weight, g);
            REQUIRE_THAT(actual, WithinAbs(expected, 1e-10));
        }
    }
}

TEST_CASE("a radial table reproduces a smooth function", "[pseudopotential][radial]") {
    const auto function = [](double q) { return std::exp(-0.5 * q * q) * std::cos(3 * q); };
    const RadialTable table(function, 8.0);

    for (const double q : {0.0, 0.004, 0.01, 0.123456, 3.3333, 7.9999, 8.0}) {
        REQUIRE_THAT(table(q), WithinAbs(function(q), 1e-9));
    }
}

TEST_CASE("a radial table refuses values outside its range", "[pseudopotential][radial]") {
    const RadialTable table([](double q) { return q; }, 2.0);

    REQUIRE_THROWS_AS(table(-0.1), std::out_of_range);
    REQUIRE_THROWS_AS(table(2.001), std::out_of_range);
    REQUIRE_THROWS_AS(table(std::nan("")), std::out_of_range);

    // Only rounding is forgiven, and the last value is then used.
    REQUIRE_THAT(table(2.0 * (1 + 1e-10)), WithinAbs(2.0, 1e-9));
}

}  // namespace amped::radial_test
