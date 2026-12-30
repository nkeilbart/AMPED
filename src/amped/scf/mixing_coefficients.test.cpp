// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/mixing_coefficients.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <vector>

namespace amped::mixing_coefficients_test {

using Catch::Approx;
using Residuals = std::vector<std::vector<double>>;

namespace {

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double sum = 0;
    for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
    return sum;
}

ResidualOverlaps overlaps_of(const Residuals& residuals) {
    ResidualOverlaps result{.count = static_cast<int>(residuals.size()), .values = {}};
    for (const auto& a : residuals) {
        for (const auto& b : residuals) result.values.push_back(dot(a, b));
    }
    return result;
}

std::vector<double> combination(const std::vector<double>& weights, const Residuals& residuals) {
    std::vector<double> result(residuals[0].size(), 0.0);
    for (std::size_t i = 0; i < weights.size(); ++i) {
        for (std::size_t x = 0; x < result.size(); ++x) result[x] += weights[i] * residuals[i][x];
    }
    return result;
}

double sum(const std::vector<double>& values) {
    double result = 0;
    for (const double value : values) result += value;
    return result;
}

const Residuals three = {{1.0, 0.2, -0.3, 0.5}, {-0.4, 0.6, 0.1, 0.2}, {0.1, -0.2, 0.3, 0.05}};

}  // namespace

TEST_CASE("one iteration has the weight one", "[mixer]") {
    const ResidualOverlaps one = overlaps_of({{0.3, 0.4}});
    REQUIRE(pulay_weights(one).at(0) == Approx(1));
    REQUIRE(broyden_weights(one).at(0) == Approx(1));
}

TEST_CASE("Pulay's combination is perpendicular to every change of the residual", "[mixer]") {
    // That is the condition for the shortest combination whose weights add up to one.
    const auto weights = pulay_weights(overlaps_of(three));
    REQUIRE(sum(weights) == Approx(1));
    const auto best = combination(weights, three);
    REQUIRE(dot(best, three[1]) - dot(best, three[0]) == Approx(0).margin(1e-14));
    REQUIRE(dot(best, three[2]) - dot(best, three[1]) == Approx(0).margin(1e-14));
}

TEST_CASE("Broyden's weights for two iterations follow Johnson's formula", "[mixer]") {
    // With the change D = S - R of the residual, the weight of the older iteration is
    // <D|S> / (<D|D> (1 + w0^2)), w0 = 0.01.
    const std::vector<double> r = {1.0, 0.2, -0.3};
    const std::vector<double> s = {-0.4, 0.6, 0.1};
    const std::vector<double> d = {-1.4, 0.4, 0.4};
    const double older = dot(d, s) / (dot(d, d) * (1 + 1e-4));
    const auto weights = broyden_weights(overlaps_of({r, s}));
    REQUIRE(weights.at(0) == Approx(older).epsilon(1e-12));
    REQUIRE(weights.at(1) == Approx(1 - older).epsilon(1e-12));
}

TEST_CASE("Broyden's weights are close to Pulay's", "[mixer]") {
    const auto pulay = pulay_weights(overlaps_of(three));
    const auto broyden = broyden_weights(overlaps_of(three));
    REQUIRE(sum(broyden) == Approx(1));
    for (std::size_t i = 0; i < pulay.size(); ++i) {
        REQUIRE(broyden[i] == Approx(pulay[i]).margin(2e-3));
        REQUIRE(broyden[i] != pulay[i]);
    }
}

TEST_CASE("residuals that repeat have no weights", "[mixer]") {
    const Residuals repeated = {three[0], three[0]};
    REQUIRE(pulay_weights(overlaps_of(repeated)).empty());
    REQUIRE(broyden_weights(overlaps_of(repeated)).empty());
}

TEST_CASE("residuals count as dependent only when rounding hides their difference", "[mixer]") {
    const auto nearly_repeated = [](double change) {
        Residuals residuals = {three[0], three[0]};
        // Perpendicular to the residual, so that the length stays.
        residuals[1][0] -= change * three[0][1];
        residuals[1][1] += change * three[0][0];
        return overlaps_of(residuals);
    };
    REQUIRE(pulay_weights(nearly_repeated(3e-8)).empty());
    const auto weights = pulay_weights(nearly_repeated(1e-5));
    REQUIRE(weights.size() == 2);
    REQUIRE(sum(weights) == Approx(1));
}

}  // namespace amped::mixing_coefficients_test
