// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/occupations.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <stdexcept>

namespace amped::occupations_test {

using Catch::Approx;

namespace {

const KPoints two_kpoints{.fractional = {{0, 0, 0}, {0.5, 0, 0}}, .weights = {0.25, 0.75}};

}  // namespace

TEST_CASE("the lowest bands hold two electrons times the weight of their k-point",
          "[occupations]") {
    const VectorBatch<double> weights("weights", 3, 2);
    fill_lowest_bands(4.0, two_kpoints, weights);
    const auto host = host_copy(weights);
    for (int band = 0; band < 3; ++band) {
        REQUIRE(host(band, 0) == (band < 2 ? 0.5 : 0.0));
        REQUIRE(host(band, 1) == (band < 2 ? 1.5 : 0.0));
    }
}

TEST_CASE("occupations that do not fit are refused", "[occupations]") {
    const VectorBatch<double> weights("weights", 3, 2);
    REQUIRE_THROWS_AS(fill_lowest_bands(3.0, two_kpoints, weights), std::invalid_argument);
    REQUIRE_THROWS_AS(fill_lowest_bands(8.0, two_kpoints, weights), std::invalid_argument);
    const VectorBatch<double> one_kpoint("one_kpoint", 3, 1);
    REQUIRE_THROWS_AS(fill_lowest_bands(4.0, two_kpoints, one_kpoint), std::invalid_argument);
}

TEST_CASE("the band energy is the sum of weight times eigenvalue", "[occupations]") {
    const VectorBatch<double> weights("weights", 3, 2);
    fill_lowest_bands(4.0, two_kpoints, weights);
    const VectorBatch<float> eigenvalues("eigenvalues", 3, 2);
    for_each(
        "eigenvalues", extents(3, 2),
        AMPED_KERNEL(int band, int k) { eigenvalues(band, k) = static_cast<float>(band + 4 * k); });
    // 0.5 (0 + 1) + 1.5 (4 + 5)
    REQUIRE(band_energy(weights, eigenvalues) == Approx(14.0));
}

}  // namespace amped::occupations_test
