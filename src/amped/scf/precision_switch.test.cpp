// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/precision_switch.hpp"

#include <catch2/catch_test_macros.hpp>

namespace amped::precision_switch_test {

namespace {

// With a largest eigenvalue of 20 hartree, rounding counts as reached at 4.8e-6 hartree.
constexpr double largest_eigenvalue = 20;
constexpr double at_rounding = 2e-6;
constexpr double above_rounding = 1e-5;

constexpr SolverPrecision in_single = SolverPrecision::single_precision;
constexpr SolverPrecision filter_in_single = SolverPrecision::single_precision_filter;
constexpr SolverPrecision in_double = SolverPrecision::double_precision;

/// A switch for a loop that ends at a density change of 1e-9.
PrecisionSwitch starting_with(SolverPrecision first, SolverPrecision last = in_double) {
    return {first, last, 1e-9};
}

}  // namespace

TEST_CASE("bands stay in single precision until rounding limits them", "[scf][precision]") {
    PrecisionSwitch precision = starting_with(in_single);
    precision.update(1e-1, 1e-2, largest_eigenvalue);
    precision.update(1e-6, above_rounding, largest_eigenvalue);
    REQUIRE(precision.current() == in_single);
    // Rounding grows with the spectrum: the same residual is at the limit of a wider one.
    PrecisionSwitch wider = precision;
    wider.update(1e-6, above_rounding, 5 * largest_eigenvalue);
    REQUIRE(wider.current() == filter_in_single);

    precision.update(1e-3, at_rounding, largest_eigenvalue);
    REQUIRE(precision.current() == filter_in_single);
}

TEST_CASE("a converged density has to be confirmed in double precision", "[scf][precision]") {
    PrecisionSwitch precision = starting_with(in_single);
    precision.update(1e-10, above_rounding, largest_eigenvalue);
    REQUIRE(precision.current() == filter_in_single);
}

TEST_CASE("bands leave single precision when their residual levels off", "[scf][precision]") {
    PrecisionSwitch precision = starting_with(in_single);
    for (const double residual : {4e-5, 6e-5, 7e-5, 3e-5, 2.5e-5, 2.5e-5}) {
        precision.update(1e-3, residual, largest_eigenvalue);
        REQUIRE(precision.current() == in_single);
    }
    precision.update(1e-3, 2.45e-5, largest_eigenvalue);
    REQUIRE(precision.current() == filter_in_single);
}

TEST_CASE("the filter changes to double when rounding stops the density", "[scf][precision]") {
    // Where rounding holds the residual depends on the system: here below the limit at which
    // bands leave single precision, and above it.
    for (const double residual : {at_rounding, above_rounding}) {
        PrecisionSwitch precision = starting_with(filter_in_single);
        // The density still falls fast, although the residual does not.
        for (const double change : {1e-6, 6e-7, 4e-7, 2.5e-7, 1.5e-7}) {
            precision.update(change, residual, largest_eigenvalue);
            REQUIRE(precision.current() == filter_in_single);
        }
        precision.update(1.3e-7, residual, largest_eigenvalue);
        REQUIRE(precision.current() == in_double);
        precision.update(1e-7, residual, largest_eigenvalue);
        REQUIRE(precision.current() == in_double);
    }
}

TEST_CASE("the filter stays in single while the bands improve", "[scf][precision]") {
    PrecisionSwitch precision = starting_with(filter_in_single);
    double residual = at_rounding;
    for (int i = 0; i < 20; ++i) {
        precision.update(1e-7, residual, largest_eigenvalue);
        residual *= 0.92;
    }
    REQUIRE(precision.current() == filter_in_single);
}

TEST_CASE("a stall that the bands do not explain ends the fast filter late", "[scf][precision]") {
    PrecisionSwitch precision = starting_with(filter_in_single);
    for (int i = 0; i < 9; ++i) precision.update(1e-4, at_rounding, largest_eigenvalue);
    REQUIRE(precision.current() == filter_in_single);
    precision.update(1e-4, at_rounding, largest_eigenvalue);
    REQUIRE(precision.current() == in_double);
}

TEST_CASE("the stall of one precision does not count in the next", "[scf][precision]") {
    PrecisionSwitch precision = starting_with(in_single);
    for (int i = 0; i < 4; ++i) precision.update(1e-6, above_rounding, largest_eigenvalue);
    REQUIRE(precision.current() == filter_in_single);
    for (int i = 0; i < 3; ++i) precision.update(1e-6, above_rounding, largest_eigenvalue);
    REQUIRE(precision.current() == filter_in_single);
    precision.update(1e-6, above_rounding, largest_eigenvalue);
    REQUIRE(precision.current() == in_double);
}

TEST_CASE("without a filter bands go directly to double", "[scf][precision]") {
    PrecisionSwitch precision(in_single, in_double, 1e-7, false);
    precision.update(1e-3, at_rounding, largest_eigenvalue);
    REQUIRE(precision.current() == in_double);
}

TEST_CASE("the precision never goes beyond the last one allowed", "[scf][precision]") {
    PrecisionSwitch precision = starting_with(in_single, in_single);
    for (int i = 0; i < 10; ++i) precision.update(1e-10, 1e-10, largest_eigenvalue);
    REQUIRE(precision.current() == in_single);
}

}  // namespace amped::precision_switch_test
