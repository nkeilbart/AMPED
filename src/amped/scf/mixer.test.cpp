// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/mixer.hpp"

#include "amped/device/allocation_counter.hpp"
#include "amped/device/parallel.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <vector>

namespace amped::mixer_test {

using Catch::Approx;

namespace {

/// A stand-in for a calculation whose output depends linearly on its input:
/// output_i = offset_i + slope_i * input_i, with the fixed point
/// offset_i / (1 - slope_i). Slopes below -1 make feeding the output straight
/// back in diverge, as real calculations do.
const std::vector<double> slopes = {-3.0, -1.5, -0.4, 0.2, 0.6};
const std::vector<double> offsets = {1.0, 2.0, -1.0, 0.5, 3.0};

Vector<double> device_vector(const std::vector<double>& values) {
    Vector<double> vector("values", values.size());
    copy_from_host(values, vector);
    return vector;
}

void compute_output(const Vector<double>& slope, const Vector<double>& offset,
                    const Vector<double>& input, const Vector<double>& output) {
    for_each(
        "compute_output", extents(input.extent(0)),
        AMPED_KERNEL(int i) { output(i) = offset(i) + slope(i) * input(i); });
}

double largest_error(const Vector<double>& input) {
    const auto host = host_copy(input);
    double largest = 0;
    for (std::size_t i = 0; i < slopes.size(); ++i) {
        largest = std::max(largest, std::abs(host(i) - offsets[i] / (1 - slopes[i])));
    }
    return largest;
}

}  // namespace

TEST_CASE("the first mixing step moves a fraction of the way to the output", "[mixer]") {
    const Vector<double> input = device_vector({1.0, 2.0, 3.0});
    const Vector<double> output = device_vector({2.0, 2.0, -1.0});
    PulayMixer mixer(3, 4, 0.25);

    mixer.mix(input, output);

    const auto mixed = host_copy(input);
    REQUIRE(mixed(0) == Approx(1.25));
    REQUIRE(mixed(1) == Approx(2.0));
    REQUIRE(mixed(2) == Approx(2.0));
}

TEST_CASE("Pulay mixing solves a linear problem once the history spans it", "[mixer]") {
    const Vector<double> slope = device_vector(slopes);
    const Vector<double> offset = device_vector(offsets);
    const Vector<double> input = device_vector({0.0, 0.0, 0.0, 0.0, 0.0});
    const Vector<double> output("output", slopes.size());
    PulayMixer mixer(slopes.size(), 8, 0.5);

    // Five unknowns: six iterations give five independent residual
    // differences, after which the combination with zero residual exists.
    for (int iteration = 0; iteration < 7; ++iteration) {
        compute_output(slope, offset, input, output);
        mixer.mix(input, output);
    }
    REQUIRE(largest_error(input) < 1e-9);
}

TEST_CASE("mixing keeps working when the history is full and after a reset", "[mixer]") {
    const Vector<double> slope = device_vector(slopes);
    const Vector<double> offset = device_vector(offsets);
    const Vector<double> input = device_vector({0.0, 0.0, 0.0, 0.0, 0.0});
    const Vector<double> output("output", slopes.size());
    // A history shorter than the problem: old iterations are overwritten.
    PulayMixer mixer(slopes.size(), 3, 0.3);

    for (int iteration = 0; iteration < 60; ++iteration) {
        compute_output(slope, offset, input, output);
        mixer.mix(input, output);
    }
    REQUIRE(largest_error(input) < 1e-8);

    mixer.reset();
    compute_output(slope, offset, input, output);
    mixer.mix(input, output);
    REQUIRE(largest_error(input) < 1e-8);
}

TEST_CASE("mixing keeps its history when the residuals become small", "[mixer]") {
    // The same problem close to its solution, where every residual is below 1e-9.
    const Vector<double> slope = device_vector(slopes);
    const Vector<double> offset = device_vector({0.0, 0.0, 0.0, 0.0, 0.0});
    const Vector<double> input = device_vector({1e-10, -2e-10, 1e-10, 2e-10, 1e-10});
    const Vector<double> output("output", slopes.size());
    PulayMixer mixer(slopes.size(), 8, 0.5);
    for (int iteration = 0; iteration < 7; ++iteration) {
        compute_output(slope, offset, input, output);
        mixer.mix(input, output);
    }
    const auto solution = host_copy(input);
    for (std::size_t i = 0; i < slopes.size(); ++i) REQUIRE(std::abs(solution(i)) < 1e-18);
}

TEST_CASE("a density that reproduces itself is left as it is", "[mixer]") {
    const Vector<double> input = device_vector({1.0, 2.0});
    const Vector<double> output = device_vector({1.0, 2.0});
    PulayMixer mixer(2);
    mixer.mix(input, output);
    mixer.mix(input, output);
    const auto mixed = host_copy(input);
    REQUIRE(mixed(0) == 1.0);
    REQUIRE(mixed(1) == 2.0);
}

TEST_CASE("mixing does not allocate or copy", "[mixer]") {
    const Vector<double> slope = device_vector(slopes);
    const Vector<double> offset = device_vector(offsets);
    const Vector<double> input = device_vector({0.0, 0.0, 0.0, 0.0, 0.0});
    const Vector<double> output("output", slopes.size());
    PulayMixer mixer(slopes.size(), 3, 0.3);

    AllocationCounter counter;
    for (int iteration = 0; iteration < 6; ++iteration) {
        compute_output(slope, offset, input, output);
        mixer.mix(input, output);
    }
    REQUIRE(counter.allocations() == 0);
    REQUIRE(counter.deep_copies() == 0);
}

}  // namespace amped::mixer_test
