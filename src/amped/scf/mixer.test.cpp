// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/mixer.hpp"

#include "amped/device/allocation_counter.hpp"
#include "amped/device/parallel.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace amped::mixer_test {

using Catch::Approx;

namespace {

constexpr int wave_count = 5;
using Amplitudes = std::array<double, wave_count>;

constexpr double mean_density = 0.05;

/// Densities made of a few cosine waves,
///     n(r) = mean + sum_w a_w cos(2 pi m_w . f + phase_w),
/// at the fractional coordinates f. They are described by their amplitudes a_w.
struct Waves {
    static constexpr std::array<std::array<int, 3>, wave_count> miller = {
        {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {1, -1, 0}, {1, 0, 2}}};
    static constexpr Amplitudes phase = {0.0, 0.7, 1.4, 2.1, 2.8};

    Cell cell{{{{6.0, 0.3, 0.0}, {0.0, 5.0, 0.4}, {0.2, 0.0, 7.0}}}};
    double cutoff = 6.0;
    GridShape shape = fft_grid_for(cell, cutoff);
    DensityGrid grid{cell, shape, cutoff};

    [[nodiscard]] double wave(int w, int x, int y, int z) const {
        const double turns = static_cast<double>(miller[w][0] * x) / shape[0] +
                             static_cast<double>(miller[w][1] * y) / shape[1] +
                             static_cast<double>(miller[w][2] * z) / shape[2];
        return std::cos(2 * std::numbers::pi * turns + phase[w]);
    }

    /// |G|^2 of a wave, in 1/bohr^2.
    [[nodiscard]] double g_squared(int w) const {
        const Vector3 g =
            cell.wave_vector({static_cast<double>(miller[w][0]), static_cast<double>(miller[w][1]),
                              static_cast<double>(miller[w][2])});
        return dot(g, g);
    }

    void set(const Vector<double>& density, const Amplitudes& amplitudes) const {
        std::vector<double> values;
        for (int x = 0; x < shape[0]; ++x) {
            for (int y = 0; y < shape[1]; ++y) {
                for (int z = 0; z < shape[2]; ++z) {
                    double value = mean_density;
                    for (int w = 0; w < wave_count; ++w) {
                        value += amplitudes[w] * wave(w, x, y, z);
                    }
                    values.push_back(value);
                }
            }
        }
        copy_from_host(values, density);
    }

    [[nodiscard]] Vector<double> density(const Amplitudes& amplitudes) const {
        const Vector<double> result("density", grid.point_count());
        set(result, amplitudes);
        return result;
    }

    /// The amplitudes of a density: the waves are orthogonal on the grid.
    [[nodiscard]] Amplitudes amplitudes(const Vector<double>& density) const {
        const auto host = host_copy(density);
        Amplitudes result{};
        std::size_t point = 0;
        for (int x = 0; x < shape[0]; ++x) {
            for (int y = 0; y < shape[1]; ++y) {
                for (int z = 0; z < shape[2]; ++z, ++point) {
                    for (int w = 0; w < wave_count; ++w) {
                        result[w] += 2 * host(point) * wave(w, x, y, z) /
                                     static_cast<double>(grid.point_count());
                    }
                }
            }
        }
        return result;
    }
};

/// A stand-in for a calculation whose output depends linearly on its input:
/// output_w = offset_w + slope_w * input_w for each amplitude, with the fixed point
/// offset_w / (1 - slope_w). Slopes below -1 make feeding the output straight
/// back in diverge, as real calculations do.
constexpr Amplitudes slopes = {-3.0, -1.5, -0.4, 0.2, 0.6};
constexpr Amplitudes offsets = {1.0, 2.0, -1.0, 0.5, 3.0};

/// Runs `iterations` of the stand-in and returns the largest distance of an amplitude
/// from its fixed point. `size` scales the whole problem.
double error_after(int iterations, const Waves& waves, DensityMixer& mixer,
                   const Vector<double>& input, double size = 1) {
    const Vector<double> output("output", waves.grid.point_count());
    for (int iteration = 0; iteration < iterations; ++iteration) {
        const Amplitudes current = waves.amplitudes(input);
        Amplitudes next{};
        for (int w = 0; w < wave_count; ++w) {
            next[w] = size * offsets[w] + slopes[w] * current[w];
        }
        waves.set(output, next);
        mixer.mix(input, output);
    }
    const Amplitudes last = waves.amplitudes(input);
    double largest = 0;
    for (int w = 0; w < wave_count; ++w) {
        largest = std::max(largest, std::abs(last[w] - size * offsets[w] / (1 - slopes[w])));
    }
    return largest;
}

}  // namespace

TEST_CASE("the first mixing step moves a fraction of the way to the output", "[mixer]") {
    const Waves waves;
    const Amplitudes before = {0.01, 0.02, -0.01, 0.0, 0.03};
    const Amplitudes target = {0.02, 0.02, 0.03, 0.01, -0.01};
    const Vector<double> output = waves.density(target);

    // Without damping the fraction is the same for every wave. With it, a wave G moves
    // G^2 / (G^2 + q^2) times as far.
    for (const double q : {0.0, 0.8}) {
        const Vector<double> input = waves.density(before);
        DensityMixer mixer(waves.grid, {.damping = DampingMethod::kerker,
                                        .history = 4,
                                        .step = 0.25,
                                        .kerker_wave_vector = q});
        mixer.mix(input, output);

        const Amplitudes mixed = waves.amplitudes(input);
        for (int w = 0; w < wave_count; ++w) {
            const double step = 0.25 * waves.g_squared(w) / (waves.g_squared(w) + q * q);
            REQUIRE(mixed[w] == Approx(before[w] + step * (target[w] - before[w])).margin(1e-14));
        }
        // The number of electrons stays.
        const auto host = host_copy(input);
        double sum = 0;
        for (std::size_t i = 0; i < host.extent(0); ++i) sum += host(i);
        REQUIRE(sum / static_cast<double>(host.extent(0)) == Approx(mean_density).epsilon(1e-12));
    }
}

TEST_CASE("the combination has the smallest electrostatic energy", "[mixer]") {
    // Two iterations with residuals R and S. The energy of c R + (1 - c) S,
    // sum_w |c R_w + (1 - c) S_w|^2 / G_w^2 up to a factor, is smallest for
    //     c = sum_w S_w (S_w - R_w) / G_w^2  /  sum_w (S_w - R_w)^2 / G_w^2.
    const Waves waves;
    const Amplitudes first_input = {0.01, 0.0, 0.02, 0.0, -0.01};
    const Amplitudes second_input = {0.0, 0.01, 0.01, 0.02, 0.0};
    const Amplitudes r = {0.010, -0.004, 0.006, 0.002, 0.012};
    const Amplitudes s = {-0.003, 0.007, 0.005, -0.009, 0.004};
    const auto sum = [](const Amplitudes& a, const Amplitudes& b) {
        Amplitudes result{};
        for (int w = 0; w < wave_count; ++w) result[w] = a[w] + b[w];
        return result;
    };
    constexpr double step = 0.5;
    DensityMixer mixer(waves.grid, {.damping = DampingMethod::none, .step = step});
    mixer.mix(waves.density(first_input), waves.density(sum(first_input, r)));
    const Vector<double> input = waves.density(second_input);
    mixer.mix(input, waves.density(sum(second_input, s)));

    double numerator = 0;
    double denominator = 0;
    for (int w = 0; w < wave_count; ++w) {
        numerator += s[w] * (s[w] - r[w]) / waves.g_squared(w);
        denominator += (s[w] - r[w]) * (s[w] - r[w]) / waves.g_squared(w);
    }
    const double c = numerator / denominator;
    const Amplitudes mixed = waves.amplitudes(input);
    for (int w = 0; w < wave_count; ++w) {
        const double expected =
            c * (first_input[w] + step * r[w]) + (1 - c) * (second_input[w] + step * s[w]);
        REQUIRE(mixed[w] == Approx(expected).margin(1e-13));
    }
}

TEST_CASE("Pulay mixing solves a linear problem once the history spans it", "[mixer]") {
    // Five unknowns: six iterations give five independent residual
    // differences, after which the combination with zero residual exists. Local damping
    // would add further waves, and with them unknowns.
    const Waves waves;
    const Vector<double> input = waves.density({});
    DensityMixer mixer(waves.grid, {.damping = DampingMethod::kerker, .step = 0.5});
    REQUIRE(error_after(7, waves, mixer, input) < 1e-9);
}

TEST_CASE("every method with every damping reaches the fixed point", "[mixer]") {
    const Waves waves;
    for (const MixingMethod method : {MixingMethod::linear, MixingMethod::pulay,
                                      MixingMethod::periodic_pulay, MixingMethod::broyden}) {
        for (const DampingMethod damping :
             {DampingMethod::none, DampingMethod::kerker, DampingMethod::thomas_fermi,
              DampingMethod::local_thomas_fermi}) {
            const Vector<double> input = waves.density({});
            DensityMixer mixer(waves.grid, {.method = method, .damping = damping, .step = 0.3});
            CAPTURE(static_cast<int>(method), static_cast<int>(damping));
            // The size keeps the density positive.
            REQUIRE(error_after(300, waves, mixer, input, 1e-3) < 1e-12);
        }
    }
}

TEST_CASE("periodic Pulay mixing is linear between its Pulay steps", "[mixer]") {
    const Waves waves;
    const auto after = [&](MixingMethod method, int iterations) {
        const Vector<double> input = waves.density({});
        DensityMixer mixer(waves.grid, {.method = method, .step = 0.3, .pulay_period = 3});
        error_after(iterations, waves, mixer, input, 1e-3);
        return waves.amplitudes(input)[0];
    };
    REQUIRE(after(MixingMethod::periodic_pulay, 2) ==
            Approx(after(MixingMethod::linear, 2)).epsilon(1e-12));
    REQUIRE(std::abs(after(MixingMethod::periodic_pulay, 3) - after(MixingMethod::linear, 3)) >
            1e-6);
}

TEST_CASE("mixing keeps working when the history is full and after a reset", "[mixer]") {
    // A history shorter than the problem: old iterations are overwritten.
    const Waves waves;
    const Vector<double> input = waves.density({});
    DensityMixer mixer(waves.grid, {.history = 3, .step = 0.3});
    REQUIRE(error_after(80, waves, mixer, input) < 1e-8);

    mixer.reset();
    REQUIRE(error_after(1, waves, mixer, input) < 1e-8);
}

TEST_CASE("a residual that repeats makes the mixer start over from the newest input", "[mixer]") {
    const Waves waves;
    DensityMixer mixer(waves.grid, {.damping = DampingMethod::none, .history = 3, .step = 0.5});
    const auto mix = [&](const Amplitudes& input, const Amplitudes& residual) {
        Amplitudes output{};
        for (int w = 0; w < wave_count; ++w) output[w] = input[w] + residual[w];
        const Vector<double> density = waves.density(input);
        mixer.mix(density, waves.density(output));
        return waves.amplitudes(density);
    };
    const Amplitudes newest = {0.0, 0.02, 0.01, 0.0, 0.01};
    const Amplitudes repeated = {0.002, 0.0, 0.004, -0.001, 0.0};
    mix({0.01, 0.0, 0.0, 0.0, 0.0}, {0.003, 0.001, 0.0, 0.0, 0.0});
    mix({0.0, 0.01, 0.0, 0.0, 0.0}, {0.0, 0.002, 0.0, 0.005, 0.0});
    mix({0.0, 0.0, 0.02, 0.0, 0.0}, repeated);
    const Amplitudes mixed = mix(newest, repeated);
    for (int w = 0; w < wave_count; ++w) {
        REQUIRE(mixed[w] == Approx(newest[w] + 0.5 * repeated[w]).margin(1e-14));
    }
}

TEST_CASE("mixing keeps its history when the residuals become small", "[mixer]") {
    const Waves waves;
    const Vector<double> input = waves.density({});
    DensityMixer mixer(waves.grid, {.step = 0.5});
    REQUIRE(error_after(7, waves, mixer, input, 1e-7) < 1e-14);
}

TEST_CASE("a density that reproduces itself is left as it is", "[mixer]") {
    const Waves waves;
    const Amplitudes amplitudes = {0.01, 0.02, -0.01, 0.0, 0.03};
    const Vector<double> input = waves.density(amplitudes);
    const Vector<double> output = waves.density(amplitudes);
    DensityMixer mixer(waves.grid);
    mixer.mix(input, output);
    mixer.mix(input, output);
    const Amplitudes mixed = waves.amplitudes(input);
    for (int w = 0; w < wave_count; ++w) REQUIRE(std::abs(mixed[w] - amplitudes[w]) < 1e-15);
}

TEST_CASE("mixing does not allocate or copy", "[mixer]") {
    const Waves waves;
    const Vector<double> input = waves.density({});
    const Vector<double> output = waves.density({0.01, 0.02, -0.01, 0.0, 0.03});
    DensityMixer mixer(waves.grid, {.history = 3});

    AllocationCounter counter;
    for (int iteration = 0; iteration < 6; ++iteration) mixer.mix(input, output);
    REQUIRE(counter.allocations() == 0);
    REQUIRE(counter.deep_copies() == 0);
}

TEST_CASE("mixing options that make no sense are refused", "[mixer]") {
    const Waves waves;
    REQUIRE_THROWS_AS(DensityMixer(waves.grid, {.history = 0}), std::invalid_argument);
    REQUIRE_THROWS_AS(DensityMixer(waves.grid, {.history = -1}), std::invalid_argument);
    REQUIRE_THROWS_AS(DensityMixer(waves.grid, {.step = 0}), std::invalid_argument);
    REQUIRE_THROWS_AS(DensityMixer(waves.grid, {.kerker_wave_vector = -1}), std::invalid_argument);
    REQUIRE_THROWS_AS(DensityMixer(waves.grid, {.pulay_period = 0}), std::invalid_argument);
}

}  // namespace amped::mixer_test
