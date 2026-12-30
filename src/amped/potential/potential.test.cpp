// SPDX-License-Identifier: Apache-2.0
#include "amped/device/allocation_counter.hpp"
#include "amped/potential/exchange_correlation.hpp"
#include "amped/potential/hartree.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace amped::potential_test {

using Catch::Approx;

namespace {

constexpr double two_pi = 2 * std::numbers::pi;

/// A skewed cell with the grid of a density cutoff of 20 hartree.
struct Setup {
    Cell cell{{{{6.0, 0.3, 0.0}, {0.0, 5.0, 0.4}, {0.2, 0.0, 7.0}}}};
    double cutoff = 20.0;
    GridShape shape = fft_grid_for(cell, cutoff);
    DensityGrid grid{cell, shape, cutoff};
};

/// A function on the grid from its values at fractional coordinates (u, v, w).
template <typename Function>
Vector<double> on_grid(const Setup& setup, const Function& function) {
    std::vector<double> values;
    for (int x = 0; x < setup.shape[0]; ++x) {
        for (int y = 0; y < setup.shape[1]; ++y) {
            for (int z = 0; z < setup.shape[2]; ++z) {
                values.push_back(function(static_cast<double>(x) / setup.shape[0],
                                          static_cast<double>(y) / setup.shape[1],
                                          static_cast<double>(z) / setup.shape[2]));
            }
        }
    }
    Vector<double> field("field", values.size());
    copy_from_host(values, field);
    return field;
}

/// sum of a(r) b(r) over the grid points.
double grid_sum(const Vector<double>& a, const Vector<double>& b) {
    const auto left = host_copy(a);
    const auto right = host_copy(b);
    double sum = 0;
    for (std::size_t i = 0; i < left.extent(0); ++i) sum += left(i) * right(i);
    return sum;
}

/// A smooth, positive density that varies along all three axes.
Vector<double> sample_density(const Setup& setup, double shift = 0) {
    return on_grid(setup, [&](double u, double v, double w) {
        return 0.05 * (1 + 0.3 * std::cos(two_pi * u) + 0.2 * std::sin(two_pi * v) +
                       0.25 * std::cos(two_pi * (u + 2 * w))) +
               shift * (std::cos(two_pi * u) + 0.5 * std::sin(two_pi * (u + v + 2 * w)));
    });
}

}  // namespace

TEST_CASE("the Hartree potential of a cosine density is a cosine", "[potential]") {
    // n(r) = n0 + a cos(b1 . r) has V_H(r) = 4 pi a cos(b1 . r) / |b1|^2 and
    // E_H = pi * volume * a^2 / |b1|^2. The uniform part n0 does not count.
    const Setup setup;
    const double amplitude = 0.02;
    const double b1_squared =
        dot(setup.cell.reciprocal_vectors()[0], setup.cell.reciprocal_vectors()[0]);
    const Vector<double> density = on_grid(
        setup, [&](double u, double, double) { return 0.1 + amplitude * std::cos(two_pi * u); });

    // The potential starts with other values, to see that the term is added.
    Vector<double> potential("potential", density.extent(0));
    fill("offset", potential, 0.25);
    const double energy = add_hartree(setup.grid, density, potential);

    REQUIRE(energy ==
            Approx(std::numbers::pi * setup.cell.volume() * amplitude * amplitude / b1_squared)
                .epsilon(1e-12));
    const auto expected = host_copy(on_grid(setup, [&](double u, double, double) {
        return 0.25 + 4 * std::numbers::pi * amplitude * std::cos(two_pi * u) / b1_squared;
    }));
    const auto actual = host_copy(potential);
    double largest_error = 0;
    for (std::size_t i = 0; i < actual.extent(0); ++i) {
        largest_error = std::max(largest_error, std::abs(actual(i) - expected(i)));
    }
    REQUIRE(largest_error < 1e-13);
}

TEST_CASE("the Hartree energy is half the integral of potential times density", "[potential]") {
    const Setup setup;
    const Vector<double> density = sample_density(setup);
    Vector<double> potential("potential", density.extent(0));
    const double energy = add_hartree(setup.grid, density, potential);

    REQUIRE(energy > 0);
    REQUIRE(
        energy ==
        Approx(0.5 * setup.grid.volume_per_point() * grid_sum(potential, density)).epsilon(1e-12));
}

TEST_CASE("the LDA of a uniform density is the functional at that density", "[potential]") {
    const Setup setup;
    const double n = 0.03;
    const Vector<double> density = on_grid(setup, [&](double, double, double) { return n; });
    Vector<double> potential("potential", density.extent(0));
    fill("offset", potential, -0.5);

    for (const auto functional : {xc::Functional::lda, xc::Functional::pbe}) {
        fill("offset", potential, -0.5);
        const double energy = add_exchange_correlation(functional, setup.grid, density, potential);
        const xc::Point point = xc::evaluate(xc::Functional::lda, n, 0);
        REQUIRE(energy == Approx(setup.cell.volume() * point.energy).epsilon(1e-12));
        const auto values = host_copy(potential);
        REQUIRE(values(0) == Approx(-0.5 + point.d_density).epsilon(1e-12));
        REQUIRE(values(values.extent(0) / 3) == Approx(-0.5 + point.d_density).epsilon(1e-12));
    }
}

TEST_CASE("the exchange-correlation potential is the derivative of the energy", "[potential]") {
    // For a small change dn of the density, E[n + dn] - E[n - dn] must equal
    // twice the integral of V_xc dn. This checks the gradient correction of
    // the potential, sign and all, against the energy alone.
    const Setup setup;
    const double step = 1e-5;
    const Vector<double> density = sample_density(setup);
    const Vector<double> raised = sample_density(setup, step);
    const Vector<double> lowered = sample_density(setup, -step);

    for (const auto functional : {xc::Functional::lda, xc::Functional::pbe}) {
        Vector<double> potential("potential", density.extent(0));
        Vector<double> unused("unused", density.extent(0));
        add_exchange_correlation(functional, setup.grid, density, potential);
        const double above = add_exchange_correlation(functional, setup.grid, raised, unused);
        const double below = add_exchange_correlation(functional, setup.grid, lowered, unused);

        // dn = (raised - lowered) / 2, so the integral of V dn is:
        const double predicted = 0.5 * setup.grid.volume_per_point() *
                                 (grid_sum(potential, raised) - grid_sum(potential, lowered));
        CAPTURE(above - below, 2 * predicted);
        REQUIRE(above - below == Approx(2 * predicted).epsilon(1e-6));
    }
}

TEST_CASE("the gradient correction lowers the energy of a varying density", "[potential]") {
    // PBE binds a nonuniform density more strongly than the LDA through
    // exchange; for this density the difference is a few percent.
    const Setup setup;
    const Vector<double> density = sample_density(setup);
    Vector<double> unused("unused", density.extent(0));
    const double lda = add_exchange_correlation(xc::Functional::lda, setup.grid, density, unused);
    const double pbe = add_exchange_correlation(xc::Functional::pbe, setup.grid, density, unused);
    REQUIRE(pbe < lda);
    REQUIRE(pbe > 1.2 * lda);
}

TEST_CASE("potentials of the wrong size are refused", "[potential]") {
    const Setup setup;
    const Vector<double> density = sample_density(setup);
    const Vector<double> potential("potential", density.extent(0));
    const Vector<double> too_small("too_small", density.extent(0) - 1);
    REQUIRE_THROWS_AS(add_hartree(setup.grid, density, too_small), std::invalid_argument);
    for (const auto functional : {xc::Functional::lda, xc::Functional::pbe}) {
        REQUIRE_THROWS_AS(add_exchange_correlation(functional, setup.grid, density, too_small),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(add_exchange_correlation(functional, setup.grid, too_small, potential),
                          std::invalid_argument);
    }
}

TEST_CASE("the potentials of a density allocate nothing", "[potential]") {
    const Setup setup;
    const Vector<double> density = sample_density(setup);
    const Vector<double> potential("potential", density.extent(0));

    AllocationCounter counter;
    add_hartree(setup.grid, density, potential);
    add_exchange_correlation(xc::Functional::pbe, setup.grid, density, potential);
    REQUIRE(counter.allocations() == 0);
}

}  // namespace amped::potential_test
