// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/damping.hpp"

#include "amped/device/allocation_counter.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <functional>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace amped::damping_test {

using Catch::Approx;

namespace {

constexpr double pi = std::numbers::pi;

/// k^2 of Thomas and Fermi, 4 k_F / pi.
double screening(double density) {
    return 4 / pi * std::cbrt(3 * pi * pi * density);
}

struct Setup {
    double length = 14.0;  // bohr, along the third axis
    Cell cell{{{{6.0, 0.3, 0.0}, {0.0, 5.0, 0.4}, {0.2, 0.0, length}}}};
    double cutoff = 6.0;
    GridShape shape = fft_grid_for(cell, cutoff);
    DensityGrid grid{cell, shape, cutoff};
    HalfBasis half{grid};
    Vector<double> scratch{"scratch", grid.point_count()};

    /// A density that varies from 0.002 to 0.098 along the third axis, as at a surface.
    [[nodiscard]] double density_at(int z) const {
        return 0.05 + 0.048 * std::cos(2 * pi * z / shape[2]);
    }

    /// values(x, y, z) for a function of the three grid indices.
    template <typename Function>
    [[nodiscard]] Vector<double> on_grid(const Function& function) const {
        std::vector<double> values;
        for (int x = 0; x < shape[0]; ++x) {
            for (int y = 0; y < shape[1]; ++y) {
                for (int z = 0; z < shape[2]; ++z) values.push_back(function(x, y, z));
            }
        }
        Vector<double> result("values", values.size());
        copy_from_host(values, result);
        return result;
    }

    /// A function made of two waves, one of them long.
    [[nodiscard]] double waves(int x, int z) const {
        return std::cos(2 * pi * z / shape[2] + 0.3) +
               0.4 * std::cos(2 * pi * (x / static_cast<double>(shape[0]) + 2.0 * z / shape[2]));
    }

    [[nodiscard]] Vector<Complex<double>> coefficients(const Vector<double>& values) const {
        Vector<Complex<double>> result("coefficients", half.size());
        half.to_reciprocal(values, result);
        return result;
    }
};

struct Accuracy {
    double relative_error;
    int steps;
};

double largest_difference(const Vector<Complex<double>>& a, const Vector<Complex<double>>& b) {
    return max_over<double>(
        "largest_difference", extents(a.extent(0)), AMPED_KERNEL(int i, double& largest) {
            largest = Kokkos::max(largest, Kokkos::abs(a(i) - b(i)));
        });
}

/// Chooses the potential v, computes the residual (-nabla^2 + k(r)^2) v that belongs to it, and
/// compares the damped residual with -nabla^2 v. The constant that is added to v makes the
/// residual neutral. `density_at` gives the density along the third axis.
Accuracy local_damping(const Setup& s, const std::function<double(int)>& density_at) {
    double screened = 0;
    double total_screening = 0;
    for (int x = 0; x < s.shape[0]; ++x) {
        for (int z = 0; z < s.shape[2]; ++z) {
            screened += screening(density_at(z)) * s.waves(x, z);
            total_screening += screening(density_at(z));
        }
    }
    const double constant = -screened / total_screening;
    const auto potential =
        s.coefficients(s.on_grid([&](int x, int, int z) { return constant + s.waves(x, z); }));
    const auto residual = s.coefficients(s.on_grid(
        [&](int x, int, int z) { return screening(density_at(z)) * (constant + s.waves(x, z)); }));
    const Vector<Complex<double>> expected("expected", s.half.size());
    const auto& g_squared = s.half.g_squared();
    for_each(
        "add_laplacian", extents(expected.extent(0)), AMPED_KERNEL(int i) {
            expected(i) = g_squared(i) * potential(i);
            residual(i) += expected(i);
        });

    const auto density = s.on_grid([&](int, int, int z) { return density_at(z); });
    const int steps = ResidualDamping(s.half, DampingMethod::local_thomas_fermi, 0)
                          .apply(density, residual, s.scratch);
    const Vector<Complex<double>> zero("zero", s.half.size());
    return {.relative_error =
                largest_difference(residual, expected) / largest_difference(expected, zero),
            .steps = steps};
}

}  // namespace

TEST_CASE("half of the coefficients describe a real function", "[mixer]") {
    const Setup s;
    const auto values = s.on_grid([&](int x, int, int z) { return 0.7 + s.waves(x, z); });
    s.half.to_real(s.coefficients(values), s.scratch);
    const auto before = host_copy(values);
    const auto after = host_copy(s.scratch);
    for (std::size_t i = 0; i < before.extent(0); ++i) {
        REQUIRE(after(i) == Approx(before(i)).margin(1e-13));
    }
}

TEST_CASE("uniform damping multiplies by G^2 / (G^2 + k^2)", "[mixer]") {
    const Setup s;
    const auto density = s.on_grid([&](int, int, int z) { return s.density_at(z); });
    const auto residual = s.on_grid([&](int x, int, int z) { return 0.1 + s.waves(x, z); });
    struct Case {
        DampingMethod method;
        double k_squared;
    };
    // The mean density is 0.05.
    for (const Case c :
         {Case{.method = DampingMethod::none, .k_squared = 0},
          Case{.method = DampingMethod::kerker, .k_squared = 0.49},
          Case{.method = DampingMethod::thomas_fermi, .k_squared = screening(0.05)}}) {
        const auto damped = s.coefficients(residual);
        const auto before = host_copy(damped);
        ResidualDamping(s.half, c.method, 0.7).apply(density, damped, s.scratch);
        const auto after = host_copy(damped);
        const auto g_squared = host_copy(s.half.g_squared());
        for (int i = 0; i < s.half.size(); ++i) {
            const double g2 = g_squared(i);
            const double factor = g2 == 0 ? 0 : g2 / (g2 + c.k_squared);
            REQUIRE(after(i).real() == Approx(factor * before(i).real()).margin(1e-15));
            REQUIRE(after(i).imag() == Approx(factor * before(i).imag()).margin(1e-15));
        }
    }
}

TEST_CASE("local damping equals Thomas-Fermi damping where the density is uniform", "[mixer]") {
    const Setup s;
    const auto density = s.on_grid([](int, int, int) { return 0.03; });
    const auto residual = s.on_grid([&](int x, int, int z) { return s.waves(x, z); });
    const auto local = s.coefficients(residual);
    const auto uniform = s.coefficients(residual);
    ResidualDamping(s.half, DampingMethod::local_thomas_fermi, 0).apply(density, local, s.scratch);
    ResidualDamping(s.half, DampingMethod::thomas_fermi, 0).apply(density, uniform, s.scratch);
    REQUIRE(largest_difference(local, uniform) < 1e-12);
}

TEST_CASE("local damping solves the equation of the screened potential", "[mixer]") {
    const Setup s;
    const Accuracy found = local_damping(s, [&](int z) { return s.density_at(z); });
    REQUIRE(found.relative_error < 2e-3);
}

TEST_CASE("local damping converges for a slab with a long vacuum", "[mixer]") {
    // Steps that ignore the earlier ones (steepest descent) would take far more.
    const Setup s{.length = 85.0};
    const auto slab = [&](int z) {
        const double from_middle = std::abs(z * s.length / s.shape[2] - s.length / 2);  // bohr
        return 0.015 * (1 + std::tanh(s.length / 4 - from_middle));
    };
    const Accuracy found = local_damping(s, slab);
    CAPTURE(found.steps);
    REQUIRE(found.relative_error < 1e-2);
    REQUIRE(found.steps < 35);
}

TEST_CASE("without electrons nothing is screened", "[mixer]") {
    const Setup s;
    const auto damped = s.coefficients(s.on_grid([&](int x, int, int z) { return s.waves(x, z); }));
    const auto before = s.coefficients(s.on_grid([&](int x, int, int z) { return s.waves(x, z); }));
    const Vector<double> no_density("no_density", s.grid.point_count());
    ResidualDamping(s.half, DampingMethod::local_thomas_fermi, 0)
        .apply(no_density, damped, s.scratch);
    REQUIRE(largest_difference(damped, before) < 1e-14);
}

TEST_CASE("damping does not allocate, and refuses a negative wave vector", "[mixer]") {
    const Setup s;
    const auto density = s.on_grid([&](int, int, int z) { return s.density_at(z); });
    const auto residual = s.coefficients(density);
    ResidualDamping damping(s.half, DampingMethod::local_thomas_fermi, 0);
    AllocationCounter counter;
    damping.apply(density, residual, s.scratch);
    REQUIRE(counter.allocations() == 0);
    REQUIRE(counter.deep_copies() == 0);
    REQUIRE_THROWS_AS(ResidualDamping(s.half, DampingMethod::kerker, -1), std::invalid_argument);
}

}  // namespace amped::damping_test
