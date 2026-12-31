// SPDX-License-Identifier: Apache-2.0
#include "amped/basis/transfer.hpp"

#include "amped/device/allocation_counter.hpp"
#include "amped/device/fft.hpp"
#include "amped/testing/helpers.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace amped::transfer_test {

using Catch::Matchers::WithinAbs;

namespace {

/// A small basis with two k-points of different size, and arrays to go with it.
template <RealScalar Real>
struct Fixture {
    static constexpr int band_count = 5;
    static constexpr int grid_bands = 3;
    static constexpr double cutoff = 4.0;

    Cell cell{{{{6.1, 0.3, -0.2}, {0.9, 7.4, 0.5}, {-0.4, 1.1, 8.3}}}};
    GridShape shape = fft_grid_for(cell, 4 * cutoff);
    KPoints kpoints = monkhorst_pack({2, 1, 1});
    PlaneWaveBasis basis{cell, shape, kpoints, cutoff};

    CoefficientBlock<Complex<Real>> coefficients{"coefficients", 2, band_count, basis.size()};
    CoefficientBlock<Complex<Real>> restored{"restored", 2, band_count, basis.size()};
    GridBlock<Complex<Real>> grid{"grid", 2, grid_bands, shape[0], shape[1], shape[2]};

    /// Fills the coefficients with sample values, leaving padding entries zero.
    void fill_coefficients() {
        const auto values = coefficients;
        const auto grid_index = basis.grid_index();
        for_each(
            "fill_coefficients", extents(2, band_count, basis.size()),
            AMPED_KERNEL(int k, int band, int g) {
                const bool is_plane_wave = (grid_index(k, g) != PlaneWaveBasis::padding);
                values(k, band, g) = is_plane_wave
                                         ? testing::sample<Complex<Real>>(band + 7 * k, g, 3)
                                         : Complex<Real>(0);
            });
    }
};

}  // namespace

TEMPLATE_TEST_CASE("coefficients survive a trip to the grid and back", "[basis][transfer]", float,
                   double) {
    using Real = TestType;
    Fixture<Real> f;
    f.fill_coefficients();
    fill("mark", f.restored, Complex<Real>(99, 99));

    // Bands 2, 3 and 4 of the coefficient block, through bands 0, 1 and 2 of the grid.
    const BandRange bands{.first = 2, .count = 3};
    coefficients_to_grid(f.basis, f.coefficients, bands, f.grid);
    grid_to_coefficients(f.basis, f.grid, Real(1), bands, f.restored);

    const auto original = host_copy(f.coefficients);
    const auto restored = host_copy(f.restored);
    for (int k = 0; k < 2; ++k) {
        for (int g = 0; g < f.basis.size(); ++g) {
            for (int band = bands.first; band < bands.first + bands.count; ++band) {
                REQUIRE(restored(k, band, g) == original(k, band, g));
            }
            // Bands outside the range are not touched.
            REQUIRE(restored(k, 0, g) == Complex<Real>(99, 99));
        }
    }
}

TEMPLATE_TEST_CASE("grid_to_coefficients applies the scale and clears padding", "[basis][transfer]",
                   float, double) {
    using Real = TestType;
    Fixture<Real> f;
    fill("ones", f.grid, Complex<Real>(1, 0));
    fill("mark", f.restored, Complex<Real>(99, 99));

    grid_to_coefficients(f.basis, f.grid, Real(0.25), {0, 3}, f.restored);

    const auto restored = host_copy(f.restored);
    for (int k = 0; k < 2; ++k) {
        for (int g = 0; g < f.basis.size(); ++g) {
            const bool is_plane_wave = g < f.basis.counts()[k];
            const Complex<Real> expected =
                is_plane_wave ? Complex<Real>(0.25, 0) : Complex<Real>(0);
            REQUIRE(restored(k, 1, g) == expected);
        }
    }
}

TEMPLATE_TEST_CASE("grid bands outside the range are not touched", "[basis][transfer]", float,
                   double) {
    using Real = TestType;
    Fixture<Real> f;
    f.fill_coefficients();
    fill("mark", f.grid, Complex<Real>(99, 99));

    coefficients_to_grid(f.basis, f.coefficients, {0, 2}, f.grid);

    const auto points = host_copy(flattened(f.grid));
    for (int k = 0; k < 2; ++k) {
        for (std::size_t point = 0; point < points.extent(2); ++point) {
            REQUIRE(points(k, 1, point) != Complex<Real>(99, 99));
            REQUIRE(points(k, 2, point) == Complex<Real>(99, 99));
        }
    }
}

TEMPLATE_TEST_CASE("a single coefficient becomes a plane wave in real space", "[basis][transfer]",
                   float, double) {
    using Real = TestType;
    Fixture<Real> f;
    const int k = 1;
    const int chosen = f.basis.counts()[k] / 3;

    // Band 0 at k-point 1 gets one nonzero coefficient.
    fill("clear", f.coefficients, Complex<Real>(0));
    const auto values = f.coefficients;
    for_each(
        "set_one", extents(1), AMPED_KERNEL(int) { values(k, 0, chosen) = Complex<Real>(1, 0); });

    coefficients_to_grid(f.basis, f.coefficients, {0, 1}, f.grid);
    BatchedFft<Real> fft(f.grid);
    fft.to_real(f.grid);

    // On the grid point (x, y, z) the plane wave is exp(2 pi i (m1 x/n1 + m2 y/n2 + m3 z/n3)).
    const auto miller = host_copy(f.basis.miller_indices());
    const auto wave = host_copy(f.grid);
    const double tolerance = testing::tolerance<Real>();
    for (int x = 0; x < f.shape[0]; ++x) {
        for (int y = 0; y < f.shape[1]; ++y) {
            for (int z = 0; z < f.shape[2]; ++z) {
                const double phase = 2 * std::numbers::pi *
                                     (static_cast<double>(miller(k, chosen, 0) * x) / f.shape[0] +
                                      static_cast<double>(miller(k, chosen, 1) * y) / f.shape[1] +
                                      static_cast<double>(miller(k, chosen, 2) * z) / f.shape[2]);
                REQUIRE_THAT(wave(k, 0, x, y, z).real(), WithinAbs(std::cos(phase), tolerance));
                REQUIRE_THAT(wave(k, 0, x, y, z).imag(), WithinAbs(std::sin(phase), tolerance));
            }
        }
    }
}

TEMPLATE_TEST_CASE("the norm is the same in both representations", "[basis][transfer]", float,
                   double) {
    using Real = TestType;
    Fixture<Real> f;
    f.fill_coefficients();

    const BandRange bands{.first = 1, .count = 3};
    coefficients_to_grid(f.basis, f.coefficients, bands, f.grid);
    BatchedFft<Real> fft(f.grid);
    fft.to_real(f.grid);

    // Parseval: sum_G |c(G)|^2 = (1/N) sum_r |psi(r)|^2.
    const auto values = f.coefficients;
    const auto coefficient_norm = sum_over<double>(
        "coefficient_norm", extents(2, bands.count, f.basis.size()),
        AMPED_KERNEL(int k, int band, int g, double& sum) {
            const Complex<Real> c = values(k, bands.first + band, g);
            sum += c.real() * c.real() + c.imag() * c.imag();
        });

    const auto points = flattened(f.grid);
    const auto grid_norm = sum_over<double>(
        "grid_norm", extents(2, bands.count, points.extent(2)),
        AMPED_KERNEL(int k, int band, int point, double& sum) {
            const Complex<Real> psi = points(k, band, point);
            sum += psi.real() * psi.real() + psi.imag() * psi.imag();
        });

    const auto grid_size = static_cast<double>(points.extent(2));
    REQUIRE_THAT(grid_norm / grid_size,
                 WithinAbs(coefficient_norm, coefficient_norm * testing::tolerance<Real>()));
}

TEMPLATE_TEST_CASE("transfers do not allocate or copy", "[basis][transfer][allocation]", float,
                   double) {
    using Real = TestType;
    Fixture<Real> f;
    f.fill_coefficients();
    BatchedFft<Real> fft(f.grid);
    const Real scale = BatchedFft<Real>::inverse_grid_size(f.grid);

    AllocationCounter counter;
    for (int first = 0; first + Fixture<Real>::grid_bands <= Fixture<Real>::band_count; ++first) {
        const BandRange bands{first, Fixture<Real>::grid_bands};
        coefficients_to_grid(f.basis, f.coefficients, bands, f.grid);
        fft.to_real(f.grid);
        fft.to_reciprocal_unscaled(f.grid);
        grid_to_coefficients(f.basis, f.grid, scale, bands, f.restored);
    }
    Kokkos::fence();

    REQUIRE(counter.allocations() == 0);
    REQUIRE(counter.deep_copies() == 0);
}

TEST_CASE("mismatched arrays and band ranges are rejected", "[basis][transfer]") {
    Fixture<double> f;
    CoefficientBlock<Complex<double>> short_block("short", 2, 5, f.basis.size() - 1);

    REQUIRE_THROWS_AS(coefficients_to_grid(f.basis, f.coefficients, {3, 3}, f.grid),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(coefficients_to_grid(f.basis, f.coefficients, {0, 4}, f.grid),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(coefficients_to_grid(f.basis, f.coefficients, {-1, 2}, f.grid),
                      std::invalid_argument);
    const GridBlock<Complex<double>> other_grid("other", 2, 3, f.shape[0], f.shape[1], 4);
    REQUIRE_THROWS_AS(coefficients_to_grid(f.basis, f.coefficients, {0, 3}, other_grid),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(coefficients_to_grid(f.basis, short_block, {0, 3}, f.grid),
                      std::invalid_argument);
}

}  // namespace amped::transfer_test
