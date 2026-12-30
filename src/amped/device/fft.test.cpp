// SPDX-License-Identifier: Apache-2.0
#include "amped/device/fft.hpp"

#include "amped/device/parallel.hpp"

#include <catch2/catch_template_test_macros.hpp>

namespace amped::fft_test {

namespace {

// A small, deliberately non-cubic grid with two k-points and three bands.
constexpr int kpoints = 2, bands = 3, nx = 8, ny = 6, nz = 10;

template <typename Real>
GridBlock<Complex<Real>> make_block() {
    return GridBlock<Complex<Real>>("block", kpoints, bands, nx, ny, nz);
}

constexpr auto whole_block = extents(kpoints, bands, nx, ny, nz);

template <typename Real>
constexpr Real fft_tolerance() {
    return std::same_as<Real, float> ? Real(1e-5) : Real(1e-13);
}

/// The largest deviation of the block from expected(k, b, x, y, z).
template <typename Real, typename Expected>
Real largest_error(const GridBlock<Complex<Real>>& block, const Expected& expected) {
    return max_over<Real>(
        "largest_error", whole_block,
        AMPED_KERNEL(int k, int b, int x, int y, int z, Real& largest) {
            const Real error = Kokkos::abs(block(k, b, x, y, z) - expected(k, b, x, y, z));
            largest = Kokkos::max(largest, error);
        });
}

}  // namespace

TEMPLATE_TEST_CASE("a plane wave transforms to a single coefficient", "[device][fft]", float,
                   double) {
    using Real = TestType;
    auto block = make_block<Real>();
    const Real two_pi = Real(2) * Kokkos::numbers::pi_v<Real>;

    // Band b at k-point k holds exp(i G.r) with G = (k + 1, b, 2) in grid units.
    for_each(
        "fill", whole_block, AMPED_KERNEL(int k, int b, int x, int y, int z) {
            const Real phase =
                two_pi * (Real((k + 1) * x) / nx + Real(b * y) / ny + Real(2 * z) / nz);
            block(k, b, x, y, z) = Complex<Real>(Kokkos::cos(phase), Kokkos::sin(phase));
        });

    BatchedFft<Real> fft(block);
    fft.to_reciprocal(block);

    const auto expected = AMPED_KERNEL(int k, int b, int x, int y, int z) {
        const bool at_wave_vector = (x == k + 1) && (y == b) && (z == 2);
        return Complex<Real>(at_wave_vector ? Real(1) : Real(0), Real(0));
    };
    REQUIRE(largest_error(block, expected) < fft_tolerance<Real>());
}

TEMPLATE_TEST_CASE("the unscaled transform differs from the scaled one by 1/N", "[device][fft]",
                   float, double) {
    using Real = TestType;
    auto block = make_block<Real>();
    Kokkos::deep_copy(block, Complex<Real>(1, 0));

    // A constant transforms to a single coefficient at G = 0: 1 when scaled,
    // N (the number of grid points) when not.
    BatchedFft<Real> fft(block);
    fft.to_reciprocal_unscaled(block);

    const Real grid_points = Real(nx * ny * nz);
    REQUIRE(BatchedFft<Real>::inverse_grid_size(block) == Real(1) / grid_points);

    const auto expected = AMPED_KERNEL(int /*k*/, int /*b*/, int x, int y, int z) {
        const bool at_origin = (x == 0) && (y == 0) && (z == 0);
        return Complex<Real>(at_origin ? grid_points : Real(0), Real(0));
    };
    REQUIRE(largest_error(block, expected) < grid_points * fft_tolerance<Real>());
}

TEMPLATE_TEST_CASE("to_real followed by to_reciprocal returns the input", "[device][fft]", float,
                   double) {
    using Real = TestType;
    auto block = make_block<Real>();

    // Arbitrary smooth data, different for every band and k-point.
    const auto value = AMPED_KERNEL(int k, int b, int x, int y, int z) {
        const Real t =
            Real(0.3) * x + Real(0.7) * y - Real(0.2) * z + Real(1.3) * b + Real(2.1) * k;
        return Complex<Real>(Kokkos::sin(t), Kokkos::cos(Real(1.9) * t));
    };
    for_each(
        "fill", whole_block, AMPED_KERNEL(int k, int b, int x, int y, int z) {
            block(k, b, x, y, z) = value(k, b, x, y, z);
        });

    BatchedFft<Real> fft(block);
    fft.to_real(block);
    fft.to_reciprocal(block);

    REQUIRE(largest_error(block, value) < Real(10) * fft_tolerance<Real>());
}

}  // namespace amped::fft_test
