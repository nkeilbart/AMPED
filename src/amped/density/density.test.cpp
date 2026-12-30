// SPDX-License-Identifier: Apache-2.0
#include "amped/density/density.hpp"

#include "amped/density/atomic_density.hpp"
#include "amped/device/allocation_counter.hpp"
#include "amped/hamiltonian/testing.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <numbers>
#include <vector>

namespace amped::density_test {

using Catch::Approx;

namespace {

using System = testing::ModelSystem;

constexpr int band_count = 5;

/// Electrons per band, different for every band and k-point. Indexed (band, k-point).
VectorBatch<double> sample_weights(int kpoints) {
    std::vector<double> values;
    for (int k = 0; k < kpoints; ++k) {
        for (int band = 0; band < band_count; ++band) values.push_back(0.3 + 0.2 * band + 0.1 * k);
    }
    // copy_from_host lists the last index fastest: fill a (k-point, band)
    // table and copy it over with the indices exchanged.
    Table<double> by_kpoint("by_kpoint", kpoints, band_count);
    copy_from_host(values, by_kpoint);
    VectorBatch<double> weights("weights", band_count, kpoints);
    for_each(
        "exchange_indices", extents(band_count, kpoints),
        AMPED_KERNEL(int band, int k) { weights(band, k) = by_kpoint(k, band); });
    return weights;
}

/// The density of sample bands of the model system, with `fft_bands` bands
/// on the grid at once.
template <typename Real>
Vector<double> sample_density(const System& system, int fft_bands) {
    Workspace<Real> workspace(testing::shape_for(system, band_count, fft_bands));
    const auto grid = workspace.grid_blocks.borrow();
    const BatchedFft<Real> fft(grid.view());
    const auto psi = testing::sample_bands<Real>(system, band_count, 3);
    const GridShape& shape = system.basis.grid();
    Vector<double> density("density", static_cast<std::size_t>(shape[0]) * shape[1] * shape[2]);
    density_of(system.basis, fft, psi, sample_weights(system.kpoints.count()), grid.view(),
               density);
    return density;
}

double sum_of(const Vector<double>& values) {
    const auto host = host_copy(values);
    double sum = 0;
    for (std::size_t i = 0; i < host.extent(0); ++i) sum += host(i);
    return sum;
}

/// Sets band `band` of every k-point to the single plane wave number `band`.
template <typename Real>
void set_to_plane_waves(const CoefficientBlock<Complex<Real>>& psi) {
    fill("clear", psi, Complex<Real>(0));
    for_each(
        "set_to_plane_waves", extents(psi.extent(0), psi.extent(1)),
        AMPED_KERNEL(int k, int band) { psi(k, band, band) = Complex<Real>(1); });
}

}  // namespace

TEMPLATE_TEST_CASE("the density integrates to the electrons in the bands", "[density]", float,
                   double) {
    using Real = TestType;
    const System system;
    const Vector<double> density = sample_density<Real>(system, 2);

    // Parseval: the integral of |psi|^2 / volume is sum_G |c(G)|^2.
    const auto psi = host_copy(testing::sample_bands<Real>(system, band_count, 3));
    const auto weights = host_copy(sample_weights(system.kpoints.count()));
    double electrons = 0;
    for (std::size_t k = 0; k < psi.extent(0); ++k) {
        for (std::size_t band = 0; band < psi.extent(1); ++band) {
            double norm = 0;
            for (std::size_t g = 0; g < psi.extent(2); ++g) {
                norm += std::pow(Kokkos::abs(psi(k, band, g)), 2);
            }
            electrons += weights(band, k) * norm;
        }
    }

    const double volume_per_point = system.cell.volume() / static_cast<double>(density.extent(0));
    const double tolerance = std::same_as<Real, float> ? 1e-5 : 1e-12;
    REQUIRE(volume_per_point * sum_of(density) == Approx(electrons).epsilon(tolerance));
}

TEMPLATE_TEST_CASE("bands that are single plane waves give a uniform density", "[density]", float,
                   double) {
    using Real = TestType;
    const System system;
    Workspace<Real> workspace(testing::shape_for(system, band_count, 2));
    const auto grid = workspace.grid_blocks.borrow();
    const BatchedFft<Real> fft(grid.view());
    CoefficientBlock<Complex<Real>> psi("psi", system.kpoints.count(), band_count,
                                        system.basis.size());
    set_to_plane_waves(psi);
    const auto weights = sample_weights(system.kpoints.count());
    Vector<double> density("density",
                           grid.view().extent(2) * grid.view().extent(3) * grid.view().extent(4));

    density_of(system.basis, fft, psi, weights, grid.view(), density);

    const double uniform =
        sum_of(Vector<double>(weights.data(), weights.size())) / system.cell.volume();
    const auto values = host_copy(density);
    const double tolerance = std::same_as<Real, float> ? 1e-5 : 1e-12;
    for (std::size_t i = 0; i < values.extent(0); i += 97) {
        REQUIRE(values(i) == Approx(uniform).epsilon(tolerance));
    }
}

TEMPLATE_TEST_CASE("the density does not depend on how many bands go on the grid at once",
                   "[density]", float, double) {
    using Real = TestType;
    const System system;
    const auto all_at_once = host_copy(sample_density<Real>(system, band_count));
    const double tolerance = std::same_as<Real, float> ? 1e-5 : 1e-12;
    for (const int fft_bands : {2, 1}) {
        const auto in_pieces = host_copy(sample_density<Real>(system, fft_bands));
        for (std::size_t i = 0; i < in_pieces.extent(0); i += 53) {
            REQUIRE(in_pieces(i) == Approx(all_at_once(i)).epsilon(tolerance));
        }
    }
}

TEST_CASE("the density of the bands allocates nothing", "[density]") {
    const System system;
    Workspace<double> workspace(testing::shape_for(system, band_count, 2));
    const auto grid = workspace.grid_blocks.borrow();
    const BatchedFft<double> fft(grid.view());
    const auto psi = testing::sample_bands<double>(system, band_count, 3);
    const auto weights = sample_weights(system.kpoints.count());
    const Vector<double> density(
        "density", grid.view().extent(2) * grid.view().extent(3) * grid.view().extent(4));

    AllocationCounter counter;
    density_of(system.basis, fft, psi, weights, grid.view(), density);
    REQUIRE(counter.allocations() == 0);
}

TEST_CASE("the starting density is the sum of the atomic densities", "[density]") {
    // One species with a Gaussian density of width w holding Z electrons:
    //     rho(r) = Z (2 pi w^2)^(-3/2) exp(-r^2 / (2 w^2)).
    const double charge = 4.0;
    const double width = 0.8;
    const double peak = charge / std::pow(2 * std::numbers::pi * width * width, 1.5);
    Pseudopotential p = testing::empty_pseudopotential(10.0, 2001);
    p.valence_charge = charge;
    for (const double r : p.radius) {
        p.atomic_density.push_back(4 * std::numbers::pi * r * r * peak *
                                   std::exp(-r * r / (2 * width * width)));
    }

    // Both atoms sit on grid points of a skewed cell, at (3, 5, 7) and half a cell away.
    const Cell cell({{{9.0, 0.5, 0.0}, {0.0, 8.0, 0.7}, {1.0, 0.0, 10.0}}});
    const double cutoff = 30.0;
    const GridShape shape = fft_grid_for(cell, cutoff);
    const DensityGrid grid(cell, shape, cutoff);
    const Vector3 first{3.0 / shape[0], 5.0 / shape[1], 7.0 / shape[2]};
    const Atoms atoms({0, 0}, {first, {first[0] + 0.5, first[1] + 0.5, first[2] + 0.5}});
    Vector<double> density("density", grid.point_count());

    atomic_starting_density(grid, atoms, {p}, density);

    REQUIRE(electron_count(atoms, {p}) == 8.0);
    REQUIRE(grid.volume_per_point() * sum_of(density) == Approx(8.0).epsilon(1e-12));
    const auto values = host_copy(density);
    double smallest = values(0);
    for (std::size_t i = 0; i < values.extent(0); ++i) smallest = std::min(smallest, values(i));
    REQUIRE(smallest >= 0);
    // At an atom the density is its own peak; the other atom is more than eight widths
    // away and adds nothing visible.
    REQUIRE(values((3 * shape[1] + 5) * shape[2] + 7) == Approx(peak).epsilon(1e-4));
}

TEST_CASE("a species without an atomic density starts uniform", "[density]") {
    Pseudopotential p = testing::empty_pseudopotential(10.0, 201);
    p.valence_charge = 3.0;
    const Cell cell({{{5.0, 0.0, 0.0}, {0.0, 5.0, 0.0}, {0.0, 0.0, 5.0}}});
    const DensityGrid grid(cell, fft_grid_for(cell, 10.0), 10.0);
    const Atoms atoms({0}, {{0.2, 0.3, 0.4}});
    Vector<double> density("density", grid.point_count());

    atomic_starting_density(grid, atoms, {p}, density);

    const auto values = host_copy(density);
    REQUIRE(values(0) == Approx(3.0 / 125.0).epsilon(1e-12));
    REQUIRE(values(values.extent(0) - 1) == Approx(3.0 / 125.0).epsilon(1e-12));
}

}  // namespace amped::density_test
