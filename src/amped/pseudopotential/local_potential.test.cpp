// SPDX-License-Identifier: Apache-2.0
#include "amped/pseudopotential/local_potential.hpp"

#include "amped/device/parallel.hpp"
#include "amped/pseudopotential/testing.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace amped::local_potential_test {

using Catch::Matchers::WithinAbs;

/// The potential of a Gaussian charge of total charge -Z: V(r) = -Z erf(r / (sqrt(2) width)) / r.
/// Its form factor is -4 pi Z exp(-q^2 width^2 / 2) / q^2.
Pseudopotential gaussian_charge(double charge, double width) {
    Pseudopotential p = testing::empty_pseudopotential(12.0, 2401);
    p.valence_charge = charge;
    const double limit = -charge * std::sqrt(2 / std::numbers::pi) / width;
    for (std::size_t i = 0; i < p.radius.size(); ++i) {
        const double r = p.radius[i];
        p.local_potential[i] =
            (r == 0) ? limit : -charge * std::erf(r / (std::numbers::sqrt2 * width)) / r;
    }
    return p;
}

/// A sum of Gaussians centred on the atom and its periodic images.
double periodic_gaussians(const Cell& cell, const Vector3& point, const Vector3& atom,
                          double amplitude, double width) {
    double sum = 0;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            for (int k = -2; k <= 2; ++k) {
                const Vector3 offset = combination(
                    {point[0] - atom[0] + i, point[1] - atom[1] + j, point[2] - atom[2] + k},
                    cell.lattice_vectors());
                sum += amplitude * std::exp(-dot(offset, offset) / (2 * width * width));
            }
        }
    }
    return sum;
}

TEST_CASE("the form factor of a Gaussian charge is known in closed form",
          "[pseudopotential][local]") {
    const double charge = 4.0;
    const double width = 0.5;
    const LocalFormFactor form_factor(gaussian_charge(charge, width), 12.0);

    for (const double q : {0.05, 0.7, 2.0, 5.5, 11.9}) {
        const double expected =
            -4 * std::numbers::pi * charge * std::exp(-q * q * width * width / 2) / (q * q);
        REQUIRE_THAT(form_factor(q), WithinAbs(expected, 1e-7));
    }
}

TEST_CASE("the form factor at q = 0 is what remains without the Coulomb tail",
          "[pseudopotential][local]") {
    // 4 pi * integral of r^2 (V(r) + Z/r) dr = 4 pi Z * integral of r erfc(r / (sqrt(2) w)) dr
    //                                        = 2 pi Z w^2.
    const double charge = 4.0;
    const double width = 0.5;
    const LocalFormFactor form_factor(gaussian_charge(charge, width), 12.0);

    REQUIRE_THAT(form_factor(0.0), WithinAbs(2 * std::numbers::pi * charge * width * width, 1e-8));
}

TEST_CASE("a potential without ion charge needs no tail correction", "[pseudopotential][local]") {
    Pseudopotential p = testing::empty_pseudopotential(10.0, 2001);
    testing::set_gaussian_potential(p, -1.5, 0.7);
    const LocalFormFactor form_factor(p, 8.0);

    for (const double q : {0.0, 0.3, 2.5, 7.0}) {
        const double expected = -1.5 * std::pow(2 * std::numbers::pi, 1.5) * std::pow(0.7, 3) *
                                std::exp(-q * q * 0.49 / 2);
        REQUIRE_THAT(form_factor(q), WithinAbs(expected, 1e-8));
    }
}

TEST_CASE("the potential on the grid is the sum over atoms and their images",
          "[pseudopotential][local]") {
    // Two species of Gaussian potentials in a skewed cell. The Gaussians are
    // wide enough that their transform is negligible at the cutoff, so the
    // grid values must equal the direct sum in real space.
    const Cell cell({{{8.0, 0.4, -0.3}, {0.6, 7.5, 0.5}, {-0.2, 0.7, 9.0}}});
    const double density_cutoff = 45.0;
    const GridShape shape = fft_grid_for(cell, density_cutoff);
    const PlaneWaveBasis density_basis(cell, shape, gamma_point(), density_cutoff);

    std::vector<Pseudopotential> species(2, testing::empty_pseudopotential(10.0, 2001));
    testing::set_gaussian_potential(species[0], -2.0, 0.8);
    testing::set_gaussian_potential(species[1], 1.2, 1.0);
    const Atoms atoms{{0, 1, 0}, {{0.1, 0.2, 0.3}, {0.6, 0.55, 0.8}, {0.9, 0.05, 0.45}}};

    Vector<double> potential("potential", static_cast<std::size_t>(shape[0]) * shape[1] * shape[2]);
    local_pseudopotential(density_basis, atoms, species, potential);
    const auto on_grid = host_copy(potential);

    // Compare on a sample of grid points spread over the cell.
    for (int x = 0; x < shape[0]; x += 5) {
        for (int y = 1; y < shape[1]; y += 7) {
            for (int z = 2; z < shape[2]; z += 6) {
                const Vector3 point = {static_cast<double>(x) / shape[0],
                                       static_cast<double>(y) / shape[1],
                                       static_cast<double>(z) / shape[2]};
                const double expected =
                    periodic_gaussians(cell, point, atoms.fractional()[0], -2.0, 0.8) +
                    periodic_gaussians(cell, point, atoms.fractional()[1], 1.2, 1.0) +
                    periodic_gaussians(cell, point, atoms.fractional()[2], -2.0, 0.8);
                REQUIRE_THAT(on_grid((x * shape[1] + y) * shape[2] + z), WithinAbs(expected, 1e-7));
            }
        }
    }
}

TEST_CASE("the local potential refuses atoms and grids that do not fit",
          "[pseudopotential][local]") {
    const Cell cell({{{8, 0, 0}, {0, 8, 0}, {0, 0, 8}}});
    const PlaneWaveBasis basis(cell, {15, 15, 15}, gamma_point(), 10.0);
    const std::vector<Pseudopotential> species(1, testing::empty_pseudopotential(10.0, 2001));
    const Vector<double> potential("potential", 15 * 15 * 15);
    const Vector<double> too_short("potential", 15);

    const Atoms known({0}, {{0, 0, 0}});
    const Atoms unknown({1}, {{0, 0, 0}});
    REQUIRE_NOTHROW(local_pseudopotential(basis, known, species, potential));
    // At another k-point the plane waves are not the reciprocal lattice vectors.
    const KPoints not_gamma{.fractional = {{0.25, 0, 0}}, .weights = {1}};
    const PlaneWaveBasis wrong_basis(cell, {15, 15, 15}, not_gamma, 10.0);
    REQUIRE_THROWS_AS(local_pseudopotential(wrong_basis, known, species, potential),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(local_pseudopotential(basis, unknown, species, potential),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(local_pseudopotential(basis, known, species, too_short),
                      std::invalid_argument);
}

}  // namespace amped::local_potential_test
