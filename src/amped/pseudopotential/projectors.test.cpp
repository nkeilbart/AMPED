// SPDX-License-Identifier: Apache-2.0
#include "amped/pseudopotential/projectors.hpp"

#include "amped/basis/transfer.hpp"
#include "amped/device/fft.hpp"
#include "amped/device/parallel.hpp"
#include "amped/pseudopotential/spherical_harmonics.hpp"
#include "amped/pseudopotential/testing.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <complex>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace amped::projectors_test {

using Catch::Matchers::WithinAbs;

/// Two species in a skewed cell, with two k-points of different size.
///   species 0: projectors with l = 0, 1, 0 (two for l = 0, coupled to each other)
///   species 1: one projector with l = 2
struct Fixture {
    static constexpr double cutoff = 20.0;
    static constexpr double width_a = 0.7;
    static constexpr double width_b = 0.9;

    Cell cell{{{{7.0, 0.4, -0.3}, {0.6, 6.5, 0.5}, {-0.2, 0.7, 8.0}}}};
    KPoints kpoints = monkhorst_pack({2, 1, 1}, {0, 0, 1});
    PlaneWaveBasis basis{cell, fft_grid_for(cell, 4 * cutoff), kpoints, cutoff};
    Atoms atoms{{0, 1, 0}, {{0.1, 0.2, 0.3}, {0.6, 0.55, 0.8}, {0.9, 0.05, 0.45}}};
    std::vector<Pseudopotential> species;

    Fixture() {
        Pseudopotential first = testing::empty_pseudopotential(10.0, 2001);
        testing::add_gaussian_projector(first, 0, width_a);
        testing::add_gaussian_projector(first, 1, width_a);
        testing::add_gaussian_projector(first, 0, width_b);
        first.coupling = {2.0, 0.0,  0.3,  //
                          0.0, -1.0, 0.0,  //
                          0.3, 0.0,  0.5};

        Pseudopotential second = testing::empty_pseudopotential(10.0, 2001);
        testing::add_gaussian_projector(second, 2, width_a);
        second.coupling = {4.0};

        species = {first, second};
    }
};

/// The closed-form value of a Gaussian projector for one plane wave.
std::complex<double> expected_projector(const Fixture& f, int k, const Vector3& miller, int atom,
                                        int l, int m, double width) {
    const Vector3& fractional_k = f.kpoints.fractional[k];
    const Vector3 fractional = {fractional_k[0] + miller[0], fractional_k[1] + miller[1],
                                fractional_k[2] + miller[2]};
    const Vector3 q = f.cell.wave_vector(fractional);

    const std::complex<double> i(0, 1);
    const double angle = -2 * std::numbers::pi * dot(fractional, f.atoms.fractional()[atom]);
    return 4 * std::numbers::pi / std::sqrt(f.cell.volume()) * std::pow(-i, l) *
           real_spherical_harmonic(l, m, q) *
           testing::gaussian_projector_transform(l, width, norm(q)) * std::exp(i * angle);
}

TEST_CASE("projectors are counted and ordered atom by atom", "[pseudopotential][projectors]") {
    const Fixture f;
    const NonlocalProjectors projectors(f.basis, f.atoms, f.species);

    // Species 0 has 1 + 3 + 1 projectors, species 1 has 5.
    REQUIRE(projectors.count() == 5 + 5 + 5);
    REQUIRE(projectors.values().extent(0) == 2);
    REQUIRE(projectors.values().extent(1) == 15);
    REQUIRE(std::cmp_equal(projectors.values().extent(2), f.basis.size()));
}

TEST_CASE("projector values match the closed form for Gaussians", "[pseudopotential][projectors]") {
    const Fixture f;
    const NonlocalProjectors projectors(f.basis, f.atoms, f.species);
    const auto values = host_copy(projectors.values());
    const auto miller = host_copy(f.basis.miller_indices());

    struct Case {
        int projector;
        int atom;
        int l;
        int m;
        double width;
    };
    // Atom 0 holds projectors 0-4, atom 1 holds 5-9, atom 2 holds 10-14.
    const std::vector<Case> cases = {
        {.projector = 0, .atom = 0, .l = 0, .m = 0, .width = Fixture::width_a},
        {.projector = 1, .atom = 0, .l = 1, .m = -1, .width = Fixture::width_a},
        {.projector = 3, .atom = 0, .l = 1, .m = 1, .width = Fixture::width_a},
        {.projector = 4, .atom = 0, .l = 0, .m = 0, .width = Fixture::width_b},
        {.projector = 5, .atom = 1, .l = 2, .m = -2, .width = Fixture::width_a},
        {.projector = 8, .atom = 1, .l = 2, .m = 1, .width = Fixture::width_a},
        {.projector = 12, .atom = 2, .l = 1, .m = 0, .width = Fixture::width_a},
    };

    for (int k = 0; k < 2; ++k) {
        for (const Case& c : cases) {
            for (int g = 0; g < f.basis.counts()[k]; g += 17) {
                const Vector3 m = {static_cast<double>(miller(k, g, 0)),
                                   static_cast<double>(miller(k, g, 1)),
                                   static_cast<double>(miller(k, g, 2))};
                const auto expected = expected_projector(f, k, m, c.atom, c.l, c.m, c.width);
                REQUIRE_THAT(values(k, c.projector, g).real(), WithinAbs(expected.real(), 1e-9));
                REQUIRE_THAT(values(k, c.projector, g).imag(), WithinAbs(expected.imag(), 1e-9));
            }
        }
    }
}

/// The Bloch sum of a Gaussian projector: sum_R exp(i k . R) beta(r - tau - R), with
/// beta(d) = d^l exp(-d^2 / (2 width^2)) Y_lm(d).
std::complex<double> bloch_sum(const Cell& cell, const Vector3& k, const Vector3& offset, int l,
                               int m, double width) {
    std::complex<double> sum = 0;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            for (int n = -2; n <= 2; ++n) {
                const Vector3 lattice = {1.0 * i, 1.0 * j, 1.0 * n};
                const Vector3 d = combination({offset[0] - i, offset[1] - j, offset[2] - n},
                                              cell.lattice_vectors());
                const double radial =
                    std::pow(norm(d), l) * std::exp(-dot(d, d) / (2 * width * width));
                sum += std::polar(radial * real_spherical_harmonic(l, m, d),
                                  2 * std::numbers::pi * dot(k, lattice));
            }
        }
    }
    return sum;
}

TEST_CASE("projectors in real space are the functions around their atoms",
          "[pseudopotential][projectors]") {
    // Independent of the formula in reciprocal space: it fixes the prefactor, (-i)^l, the
    // sign of the phase and the orientation of the harmonics. Gamma includes G = 0.
    const double width = 0.9;
    const double cutoff = 50.0;
    const Cell cell({{{7.0, 0.4, -0.3}, {0.6, 6.5, 0.5}, {-0.2, 0.7, 8.0}}});
    const KPoints kpoints{.fractional = {{0, 0, 0}, {0.2, -0.3, 0.4}}, .weights = {0.5, 0.5}};
    // Larger than Gamma needs: the sphere of the second k-point is off centre.
    const GridShape shape = fft_grid_for(cell, 1.2 * cutoff);
    const PlaneWaveBasis basis(cell, shape, kpoints, cutoff);
    const Vector3 tau = {0.1, 0.7, 0.35};

    Pseudopotential species = testing::empty_pseudopotential(10.0, 2001);
    for (int l = 0; l <= 3; ++l) testing::add_gaussian_projector(species, l, width);
    species.coupling.assign(16, 0.0);
    const NonlocalProjectors projectors(basis, Atoms({0}, {tau}), {species});

    GridBlock<Complex<double>> grid("grid", 2, projectors.count(), shape[0], shape[1], shape[2]);
    coefficients_to_grid<double>(basis, projectors.values(),
                                 {.first = 0, .count = projectors.count()}, grid);
    BatchedFft<double>(grid).to_real(grid);
    const auto on_grid = host_copy(grid);

    for (int k = 0; k < 2; ++k) {
        int p = 0;
        for (int l = 0; l <= 3; ++l) {
            for (int m = -l; m <= l; ++m, ++p) {
                for (int x = 0; x < shape[0]; x += 7) {
                    const int y = (3 * x + 1) % shape[1];
                    const int z = (5 * x + 2) % shape[2];
                    const Vector3 r = {static_cast<double>(x) / shape[0],
                                       static_cast<double>(y) / shape[1],
                                       static_cast<double>(z) / shape[2]};
                    const Vector3 offset = {r[0] - tau[0], r[1] - tau[1], r[2] - tau[2]};
                    const std::complex<double> expected =
                        bloch_sum(cell, kpoints.fractional[k], offset, l, m, width);
                    const std::complex<double> periodic(on_grid(k, p, x, y, z).real(),
                                                        on_grid(k, p, x, y, z).imag());
                    const std::complex<double> actual =
                        periodic / std::sqrt(cell.volume()) *
                        std::polar(1.0, 2 * std::numbers::pi * dot(kpoints.fractional[k], r));
                    CAPTURE(k, l, m, x, y, z);
                    REQUIRE_THAT(actual.real(), WithinAbs(expected.real(), 1e-7));
                    REQUIRE_THAT(actual.imag(), WithinAbs(expected.imag(), 1e-7));
                }
            }
        }
    }
}

TEST_CASE("projectors are zero at padding entries", "[pseudopotential][projectors]") {
    const Fixture f;
    const NonlocalProjectors projectors(f.basis, f.atoms, f.species);
    const auto values = host_copy(projectors.values());

    int padded = 0;
    for (int k = 0; k < 2; ++k) {
        for (int g = f.basis.counts()[k]; g < f.basis.size(); ++g) {
            for (int p = 0; p < projectors.count(); ++p) {
                REQUIRE(values(k, p, g) == Complex<double>(0));
            }
            ++padded;
        }
    }
    REQUIRE(padded > 0);
}

TEST_CASE("projectors on one atom overlap as their radial integrals say",
          "[pseudopotential][projectors]") {
    // sum_G conj(<k+G|beta_p>) <k+G|beta_q> approaches the overlap of the two
    // projectors in real space: zero unless (l, m) agree, and then the
    // integral of r^2 beta_p(r) beta_q(r) dr. For Gaussians
    // r^l exp(-r^2 / 2 a^2) and r^l exp(-r^2 / 2 b^2) that integral is
    // Gamma(l + 3/2) / 2 * c^(2l+3) with 1/c^2 = (1/a^2 + 1/b^2) / 2.
    const Fixture f;
    const NonlocalProjectors projectors(f.basis, f.atoms, f.species);
    const auto values = host_copy(projectors.values());

    const auto overlap = [&](int k, int p, int q) {
        std::complex<double> sum = 0;
        for (int g = 0; g < f.basis.counts()[k]; ++g) {
            const Complex<double> a = values(k, p, g);
            const Complex<double> b = values(k, q, g);
            sum += std::conj(std::complex<double>(a.real(), a.imag())) *
                   std::complex<double>(b.real(), b.imag());
        }
        return sum;
    };
    const auto radial_overlap = [](int l, double a, double b) {
        const double c = std::sqrt(2 / (1 / (a * a) + 1 / (b * b)));
        return 0.5 * std::tgamma(l + 1.5) * std::pow(c, 2 * l + 3);
    };
    const double a = Fixture::width_a;
    const double b = Fixture::width_b;

    for (int k = 0; k < 2; ++k) {
        // Atom 0: projector 0 is (l=0, a), 1-3 are (l=1, a), 4 is (l=0, b).
        REQUIRE_THAT(overlap(k, 0, 0).real(), WithinAbs(radial_overlap(0, a, a), 1e-6));
        REQUIRE_THAT(overlap(k, 2, 2).real(), WithinAbs(radial_overlap(1, a, a), 1e-6));
        REQUIRE_THAT(overlap(k, 0, 4).real(), WithinAbs(radial_overlap(0, a, b), 1e-6));
        REQUIRE_THAT(std::abs(overlap(k, 0, 2)), WithinAbs(0.0, 1e-6));
        REQUIRE_THAT(std::abs(overlap(k, 1, 3)), WithinAbs(0.0, 1e-6));

        // Atom 1: five projectors with l = 2.
        REQUIRE_THAT(overlap(k, 6, 6).real(), WithinAbs(radial_overlap(2, a, a), 1e-6));
        REQUIRE_THAT(std::abs(overlap(k, 5, 9)), WithinAbs(0.0, 1e-6));
    }
}

TEST_CASE("each projector is coupled to those with the same atom, l and m",
          "[pseudopotential][projectors]") {
    const Fixture f;
    const NonlocalProjectors projectors(f.basis, f.atoms, f.species);
    const auto partner = host_copy(projectors.partner());
    const auto coupling = host_copy(projectors.coupling());

    // Species 0 has two l = 0 projectors, so two slots are needed.
    REQUIRE(projectors.partner_slots() == 2);

    // Atom 0, first l = 0 projector: coupled to itself and to projector 4.
    REQUIRE(partner(0, 0) == 0);
    REQUIRE(coupling(0, 0) == 2.0);
    REQUIRE(partner(0, 1) == 4);
    REQUIRE(coupling(0, 1) == 0.3);

    // Atom 0, second l = 0 projector: the same pair from the other side.
    REQUIRE(partner(4, 0) == 0);
    REQUIRE(coupling(4, 0) == 0.3);
    REQUIRE(partner(4, 1) == 4);
    REQUIRE(coupling(4, 1) == 0.5);

    // An l = 1 projector has one partner; the unused slot points at itself.
    REQUIRE(partner(2, 0) == 2);
    REQUIRE(coupling(2, 0) == -1.0);
    REQUIRE(partner(2, 1) == 2);
    REQUIRE(coupling(2, 1) == 0.0);

    // Atom 1 (species 1) and atom 2 (species 0 again, shifted by ten).
    REQUIRE(partner(7, 0) == 7);
    REQUIRE(coupling(7, 0) == 4.0);
    REQUIRE(partner(10, 1) == 14);
    REQUIRE(coupling(10, 1) == 0.3);
}

TEST_CASE("what a file holds beyond the end of a projector is not used",
          "[pseudopotential][projectors]") {
    Fixture f;
    const NonlocalProjectors expected(f.basis, f.atoms, f.species);

    // The Gaussians have vanished at 9 bohr, point 1801 of the mesh. The integrals go to
    // the largest end of the species; one projector ends earlier.
    for (Pseudopotential& species : f.species) {
        for (RadialProjector& projector : species.projectors) {
            projector.points = 1801;
            for (std::size_t i = 1801; i < projector.values.size(); ++i) projector.values[i] = 1.0;
        }
    }
    f.species[0].projectors[1].points = 1701;
    const NonlocalProjectors projectors(f.basis, f.atoms, f.species);

    const auto a = host_copy(expected.values());
    const auto b = host_copy(projectors.values());
    for (int p = 0; p < projectors.count(); ++p) {
        for (int g = 0; g < f.basis.counts()[0]; g += 31) {
            REQUIRE_THAT(b(0, p, g).real(), WithinAbs(a(0, p, g).real(), 1e-12));
            REQUIRE_THAT(b(0, p, g).imag(), WithinAbs(a(0, p, g).imag(), 1e-12));
        }
    }
}

TEST_CASE("a species without projectors is allowed", "[pseudopotential][projectors]") {
    const Fixture f;
    const std::vector<Pseudopotential> local_only(2, testing::empty_pseudopotential(10.0, 2001));
    REQUIRE(NonlocalProjectors(f.basis, f.atoms, local_only).count() == 0);
}

TEST_CASE("unknown species and incomplete pseudopotentials are rejected",
          "[pseudopotential][projectors]") {
    Fixture f;
    const Atoms atoms({0, 2}, {{0, 0, 0}, {0.5, 0.5, 0.5}});
    REQUIRE_THROWS_AS(NonlocalProjectors(f.basis, atoms, f.species), std::invalid_argument);

    const auto rejects = [&](const auto& spoil) {
        std::vector<Pseudopotential> species = f.species;
        spoil(species[0]);
        REQUIRE_THROWS_AS(NonlocalProjectors(f.basis, f.atoms, species), std::invalid_argument);
    };
    rejects([](Pseudopotential& p) { p.projectors[0].angular_momentum = 4; });
    rejects([](Pseudopotential& p) { p.projectors[0].points = 0; });
    rejects([](Pseudopotential& p) { p.projectors[0].points = p.radius.size() + 1; });
    rejects([](Pseudopotential& p) { p.projectors[0].values.pop_back(); });
    rejects([](Pseudopotential& p) { p.coupling.pop_back(); });
}

}  // namespace amped::projectors_test
