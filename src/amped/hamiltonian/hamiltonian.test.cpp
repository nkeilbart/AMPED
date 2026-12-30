// SPDX-License-Identifier: Apache-2.0
#include "amped/hamiltonian/hamiltonian.hpp"

#include "amped/device/allocation_counter.hpp"
#include "amped/pseudopotential/testing.hpp"
#include "amped/testing/helpers.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <array>
#include <cmath>
#include <map>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace amped::hamiltonian_test {

namespace {

constexpr int band_count = 5;

/// Three atoms of two species in a skewed cell, with two k-points whose plane
/// wave sets differ in size.
///   species 0: projectors with l = 0, 1, 0 (the two with l = 0 are coupled)
///   species 1: one projector with l = 2
struct System {
    static constexpr double cutoff = 10.0;

    Cell cell{{{{7.0, 0.4, -0.3}, {0.6, 6.5, 0.5}, {-0.2, 0.7, 8.0}}}};
    KPoints kpoints = monkhorst_pack({2, 1, 1}, {0, 0, 1});
    PlaneWaveBasis basis{cell, fft_grid_for(cell, 4 * cutoff), kpoints, cutoff};
    Atoms atoms{{0, 1, 0}, {{0.1, 0.2, 0.3}, {0.6, 0.55, 0.8}, {0.9, 0.05, 0.45}}};
    NonlocalProjectors projectors{basis, atoms, species()};

    static std::vector<Pseudopotential> species() {
        Pseudopotential first = testing::empty_pseudopotential(10.0, 2001);
        testing::add_gaussian_projector(first, 0, 0.7);
        testing::add_gaussian_projector(first, 1, 0.7);
        testing::add_gaussian_projector(first, 0, 0.9);
        first.coupling = {2.0, 0.0,  0.3,  //
                          0.0, -1.0, 0.0,  //
                          0.3, 0.0,  0.5};

        Pseudopotential second = testing::empty_pseudopotential(10.0, 2001);
        testing::add_gaussian_projector(second, 2, 0.7);
        second.coupling = {4.0};
        return {first, second};
    }
};

/// The scratch for applying a Hamiltonian of `system`, with room for
/// `fft_bands` bands on the grid at once.
WorkspaceShape shape_for(const System& system, int fft_bands) {
    WorkspaceShape shape;
    shape.kpoints = system.kpoints.count();
    shape.bands = band_count;
    shape.coefficients = system.basis.size();
    shape.grid = system.basis.grid();
    shape.fft_bands = fft_bands;
    shape.projectors = system.projectors.count();
    return shape;
}

/// A block of bands with different values everywhere and zeros at padding.
template <typename Real>
CoefficientBlock<Complex<Real>> sample_bands(const System& system, int seed) {
    CoefficientBlock<Complex<Real>> block("bands", system.kpoints.count(), band_count,
                                          system.basis.size());
    for (int k = 0; k < system.kpoints.count(); ++k) {
        testing::fill_with_samples(bands_at(block, k), seed + k);
    }
    const auto& grid_index = system.basis.grid_index();
    for_each(
        "clear_padding", extents(block.extent(0), block.extent(1), block.extent(2)),
        AMPED_KERNEL(int k, int band, int g) {
            if (grid_index(k, g) == PlaneWaveBasis::padding) block(k, band, g) = Complex<Real>(0);
        });
    return block;
}

/// A block to write H psi to. It starts with values everywhere, padding included, so that
/// a result that is added to them or leaves some of them standing is noticed.
template <typename Real>
CoefficientBlock<Complex<Real>> used_block_like(const CoefficientBlock<Complex<Real>>& psi) {
    CoefficientBlock<Complex<Real>> block("used_block", psi.extent(0), psi.extent(1),
                                          psi.extent(2));
    fill("use_block", block, Complex<Real>(3, -7));
    return block;
}

/// A potential on the grid of `system` with value(i) at every point whose index along
/// `axis` is i.
template <typename Value>
Vector<double> potential_by_plane(const System& system, const Value& value, int axis = 0) {
    const GridShape& grid = system.basis.grid();
    std::vector<double> values;
    for (int x = 0; x < grid[0]; ++x) {
        for (int y = 0; y < grid[1]; ++y) {
            for (int z = 0; z < grid[2]; ++z) {
                values.push_back(value(std::array<int, 3>{x, y, z}[axis]));
            }
        }
    }
    Vector<double> potential("potential", values.size());
    copy_from_host(values, potential);
    return potential;
}

template <typename Real>
constexpr Real agreement() {
    return std::same_as<Real, float> ? Real(2e-4) : Real(1e-11);
}

/// The largest |a - b| over two blocks, and the largest |b| for scale.
template <typename HostBlock, typename Expected>
void require_block_equals(const HostBlock& actual, const Expected& expected) {
    using Real = RealOf<typename HostBlock::non_const_value_type>;
    Real largest_error = 0;
    Real largest_value = 0;
    for (std::size_t k = 0; k < actual.extent(0); ++k) {
        for (std::size_t band = 0; band < actual.extent(1); ++band) {
            for (std::size_t g = 0; g < actual.extent(2); ++g) {
                const Complex<Real> wanted = expected(k, band, g);
                largest_error = std::max(largest_error, Kokkos::abs(actual(k, band, g) - wanted));
                largest_value = std::max(largest_value, Kokkos::abs(wanted));
            }
        }
    }
    REQUIRE(largest_value > 0);
    REQUIRE(largest_error < agreement<Real>() * largest_value);
}

}  // namespace

TEMPLATE_TEST_CASE("a constant potential shifts the kinetic energy", "[hamiltonian]", float,
                   double) {
    using Real = TestType;
    const System system;
    const double shift = -0.75;
    const Vector<double> potential = potential_by_plane(system, [&](int) { return shift; });

    Workspace<Real> workspace(shape_for(system, 2));
    const auto grid = workspace.grid_blocks.borrow();
    const BatchedFft<Real> fft(grid.view());
    const auto psi = sample_bands<Real>(system, 1);
    const auto h_psi = used_block_like<Real>(psi);

    apply_kinetic_and_local(system.basis, fft, potential, psi, grid.view(), h_psi);

    const auto psi_host = host_copy(psi);
    const auto kinetic = host_copy(system.basis.kinetic_energy());
    require_block_equals(host_copy(h_psi), [&](int k, int band, int g) {
        return static_cast<Real>(kinetic(k, g) + shift) * psi_host(k, band, g);
    });
}

TEMPLATE_TEST_CASE("a cosine potential couples plane waves one reciprocal vector apart",
                   "[hamiltonian]", float, double) {
    using Real = TestType;
    // V(r) = 2 v cos(b . r) has the two Fourier components V(+b) = V(-b) = v,
    // so (V psi)(G) = v [c(G - b) + c(G + b)], with c = 0 outside the basis.
    const System system;
    const double strength = 0.4;
    const int axis = GENERATE(0, 1, 2);
    const int points = system.basis.grid()[axis];
    const Vector<double> potential = potential_by_plane(
        system, [&](int i) { return 2 * strength * std::cos(2 * std::numbers::pi * i / points); },
        axis);

    Workspace<Real> workspace(shape_for(system, 2));
    const auto grid = workspace.grid_blocks.borrow();
    const BatchedFft<Real> fft(grid.view());
    const auto psi = sample_bands<Real>(system, 2);
    const auto h_psi = used_block_like<Real>(psi);

    apply_kinetic_and_local(system.basis, fft, potential, psi, grid.view(), h_psi);

    const auto psi_host = host_copy(psi);
    const auto kinetic = host_copy(system.basis.kinetic_energy());
    const auto miller = host_copy(system.basis.miller_indices());
    std::vector<std::map<std::array<int, 3>, int>> plane_wave_at(system.kpoints.count());
    for (int k = 0; k < system.kpoints.count(); ++k) {
        for (int g = 0; g < system.basis.counts()[k]; ++g) {
            plane_wave_at[k][{miller(k, g, 0), miller(k, g, 1), miller(k, g, 2)}] = g;
        }
    }
    const auto neighbour = [&](int k, int band, int g, int step) {
        std::array<int, 3> indices = {miller(k, g, 0), miller(k, g, 1), miller(k, g, 2)};
        indices[axis] += step;
        const auto found = plane_wave_at[k].find(indices);
        return found == plane_wave_at[k].end() ? Complex<Real>(0)
                                               : psi_host(k, band, found->second);
    };

    require_block_equals(host_copy(h_psi), [&](int k, int band, int g) {
        if (g >= system.basis.counts()[k]) return Complex<Real>(0);
        return static_cast<Real>(kinetic(k, g)) * psi_host(k, band, g) +
               static_cast<Real>(strength) * (neighbour(k, band, g, -1) + neighbour(k, band, g, 1));
    });
}

TEMPLATE_TEST_CASE("the nonlocal term matches the direct sum over projectors", "[hamiltonian]",
                   float, double) {
    using Real = TestType;
    using S = Complex<Real>;
    const System system;
    const NonlocalTerm<Real> nonlocal(system.projectors);
    Workspace<Real> workspace(shape_for(system, 2));
    LinearAlgebra linear_algebra(band_count);
    const auto projections = workspace.projection_batches.borrow();
    const auto coupled = workspace.projection_batches.borrow();

    // h_psi starts with other values, to see that the term is added to them.
    const auto psi = sample_bands<Real>(system, 3);
    const auto h_psi = sample_bands<Real>(system, 4);
    const auto before = host_copy(h_psi);

    nonlocal.add_to(linear_algebra, ProductPrecision::native, psi, projections.view(),
                    coupled.view(), h_psi);

    const auto psi_host = host_copy(psi);
    const auto beta = host_copy(system.projectors.values());
    const auto partner = host_copy(system.projectors.partner());
    const auto coupling = host_copy(system.projectors.coupling());
    const int projector_count = system.projectors.count();
    const auto as_real = [](const Complex<double>& value) {
        return S(static_cast<Real>(value.real()), static_cast<Real>(value.imag()));
    };

    // <beta_q | psi> for every k-point, projector and band.
    std::vector<S> projection(system.kpoints.count() * projector_count * band_count);
    const auto projection_of = [&](int k, int q, int band) -> S& {
        return projection[(k * projector_count + q) * band_count + band];
    };
    for (int k = 0; k < system.kpoints.count(); ++k) {
        for (int q = 0; q < projector_count; ++q) {
            for (int band = 0; band < band_count; ++band) {
                S sum(0);
                for (int g = 0; g < system.basis.size(); ++g) {
                    sum += Kokkos::conj(as_real(beta(k, q, g))) * psi_host(k, band, g);
                }
                projection_of(k, q, band) = sum;
            }
        }
    }

    require_block_equals(host_copy(h_psi), [&](int k, int band, int g) {
        S sum = before(k, band, g);
        for (int p = 0; p < projector_count; ++p) {
            for (int slot = 0; slot < system.projectors.partner_slots(); ++slot) {
                sum += as_real(beta(k, p, g)) * static_cast<Real>(coupling(p, slot)) *
                       projection_of(k, partner(p, slot), band);
            }
        }
        return sum;
    });
}

TEMPLATE_TEST_CASE("the Hamiltonian is the sum of its terms", "[hamiltonian]", float, double) {
    using Real = TestType;
    // The scratch has room for more bands than there are, on the grid and in the projections.
    const System system;
    const Vector<double> potential =
        potential_by_plane(system, [](int x) { return 0.1 * (x % 3) - 0.2; });
    WorkspaceShape shape = shape_for(system, band_count + 3);
    shape.bands = band_count + 2;
    Workspace<Real> workspace(shape);
    LinearAlgebra linear_algebra(band_count);
    const auto psi = sample_bands<Real>(system, 9);

    const auto sum = used_block_like<Real>(psi);
    {
        const auto grid = workspace.grid_blocks.borrow();
        const auto projections = workspace.projection_batches.borrow();
        const auto coupled = workspace.projection_batches.borrow();
        const BatchedFft<Real> fft(grid.view());
        apply_kinetic_and_local(system.basis, fft, potential, psi, grid.view(), sum);
        NonlocalTerm<Real>(system.projectors)
            .add_to(linear_algebra, ProductPrecision::native, psi, projections.view(),
                    coupled.view(), sum);
    }

    const Hamiltonian<Real> hamiltonian(system.basis, system.projectors, potential, workspace,
                                        linear_algebra);
    const auto h_psi = used_block_like<Real>(psi);
    hamiltonian.apply(psi, h_psi);

    const auto expected = host_copy(sum);
    require_block_equals(host_copy(h_psi),
                         [&](int k, int band, int g) { return expected(k, band, g); });
}

TEST_CASE("without projectors only the kinetic and the local term are left", "[hamiltonian]") {
    const System system;
    const NonlocalProjectors no_projectors(system.basis, Atoms({0}, {{0, 0, 0}}),
                                           {testing::empty_pseudopotential(10.0, 2001)});
    REQUIRE(no_projectors.count() == 0);
    const double shift = -0.75;
    const Vector<double> potential = potential_by_plane(system, [&](int) { return shift; });
    WorkspaceShape shape = shape_for(system, 2);
    shape.projectors = 0;
    Workspace<double> workspace(shape);
    LinearAlgebra linear_algebra(band_count);
    const Hamiltonian<double> hamiltonian(system.basis, no_projectors, potential, workspace,
                                          linear_algebra);
    const auto psi = sample_bands<double>(system, 10);
    const auto h_psi = used_block_like<double>(psi);
    hamiltonian.apply(psi, h_psi);

    const auto psi_host = host_copy(psi);
    const auto kinetic = host_copy(system.basis.kinetic_energy());
    require_block_equals(host_copy(h_psi), [&](int k, int band, int g) {
        return (kinetic(k, g) + shift) * psi_host(k, band, g);
    });
}

TEST_CASE("a block for the result with too few bands is refused", "[hamiltonian]") {
    const System system;
    const Vector<double> potential = potential_by_plane(system, [](int) { return 1.0; });
    Workspace<double> workspace(shape_for(system, 2));
    LinearAlgebra linear_algebra(band_count);
    const Hamiltonian<double> hamiltonian(system.basis, system.projectors, potential, workspace,
                                          linear_algebra);
    const auto psi = sample_bands<double>(system, 11);
    const CoefficientBlock<Complex<double>> too_small("too_small", psi.extent(0), band_count - 1,
                                                      psi.extent(2));
    REQUIRE_THROWS_AS(hamiltonian.apply(psi, too_small), std::invalid_argument);
    REQUIRE_THROWS_AS(hamiltonian.apply(psi, psi), std::invalid_argument);
}

TEMPLATE_TEST_CASE("unused bands of the grid scratch do not overflow", "[hamiltonian]", float,
                   double) {
    using Real = TestType;
    const System system;
    const Vector<double> potential = potential_by_plane(system, [](int) { return -0.3; });
    Workspace<Real> workspace(shape_for(system, band_count + 1));
    const auto grid = workspace.grid_blocks.borrow();
    fill("use_grid", grid.view(), Complex<Real>(1));
    const BatchedFft<Real> fft(grid.view());
    const auto psi = sample_bands<Real>(system, 12);
    const auto h_psi = used_block_like<Real>(psi);
    apply_kinetic_and_local(system.basis, fft, potential, psi, grid.view(), h_psi);

    const auto points = flattened(grid.view());
    const auto left = max_over<Real>(
        "left_in_unused_band", extents(points.extent(0), points.extent(2)),
        AMPED_KERNEL(int k, int point, Real& largest) {
            largest = Kokkos::max(largest, Kokkos::abs(points(k, band_count, point)));
        });
    REQUIRE(left == 0);
}

TEMPLATE_TEST_CASE("the Hamiltonian is Hermitian", "[hamiltonian]", float, double) {
    using Real = TestType;
    using S = Complex<Real>;
    const System system;
    const int nx = system.basis.grid()[0];
    const Vector<double> potential = potential_by_plane(
        system, [&](int x) { return -0.5 + 0.3 * std::sin(2 * std::numbers::pi * x / nx); });

    Workspace<Real> workspace(shape_for(system, 2));
    LinearAlgebra linear_algebra(band_count);
    const Hamiltonian<Real> hamiltonian(system.basis, system.projectors, potential, workspace,
                                        linear_algebra);
    const auto psi = sample_bands<Real>(system, 5);
    const auto h_psi = used_block_like<Real>(psi);
    hamiltonian.apply(psi, h_psi);

    // <psi_i | H psi_j> must equal the conjugate of <psi_j | H psi_i>.
    DenseMatrix<S> matrix("matrix", band_count, band_count);
    for (int k = 0; k < system.kpoints.count(); ++k) {
        linear_algebra.overlap<S>(bands_at(psi, k), bands_at(h_psi, k), matrix);
        const auto elements = host_copy(matrix);
        Real largest_error = 0;
        Real largest_value = 0;
        for (int i = 0; i < band_count; ++i) {
            for (int j = 0; j < band_count; ++j) {
                largest_error = std::max(
                    largest_error, Kokkos::abs(elements(i, j) - Kokkos::conj(elements(j, i))));
                largest_value = std::max(largest_value, Kokkos::abs(elements(i, j)));
            }
        }
        REQUIRE(largest_error < agreement<Real>() * largest_value);
    }
}

TEMPLATE_TEST_CASE("the result does not depend on how many bands go on the grid at once",
                   "[hamiltonian]", float, double) {
    using Real = TestType;
    const System system;
    const Vector<double> potential =
        potential_by_plane(system, [](int x) { return 0.1 * (x % 3) - 0.2; });
    const auto psi = sample_bands<Real>(system, 6);
    LinearAlgebra linear_algebra(band_count);

    const auto h_psi_with = [&](int fft_bands) {
        Workspace<Real> workspace(shape_for(system, fft_bands));
        const Hamiltonian<Real> hamiltonian(system.basis, system.projectors, potential, workspace,
                                            linear_algebra);
        const auto h_psi = used_block_like<Real>(psi);
        hamiltonian.apply(psi, h_psi);
        return host_copy(h_psi);
    };

    // Five bands: all at once, two at a time with one left over, one at a time.
    const auto all_at_once = h_psi_with(band_count);
    for (const int fft_bands : {2, 1}) {
        require_block_equals(h_psi_with(fft_bands),
                             [&](int k, int band, int g) { return all_at_once(k, band, g); });
    }
}

TEST_CASE("single precision agrees with double precision", "[hamiltonian]") {
    const System system;
    const Vector<double> potential =
        potential_by_plane(system, [](int x) { return 0.1 * (x % 3) - 0.2; });
    LinearAlgebra linear_algebra(band_count);

    const auto h_psi_in = [&]<typename Real>(Real /*precision*/) {
        Workspace<Real> workspace(shape_for(system, 2));
        const Hamiltonian<Real> hamiltonian(system.basis, system.projectors, potential, workspace,
                                            linear_algebra);
        const auto psi = sample_bands<Real>(system, 7);
        const auto h_psi = used_block_like<Real>(psi);
        hamiltonian.apply(psi, h_psi);
        return host_copy(h_psi);
    };

    const auto in_double = h_psi_in(double{});
    require_block_equals(h_psi_in(float{}), [&](int k, int band, int g) {
        return Complex<float>(static_cast<float>(in_double(k, band, g).real()),
                              static_cast<float>(in_double(k, band, g).imag()));
    });
}

TEMPLATE_TEST_CASE("applying the Hamiltonian does not allocate or copy", "[hamiltonian]", float,
                   double) {
    using Real = TestType;
    const System system;
    const Vector<double> potential = potential_by_plane(system, [](int) { return -0.3; });
    Workspace<Real> workspace(shape_for(system, 2));
    LinearAlgebra linear_algebra(band_count);
    const Hamiltonian<Real> hamiltonian(system.basis, system.projectors, potential, workspace,
                                        linear_algebra);
    const auto psi = sample_bands<Real>(system, 8);
    const auto h_psi = used_block_like<Real>(psi);

    AllocationCounter counter;
    for (int repetition = 0; repetition < 3; ++repetition) hamiltonian.apply(psi, h_psi);

    REQUIRE(counter.allocations() == 0);
    REQUIRE(counter.deep_copies() == 0);
}

TEST_CASE("in double precision the projectors are shared, not copied", "[hamiltonian]") {
    const System system;
    AllocationCounter counter;
    const NonlocalTerm<double> nonlocal(system.projectors);

    REQUIRE(counter.allocations() == 0);
    REQUIRE(nonlocal.projector_count() == system.projectors.count());
}

}  // namespace amped::hamiltonian_test
