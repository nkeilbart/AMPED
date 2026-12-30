// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/ground_state.hpp"

#include "amped/device/allocation_counter.hpp"
#include "amped/pseudopotential/testing.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <numbers>
#include <optional>
#include <vector>

namespace amped::ground_state_test {

using Catch::Approx;

namespace {

constexpr int band_count = 8;

/// A model atom with four valence electrons: the potential of a Gaussian
/// charge, -Z erf(r / (sqrt(2) w)) / r, one s projector, and a Gaussian
/// atomic density.
Pseudopotential model_atom() {
    const double charge = 4.0;
    const double width = 0.6;
    Pseudopotential p = testing::empty_pseudopotential(12.0, 2401);
    p.valence_charge = charge;
    for (std::size_t i = 0; i < p.radius.size(); ++i) {
        const double r = p.radius[i];
        const double scaled = r / (std::numbers::sqrt2 * width);
        // The limit at r = 0 is -Z sqrt(2 / pi) / w.
        p.local_potential[i] = r == 0 ? -charge * std::sqrt(2 / std::numbers::pi) / width
                                      : -charge * std::erf(scaled) / r;
        p.atomic_density.push_back(4 * std::numbers::pi * r * r * charge /
                                   std::pow(2 * std::numbers::pi, 1.5) * std::exp(-r * r / 2));
    }
    testing::add_gaussian_projector(p, 0, 0.7);
    p.coupling = {1.5};
    return p;
}

/// Two model atoms in a skewed cell, with two k-points: 8 electrons, so the
/// lowest four of the eight bands are full.
struct Model {
    static constexpr double cutoff = 8.0;

    Cell cell{{{{8.0, 0.3, 0.0}, {0.0, 7.5, 0.4}, {0.2, 0.0, 8.5}}}};
    GridShape shape = fft_grid_for(cell, 4 * cutoff);
    KPoints kpoints = monkhorst_pack({2, 1, 1});
    PlaneWaveBasis basis{cell, shape, kpoints, cutoff};
    DensityGrid density_grid{cell, shape, 4 * cutoff};
    Atoms atoms{{0, 0}, {{0.1, 0.15, 0.2}, {0.45, 0.4, 0.5}}};
    std::vector<Pseudopotential> species{model_atom()};
    NonlocalProjectors projectors{basis, atoms, species};
    PhysicalSystem system{.basis = basis,
                          .density_grid = density_grid,
                          .atoms = atoms,
                          .pseudopotentials = species,
                          .projectors = projectors,
                          .functional = xc::Functional::pbe};
};

struct Result {
    ScfIteration last;
    double first_energy = 0;
    double electrons_in_density = 0;
    std::vector<double> lowest_eigenvalues;
    int allocations_after_second_iteration = 0;
};

template <typename Real>
Result ground_state(const Model& model, const ScfOptions& options = {}) {
    WorkspaceShape shape;
    shape.kpoints = model.kpoints.count();
    shape.bands = band_count;
    shape.coefficients = model.basis.size();
    shape.grid = model.shape;
    shape.fft_bands = 4;
    shape.projectors = model.projectors.count();
    Workspace<Real> workspace(shape);
    LinearAlgebra linear_algebra(
        LinearAlgebraShape{.max_dimension = band_count, .max_matrices = model.kpoints.count()});
    GroundState<Real> state(model.system, workspace, linear_algebra, options);

    CoefficientBlock<Complex<Real>> psi("psi", model.kpoints.count(), band_count,
                                        model.basis.size());
    VectorBatch<Real> eigenvalues("eigenvalues", band_count, model.kpoints.count());

    Result result;
    std::optional<AllocationCounter> counter;
    result.last = state.run(psi, eigenvalues, [&](const ScfIteration& iteration) {
        if (iteration.number == 1) result.first_energy = iteration.energies.total();
        if (iteration.number == 2) counter.emplace();
    });
    if (counter) {
        result.allocations_after_second_iteration =
            static_cast<int>(counter->allocations() + counter->deep_copies());
    }

    const auto density = host_copy(state.density());
    for (std::size_t i = 0; i < density.extent(0); ++i) result.electrons_in_density += density(i);
    result.electrons_in_density *= model.density_grid.volume_per_point();
    const auto host = host_copy(eigenvalues);
    for (int band = 0; band < 4; ++band) result.lowest_eigenvalues.push_back(host(band, 0));
    return result;
}

}  // namespace

TEST_CASE("the self-consistent loop converges", "[scf]") {
    const Model model;
    const ScfOptions options;
    const Result result = ground_state<double>(model, options);

    CAPTURE(result.last.number, result.last.density_change, result.last.energies.total());
    REQUIRE(result.last.converged);
    REQUIRE(result.electrons_in_density == Approx(8.0).epsilon(1e-10));
    // The energy of the bands and their own density is variational: the
    // converged value lies below that of the first, rough iteration.
    REQUIRE(result.last.energies.total() < result.first_energy);
    REQUIRE(result.last.energies.hartree > 0);
    REQUIRE(result.last.energies.exchange_correlation < 0);
}

TEST_CASE("the converged energy does not depend on the path taken", "[scf]") {
    // A different filter and more solver passes change every intermediate
    // step, but not the self-consistent state.
    const Model model;
    ScfOptions other;
    other.solver.degree = 7;
    other.solver_passes = 2;
    other.first_solver_passes = 2;

    const Result reference = ground_state<double>(model);
    const Result result = ground_state<double>(model, other);

    REQUIRE(result.last.converged);
    REQUIRE(result.last.energies.total() == Approx(reference.last.energies.total()).epsilon(1e-9));
    for (int band = 0; band < 4; ++band) {
        REQUIRE(result.lowest_eigenvalues[band] ==
                Approx(reference.lowest_eigenvalues[band]).margin(1e-6));
    }
}

TEST_CASE("single precision bands give the energy of double to single accuracy", "[scf]") {
    const Model model;
    ScfOptions options;
    // Single precision cannot bring the density closer than its rounding.
    options.density_tolerance = 1e-5;

    const Result in_single = ground_state<float>(model, options);
    const Result in_double = ground_state<double>(model, options);

    REQUIRE(in_single.last.converged);
    REQUIRE(in_single.last.energies.total() ==
            Approx(in_double.last.energies.total()).epsilon(1e-5));
}

TEMPLATE_TEST_CASE("iterations do not allocate or copy", "[scf]", float, double) {
    const Model model;
    ScfOptions options;
    options.max_iterations = 5;
    options.density_tolerance = 0;
    const Result result = ground_state<TestType>(model, options);

    REQUIRE(result.last.number == 5);
    REQUIRE_FALSE(result.last.converged);
    REQUIRE(result.allocations_after_second_iteration == 0);
}

}  // namespace amped::ground_state_test
