// SPDX-License-Identifier: Apache-2.0
#include "amped/eigensolver/davidson_solver.hpp"

#include "amped/device/allocation_counter.hpp"
#include "amped/eigensolver/single_precision_solver.hpp"
#include "amped/eigensolver/testing.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>
#include <concepts>
#include <functional>
#include <stdexcept>
#include <vector>

namespace amped::davidson_solver_test {

namespace {

using System = testing::ModelSystem;

constexpr int band_count = 12;
/// The highest bands of a block converge last.
constexpr int compared_bands = 8;

template <typename Real>
testing::SolverSetup<Real> setup_for(const System& system, const DavidsonOptions& options = {}) {
    return {.system = system,
            .band_count = band_count,
            .scratch_blocks = davidson_scratch_blocks(options),
            .matrix_dimension = davidson_matrix_dimension(options, band_count)};
}

/// The largest error of the lowest eigenvalues.
template <typename Real>
double largest_error(const VectorBatch<Real>& eigenvalues,
                     const std::vector<std::vector<double>>& reference) {
    const auto host = host_copy(eigenvalues);
    double largest = 0;
    for (std::size_t k = 0; k < reference.size(); ++k) {
        for (int band = 0; band < compared_bands; ++band) {
            largest = std::max(largest, std::abs(host(band, k) - reference[k][band]));
        }
    }
    return largest;
}

}  // namespace

TEMPLATE_TEST_CASE("Davidson iterations give the eigenvalues of the full matrix", "[eigensolver]",
                   float, double) {
    using Real = TestType;
    const System system;
    const DavidsonOptions options{.corrections = GENERATE(1, 2, 3, 4)};
    auto setup = setup_for<Real>(system, options);
    // Noise in the padding as well: it must not turn up as eigenvalues of zero.
    fill_with_noise(setup.psi);
    DavidsonSolver<Real> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra,
                                band_count, options);
    const double first_residual = solver.prepare(setup.psi, setup.eigenvalues);
    double residual = first_residual;
    // Far more than needed: corrections that are only rounding must do no harm.
    for (int i = 0; i < 30; ++i) residual = solver.iterate(setup.psi, setup.eigenvalues);

    CAPTURE(options.corrections, first_residual, residual);
    REQUIRE(residual < 1e-2 * first_residual);
    const bool single = std::same_as<Real, float>;
    REQUIRE(testing::deviation_from_orthonormal(setup.linear_algebra, setup.psi) <
            (single ? 5e-5 : 1e-11));
    const auto reference = testing::dense_eigenvalues(system, setup.potential);
    REQUIRE(largest_error(setup.eigenvalues, reference) < (single ? 2e-5 : 1e-8));
}

TEMPLATE_TEST_CASE("Davidson iterations do not depend on the zero of energy", "[eigensolver]",
                   float, double) {
    using Real = TestType;
    const System system;
    const auto reference = testing::dense_eigenvalues(system, testing::model_potential(system));
    for (const double shift : {-300.0, 300.0}) {
        auto setup = setup_for<Real>(system);
        const Vector<double> potential = setup.potential;
        for_each(
            "shift", extents(potential.extent(0)),
            AMPED_KERNEL(int point) { potential(point) += shift; });
        DavidsonSolver<Real> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra,
                                    band_count);
        solver.prepare(setup.psi, setup.eigenvalues);
        for (int i = 0; i < 30; ++i) solver.iterate(setup.psi, setup.eigenvalues);
        const VectorBatch<Real> eigenvalues = setup.eigenvalues;
        for_each(
            "shift_back", extents(eigenvalues.extent(0), eigenvalues.extent(1)),
            AMPED_KERNEL(int band, int k) { eigenvalues(band, k) -= Real(shift); });
        CAPTURE(shift);
        REQUIRE(largest_error(eigenvalues, reference) < (std::same_as<Real, float> ? 5e-3 : 1e-8));
    }
}

TEST_CASE("corrections in single precision do not limit the bands", "[eigensolver][precision]") {
    // At a high cutoff, corrections that are only rounding have large products with H.
    const System system(GENERATE(10.0, 40.0));
    const DavidsonOptions options{.corrections = GENERATE(1, 2, 3, 4)};
    auto setup = setup_for<double>(system, options);
    WorkspaceShape shape = testing::shape_for(system, band_count, 4);
    shape.coefficient_blocks = davidson_scratch_blocks_mixed(options);
    Workspace<double> workspace(shape);
    const Hamiltonian<double> hamiltonian(system.basis, system.projectors, setup.potential,
                                          workspace, setup.linear_algebra);
    BandSolverOptions solver_options;
    solver_options.davidson = options;
    SinglePrecisionSolver single(system.basis, system.projectors, setup.potential, workspace,
                                 setup.linear_algebra, solver_options, band_count);
    DavidsonSolver<double> solver(hamiltonian, workspace, setup.linear_algebra, band_count,
                                  options);
    solver.correct_with(std::bind_front(&SinglePrecisionSolver::correct, &single));

    solver.prepare(setup.psi, setup.eigenvalues);
    for (int i = 0; i < 60; ++i) solver.iterate(setup.psi, setup.eigenvalues);
    // The highest bands converge last, and not at all in this time with one correction.
    const VectorBatch<double> weights("weights", band_count, system.kpoints.count());
    for_each(
        "weights", extents(compared_bands, system.kpoints.count()),
        AMPED_KERNEL(int band, int k) { weights(band, k) = 1; });
    REQUIRE(testing::deviation_from_orthonormal(setup.linear_algebra, setup.psi) < 1e-11);
    const auto reference = testing::dense_eigenvalues(system, setup.potential);
    REQUIRE(largest_error(setup.eigenvalues, reference) < 1e-10);
    // Found in double precision throughout, unlike what iterate() returns.
    const double residual =
        rayleigh_ritz(hamiltonian, setup.linear_algebra, workspace, ProductPrecision::native,
                      setup.psi, setup.eigenvalues, weights);
    CAPTURE(options.corrections, residual);
    REQUIRE(residual < 1e-9);
}

TEST_CASE("the gain of a Davidson iteration does not depend on the cutoff", "[eigensolver]") {
    const auto iterations_to_converge = [](double cutoff) {
        const System system(cutoff);
        auto setup = setup_for<double>(system);
        DavidsonSolver<double> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra,
                                      band_count);
        fill_with_noise(setup.psi);
        solver.prepare(setup.psi, setup.eigenvalues);
        int iterations = 1;
        while (solver.iterate(setup.psi, setup.eigenvalues) > 1e-4 && iterations < 50) ++iterations;
        return iterations;
    };
    const int low = iterations_to_converge(10);
    const int high = iterations_to_converge(40);
    CAPTURE(low, high);
    REQUIRE(low < 20);
    REQUIRE(high <= low + 2);
}

TEST_CASE("the residual of Davidson iterations is that before the last correction",
          "[eigensolver]") {
    // With one correction this is the residual of the bands that iterate() is given.
    const System system;
    const DavidsonOptions options{.corrections = 1};
    auto setup = setup_for<double>(system, options);
    DavidsonSolver<double> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra,
                                  band_count, options);
    const VectorBatch<double> weights("weights", band_count, system.kpoints.count());
    for_each(
        "weights", extents(band_count, system.kpoints.count()),
        AMPED_KERNEL(int band, int k) { weights(band, k) = band < 5 ? 1.0 + k : 0.0; });
    solver.weigh_residual(weights);
    const double before = solver.prepare(setup.psi, setup.eigenvalues);
    REQUIRE(std::abs(solver.iterate(setup.psi, setup.eigenvalues) - before) < 1e-10 * before);
}

TEMPLATE_TEST_CASE("bands are improved until they are good enough, and no further", "[eigensolver]",
                   float, double) {
    using Real = TestType;
    const System system;
    auto setup = setup_for<Real>(system);
    DavidsonSolver<Real> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra,
                                band_count);
    const VectorBatch<double> weights("weights", band_count, system.kpoints.count());
    for_each(
        "weights", extents(compared_bands, system.kpoints.count()),
        AMPED_KERNEL(int band, int k) { weights(band, k) = 1; });
    solver.weigh_residual(weights);
    const double start = solver.prepare(setup.psi, setup.eigenvalues);

    const double good_enough = 1e-3;
    REQUIRE(start > 10 * good_enough);
    solver.finish_bands_below(good_enough);
    double residual = start;
    for (int i = 0; i < 20; ++i) residual = solver.iterate(setup.psi, setup.eigenvalues);
    REQUIRE(residual < good_enough);
    REQUIRE(testing::deviation_from_orthonormal(setup.linear_algebra, setup.psi) <
            (std::same_as<Real, float> ? 1e-4 : 1e-10));
    // The error of an eigenvalue is at most the residual, and much less if others are far away.
    const auto reference = testing::dense_eigenvalues(system, setup.potential);
    REQUIRE(largest_error(setup.eigenvalues, reference) < 5e-3);

    // All occupied bands are finished now. Empty ones that are not still get a correction.
    REQUIRE(solver.iterate(setup.psi, setup.eigenvalues) < good_enough);

    // And back to work on all bands.
    solver.finish_bands_below(0);
    for (int i = 0; i < 20; ++i) solver.iterate(setup.psi, setup.eigenvalues);
    REQUIRE(largest_error(setup.eigenvalues, reference) <
            (std::same_as<Real, float> ? 5e-3 : 1e-8));
}

TEST_CASE("the preconditioner keeps small kinetic energies and divides by large ones",
          "[eigensolver]") {
    const PlaneWaveTable<double> kinetic_energy("kinetic_energy", 1, 3);
    copy_from_host(std::vector<double>{0.0, 1.5, 1.5e4}, kinetic_energy);
    const VectorBatch<double> band_energy("band_energy", 3, 1);
    copy_from_host(std::vector<double>{1.0, 10.0, 0.0}, vector_at(band_energy, 0));
    const CoefficientBlock<Complex<double>> residual("residual", 1, 3, 3);
    for_each(
        "ones", extents(3, 3),
        AMPED_KERNEL(int band, int g) { residual(0, band, g) = Complex<double>(1); });
    const CoefficientBlock<Complex<double>> correction("correction", 1, 3, 3);
    BandSelection all(3, 1);
    all.select_all();
    detail::precondition(kinetic_energy, band_energy, all.selected(), residual, correction);
    const auto host = host_copy(correction);
    REQUIRE(host(0, 0, 0).real() == 1);
    REQUIRE(std::abs(host(0, 0, 1).real() - 65.0 / 81.0) < 1e-14);  // x = 1
    REQUIRE(std::abs(host(0, 0, 2).real() * 2e4 - 1) < 1e-3);       // x = 1e4
    REQUIRE(std::abs(host(0, 1, 2).real() * 2e3 - 1) < 1e-2);       // x = 1e3
    // A band without kinetic energy.
    for (int g = 0; g < 3; ++g) REQUIRE(std::isfinite(host(0, 2, g).real()));
}

TEST_CASE("each slot gets the correction of its own band", "[eigensolver]") {
    // Band b has the residual b + 1 at every plane wave, and K = 1 without kinetic energy.
    constexpr int bands = 4;
    const PlaneWaveTable<double> kinetic_energy("kinetic_energy", 2, 3);
    const VectorBatch<double> band_energy("band_energy", bands, 2);
    fill("band_energy", band_energy, 1);
    const CoefficientBlock<Complex<double>> residual("residual", 2, bands, 3);
    for_each(
        "number", extents(2, bands, 3),
        AMPED_KERNEL(int k, int band, int g) { residual(k, band, g) = Complex<double>(band + 1); });

    BandSelection selection(bands, 2);
    selection.select_all();
    const VectorBatch<int> finished("finished", bands, 2);
    copy_from_host(std::vector<int>{1, 0, 1, 0}, vector_at(finished, 0));
    copy_from_host(std::vector<int>{0, 1, 0, 0}, vector_at(finished, 1));
    selection.drop(finished);
    REQUIRE(selection.slots() == 3);
    const CoefficientBlock<Complex<double>> correction("correction", 2, 3, 3);
    detail::precondition(kinetic_energy, band_energy, selection.selected(), residual, correction);

    const auto host = host_copy(correction);
    const std::vector<std::vector<double>> expected{{2, 4, 0},
                                                    {1, 3, 4}};  // the third slot is empty at k = 0
    for (int k = 0; k < 2; ++k) {
        for (int slot = 0; slot < 3; ++slot) {
            for (int g = 0; g < 3; ++g) {
                CAPTURE(k, slot, g);
                REQUIRE(host(k, slot, g).real() == expected[k][slot]);
            }
        }
    }
}

TEST_CASE("bands that are good enough from the start are not changed", "[eigensolver]") {
    const System system;
    auto setup = setup_for<double>(system);
    DavidsonSolver<double> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra,
                                  band_count);
    const double start = solver.prepare(setup.psi, setup.eigenvalues);
    REQUIRE(start > 1e-2);  // a correction would change them a lot
    const auto before = host_copy(setup.eigenvalues);
    solver.finish_bands_below(1e3);
    REQUIRE(std::abs(solver.iterate(setup.psi, setup.eigenvalues) - start) < 1e-10 * start);
    const auto after = host_copy(setup.eigenvalues);
    for (int k = 0; k < system.kpoints.count(); ++k) {
        for (int band = 0; band < band_count; ++band) {
            CAPTURE(k, band);
            REQUIRE(std::abs(after(band, k) - before(band, k)) < 1e-10);
        }
    }
}

TEST_CASE("corrections are limited to what the plane waves allow", "[eigensolver]") {
    const System system(1.5);
    const int plane_waves = std::ranges::min(system.basis.counts());
    REQUIRE(plane_waves >= 2 * band_count);
    REQUIRE(plane_waves < 4 * band_count);
    auto setup = setup_for<double>(system);
    DavidsonSolver<double> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra,
                                  band_count);
    solver.prepare(setup.psi, setup.eigenvalues);
    for (int i = 0; i < 20; ++i) solver.iterate(setup.psi, setup.eigenvalues);
    const auto reference = testing::dense_eigenvalues(system, setup.potential);
    REQUIRE(largest_error(setup.eigenvalues, reference) < 1e-8);

    REQUIRE_THROWS_AS(DavidsonSolver<double>(setup.hamiltonian, setup.workspace,
                                             setup.linear_algebra, plane_waves),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(DavidsonSolver<double>(setup.hamiltonian, setup.workspace,
                                             setup.linear_algebra, band_count, {.corrections = 0}),
                      std::invalid_argument);
}

TEMPLATE_TEST_CASE("a Davidson iteration does not allocate or copy", "[eigensolver]", float,
                   double) {
    using Real = TestType;
    const System system;
    auto setup = setup_for<Real>(system);
    DavidsonSolver<Real> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra,
                                band_count);
    solver.prepare(setup.psi, setup.eigenvalues);

    const AllocationCounter counter;
    for (const double good_enough : {0.0, 1e-2, 1e3}) {
        solver.finish_bands_below(good_enough);
        solver.iterate(setup.psi, setup.eigenvalues);
    }
    REQUIRE(counter.allocations() == 0);
    REQUIRE(counter.deep_copies() == 0);
}

}  // namespace amped::davidson_solver_test
