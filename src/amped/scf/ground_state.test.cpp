// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/ground_state.hpp"

#include "amped/device/allocation_counter.hpp"
#include "amped/pseudopotential/testing.hpp"
#include "amped/symmetry/irreducible_kpoints.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <concepts>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <vector>

namespace amped::ground_state_test {

using Catch::Approx;

namespace {

/// A model atom with `charge` valence electrons: the potential of a Gaussian
/// charge, -Z erf(r / (sqrt(2) w)) / r, one s projector, and a Gaussian
/// atomic density.
Pseudopotential model_atom(double charge = 4.0) {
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
/// lowest four of the eight bands are full. Or the same cell repeated along the third
/// axis, with the gamma point only.
struct Model {
    static constexpr double cutoff = 8.0;

    int repeats = 1;
    int occupied_bands = 4 * repeats;
    int band_count = repeats == 1 ? 8 : occupied_bands + 8;
    Cell cell{{{{8.0, 0.3, 0.0}, {0.0, 7.5, 0.4}, {0.2 * repeats, 0.0, 8.5 * repeats}}}};
    GridShape shape = fft_grid_for(cell, 4 * cutoff);
    KPoints kpoints = repeats == 1 ? monkhorst_pack({2, 1, 1}) : gamma_point();
    PlaneWaveBasis basis{cell, shape, kpoints, cutoff};
    DensityGrid density_grid{cell, shape, 4 * cutoff};
    Atoms atoms = repeated_atoms(repeats);
    std::vector<Pseudopotential> species{model_atom()};
    NonlocalProjectors projectors{basis, atoms, species};
    PhysicalSystem system{.basis = basis,
                          .density_grid = density_grid,
                          .atoms = atoms,
                          .pseudopotentials = species,
                          .projectors = projectors,
                          .functional = xc::Functional::pbe};

    explicit Model(int repeats_of_cell = 1) : repeats(repeats_of_cell) {}

    static Atoms repeated_atoms(int repeats) {
        std::vector<Vector3> fractional;
        for (int i = 0; i < repeats; ++i) {
            fractional.push_back({0.1, 0.15, (0.2 + i) / repeats});
            fractional.push_back({0.45, 0.4, (0.5 + i) / repeats});
        }
        return {std::vector<int>(fractional.size(), 0), fractional};
    }
};

/// Two model atoms in the diamond structure with a 2 x 2 x 2 grid of k-points: either all
/// eight, or the three that symmetry leaves, with the density symmetrized. Each atom has two
/// electrons. They fill two bands that are separate from the higher ones at every k-point: a
/// partly filled set of degenerate bands would not keep the symmetry.
struct Diamond {
    static constexpr double cutoff = 8.0;

    bool symmetric;
    double shift;  ///< of the second atom along the first axis, in fractional coordinates
    int band_count = 8;
    Cell cell{{{{0.0, 5.1, 5.1}, {5.1, 0.0, 5.1}, {5.1, 5.1, 0.0}}}};
    Atoms atoms{{0, 0}, {{0.0, 0.0, 0.0}, {0.25 + shift, 0.25, 0.25}}};
    std::vector<SymmetryOperation> operations =
        symmetric ? find_symmetries(cell, atoms) : std::vector<SymmetryOperation>(1);
    GridShape shape = fft_grid_for(cell, 4 * cutoff);
    KPoints kpoints = irreducible_kpoints(monkhorst_pack({2, 2, 2}), operations, symmetric);
    PlaneWaveBasis basis{cell, shape, kpoints, cutoff};
    DensityGrid density_grid{cell, shape, 4 * cutoff};
    std::vector<Pseudopotential> species{model_atom(2.0)};
    NonlocalProjectors projectors{basis, atoms, species};
    DensitySymmetrizer symmetrizer{density_grid, operations};
    PhysicalSystem system{.basis = basis,
                          .density_grid = density_grid,
                          .atoms = atoms,
                          .pseudopotentials = species,
                          .projectors = projectors,
                          .functional = xc::Functional::pbe,
                          .symmetrizer = symmetric ? &symmetrizer : nullptr};

    explicit Diamond(bool use_symmetry, double shift_of_atom = 0)
        : symmetric(use_symmetry), shift(shift_of_atom) {}
};

template <typename ModelType>
WorkspaceShape workspace_shape(const ModelType& model, const BandSolverOptions& solver = {}) {
    WorkspaceShape result;
    result.coefficient_blocks = scratch_blocks_for(solver);
    result.kpoints = model.kpoints.count();
    result.bands = model.band_count;
    result.coefficients = model.basis.size();
    result.grid = model.shape;
    result.fft_bands = 4;
    result.projectors = model.projectors.count();
    return result;
}

template <typename ModelType>
LinearAlgebraShape linear_algebra_shape(const ModelType& model,
                                        const BandSolverOptions& solver = {}) {
    return {.max_dimension = matrix_dimension_for(solver, model.band_count),
            .max_matrices = model.kpoints.count()};
}

struct Result {
    ScfIteration last;
    double first_energy = 0;
    double electrons_in_density = 0;
    std::vector<double> lowest_eigenvalues;
    double deviation_from_orthonormal = 0;
    int allocations_after_second_iteration = 0;
    std::vector<SolverPrecision> precisions;  ///< of each iteration

    [[nodiscard]] long iterations_in(SolverPrecision precision) const {
        return std::ranges::count(precisions, precision);
    }
};

/// The largest deviation of the overlaps of the bands of the first k-point from the identity.
template <typename Real>
double deviation_from_orthonormal(const CoefficientBlock<Complex<Real>>& psi) {
    const auto host = host_copy(psi);
    double largest = 0;
    for (std::size_t a = 0; a < host.extent(1); ++a) {
        for (std::size_t b = 0; b <= a; ++b) {
            Complex<double> overlap = 0;
            for (std::size_t g = 0; g < host.extent(2); ++g) {
                overlap += Complex<double>(Kokkos::conj(host(0, a, g)) * host(0, b, g));
            }
            largest = std::max(largest, Kokkos::abs(overlap - (a == b ? 1.0 : 0.0)));
        }
    }
    return largest;
}

ScfOptions all_double() {
    ScfOptions options;
    options.first_precision = SolverPrecision::double_precision;
    return options;
}

template <typename Real, typename ModelType>
Result ground_state(const ModelType& model, const ScfOptions& options = {}) {
    Workspace<Real> workspace(workspace_shape(model, options.solver));
    LinearAlgebra linear_algebra(linear_algebra_shape(model, options.solver));
    GroundState<Real> state(model.system, workspace, linear_algebra, options);

    CoefficientBlock<Complex<Real>> psi("psi", model.kpoints.count(), model.band_count,
                                        model.basis.size());
    VectorBatch<Real> eigenvalues("eigenvalues", model.band_count, model.kpoints.count());

    Result result;
    std::optional<AllocationCounter> counter;
    result.last = state.run(psi, eigenvalues, [&](const ScfIteration& iteration) {
        if (iteration.number == 1) result.first_energy = iteration.energies.total();
        if (iteration.number == 2) counter.emplace();
        result.precisions.push_back(iteration.precision);
    });
    if (counter) {
        result.allocations_after_second_iteration =
            static_cast<int>(counter->allocations() + counter->deep_copies());
    }

    result.deviation_from_orthonormal = deviation_from_orthonormal(psi);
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
    other.solver.chebyshev.degree = 7;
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

TEST_CASE("the Davidson solver gives the ground state of the Chebyshev solver", "[scf]") {
    const Model model;
    const Result reference = ground_state<double>(model, all_double());
    for (const SolverPrecision first :
         {SolverPrecision::double_precision, SolverPrecision::single_precision,
          SolverPrecision::single_precision_filter}) {
        ScfOptions options;
        options.solver.method = BandSolverMethod::davidson;
        options.first_precision = first;
        const Result result = ground_state<double>(model, options);

        CAPTURE(result.last.number, reference.last.number);
        REQUIRE(result.last.converged);
        REQUIRE((result.precisions.front() == SolverPrecision::single_precision) ==
                (first == SolverPrecision::single_precision));
        REQUIRE(result.precisions.back() == SolverPrecision::double_precision);
        // There is no filter that could work in another precision than the rest.
        REQUIRE(result.iterations_in(SolverPrecision::single_precision_filter) == 0);
        REQUIRE(result.last.energies.total() ==
                Approx(reference.last.energies.total()).epsilon(1e-10));
        REQUIRE(result.deviation_from_orthonormal < 1e-12);
        for (int band = 0; band < 4; ++band) {
            REQUIRE(result.lowest_eigenvalues[band] ==
                    Approx(reference.lowest_eigenvalues[band]).margin(1e-6));
        }
    }
}

TEST_CASE("an irreducible set of k-points gives the energy of the full grid", "[scf]") {
    const Diamond full(false);
    const Diamond reduced(true);
    REQUIRE(full.kpoints.count() == 8);
    REQUIRE(reduced.kpoints.count() == 3);

    const Result reference = ground_state<double>(full);
    const Result result = ground_state<double>(reduced);
    REQUIRE(reference.last.converged);
    REQUIRE(result.last.converged);
    REQUIRE(result.last.energies.total() == Approx(reference.last.energies.total()).margin(1e-9));
    REQUIRE(result.last.energies.hartree == Approx(reference.last.energies.hartree).margin(1e-6));
    REQUIRE(result.electrons_in_density == Approx(4.0).epsilon(1e-10));
    // Both lists of k-points start with Gamma.
    for (int band = 0; band < 2; ++band) {
        REQUIRE(result.lowest_eigenvalues[band] ==
                Approx(reference.lowest_eigenvalues[band]).margin(1e-6));
    }
}

TEST_CASE("a crystal that is nearly symmetric keeps its energy with reduced k-points", "[scf]") {
    // Atoms that are off by less than the tolerance of 1e-5, and by about that much.
    for (const double shift : {0.4e-5, 0.8e-5}) {
        const Result reference = ground_state<double>(Diamond(false, shift));
        const Result result = ground_state<double>(Diamond(true, shift));
        REQUIRE(result.last.converged);
        REQUIRE(result.last.energies.total() ==
                Approx(reference.last.energies.total()).margin(1e-8));
    }
}

TEST_CASE("a symmetrizer for another density grid is refused", "[scf]") {
    const Diamond model(true);
    const Diamond other(true);
    PhysicalSystem system = model.system;
    system.symmetrizer = &other.symmetrizer;
    Workspace<double> workspace(workspace_shape(model));
    LinearAlgebra linear_algebra(linear_algebra_shape(model));
    REQUIRE_THROWS_AS(GroundState<double>(system, workspace, linear_algebra),
                      std::invalid_argument);
}

TEST_CASE("the converged energy does not depend on the mixing", "[scf]") {
    const Model model;
    const double reference = ground_state<double>(model).last.energies.total();
    for (const MixingOptions mixing :
         {MixingOptions{.method = MixingMethod::linear},
          MixingOptions{.method = MixingMethod::periodic_pulay},
          MixingOptions{.method = MixingMethod::broyden, .damping = DampingMethod::none},
          MixingOptions{.damping = DampingMethod::kerker}}) {
        ScfOptions options;
        options.mixing = mixing;
        const Result result = ground_state<double>(model, options);
        REQUIRE(result.last.converged);
        REQUIRE(result.last.energies.total() == Approx(reference).epsilon(1e-10));
    }
}

TEST_CASE("single precision bands give the energy of double to single accuracy", "[scf]") {
    const Model model;

    const Result in_single = ground_state<float>(model);
    const Result in_double = ground_state<double>(model);

    REQUIRE(in_single.last.converged);
    REQUIRE(in_single.last.energies.total() ==
            Approx(in_double.last.energies.total()).epsilon(1e-5));
}

TEST_CASE("mixed precision gives the ground state of double precision", "[scf][precision]") {
    const Model model;
    const Result reference = ground_state<double>(model, all_double());
    REQUIRE(reference.iterations_in(SolverPrecision::double_precision) == reference.last.number);

    for (const SolverPrecision first :
         {SolverPrecision::single_precision, SolverPrecision::single_precision_filter}) {
        ScfOptions options;
        options.first_precision = first;
        const Result result = ground_state<double>(model, options);
        CAPTURE(result.last.number, reference.last.number);
        REQUIRE(result.last.converged);
        REQUIRE(result.precisions.front() == first);
        REQUIRE(result.precisions.back() != SolverPrecision::single_precision);
        REQUIRE(result.last.energies.total() ==
                Approx(reference.last.energies.total()).epsilon(1e-10));
        REQUIRE(result.electrons_in_density == Approx(8.0).epsilon(1e-10));
        REQUIRE(result.deviation_from_orthonormal < 1e-12);
        for (int band = 0; band < 4; ++band) {
            REQUIRE(result.lowest_eigenvalues[band] ==
                    Approx(reference.lowest_eigenvalues[band]).margin(1e-6));
        }
    }
}

TEST_CASE("mixed precision reaches what only double precision can", "[scf][precision]") {
    const Model model;
    ScfOptions options;
    options.density_tolerance = 1e-11;
    const Result result = ground_state<double>(model, options);
    CAPTURE(result.last.number, result.last.density_change);
    REQUIRE(result.last.converged);
    // The precision only ever goes up, through all three steps.
    REQUIRE(std::ranges::is_sorted(result.precisions));
    REQUIRE(result.iterations_in(SolverPrecision::single_precision) > 2);
    REQUIRE(result.iterations_in(SolverPrecision::single_precision_filter) > 0);
    REQUIRE(result.iterations_in(SolverPrecision::double_precision) > 0);
}

TEST_CASE("a filter that would be too strong is weakened", "[scf][precision]") {
    // With degree 60 as it is, the filtered bands cannot be orthonormalized in any precision.
    const Model model;
    const double reference = ground_state<double>(model).last.energies.total();
    ScfOptions options;
    options.solver.chebyshev.degree = 60;
    for (const SolverPrecision first :
         {SolverPrecision::single_precision, SolverPrecision::double_precision}) {
        options.first_precision = first;
        const Result result = ground_state<double>(model, options);
        REQUIRE(result.last.converged);
        REQUIRE(result.last.energies.total() == Approx(reference).epsilon(1e-10));
    }
}

TEST_CASE("a loose tolerance is still confirmed in double precision", "[scf][precision]") {
    const Model model;
    ScfOptions options;
    options.density_tolerance = 1e-2;
    const Result result = ground_state<double>(model, options);
    REQUIRE(result.last.converged);
    REQUIRE(result.iterations_in(SolverPrecision::single_precision_filter) == 1);
    // Rounding would let single precision go on for much longer.
    REQUIRE(result.last.number < 12);
}

TEST_CASE("a loop that ends in single precision returns bands in double", "[scf][precision]") {
    const Model model;
    ScfOptions options;
    options.max_iterations = 2;
    const Result result = ground_state<double>(model, options);
    REQUIRE(result.last.number == 2);
    REQUIRE_FALSE(result.last.converged);
    REQUIRE(result.last.precision == SolverPrecision::single_precision);
    REQUIRE(result.deviation_from_orthonormal < 1e-12);

    // One iteration more in double precision would start from here.
    options.first_precision = SolverPrecision::double_precision;
    const Result reference = ground_state<double>(model, options);
    REQUIRE(result.last.energies.total() == Approx(reference.last.energies.total()).epsilon(1e-5));
}

TEST_CASE("the same object can run twice", "[scf][precision]") {
    const Model model;
    Workspace<double> workspace(workspace_shape(model));
    LinearAlgebra linear_algebra(linear_algebra_shape(model));
    GroundState<double> state(model.system, workspace, linear_algebra);
    CoefficientBlock<Complex<double>> psi("psi", model.kpoints.count(), model.band_count,
                                          model.basis.size());
    const VectorBatch<double> eigenvalues("eigenvalues", model.band_count, model.kpoints.count());
    const ScfIteration first = state.run(psi, eigenvalues);
    const ScfIteration second = state.run(psi, eigenvalues);
    REQUIRE(second.converged);
    REQUIRE(second.number == first.number);
    REQUIRE(second.energies.total() == Approx(first.energies.total()).epsilon(1e-12));
}

TEST_CASE("the loop converges in a long cell with a small gap", "[scf]") {
    // Three copies of the cell, 25 bohr. Its gap is 0.2 eV, and charge moves easily from one
    // end to the other. Mixing that treats all wavelengths alike does not converge here.
    const Model model(3);
    const Result result = ground_state<double>(model);
    CAPTURE(result.last.number, result.last.density_change);
    REQUIRE(result.last.converged);
    REQUIRE(result.last.number < 40);
}

/// sum over bands and k-points of weight * <psi| H |psi>, by hand.
double expectation(const CoefficientBlock<Complex<double>>& psi,
                   const CoefficientBlock<Complex<double>>& h_psi,
                   const VectorBatch<double>& weights) {
    const auto left = host_copy(psi);
    const auto right = host_copy(h_psi);
    const auto weight = host_copy(weights);
    double sum = 0;
    for (std::size_t k = 0; k < left.extent(0); ++k) {
        for (std::size_t band = 0; band < left.extent(1); ++band) {
            for (std::size_t g = 0; g < left.extent(2); ++g) {
                sum +=
                    weight(band, k) * (Kokkos::conj(left(k, band, g)) * right(k, band, g)).real();
            }
        }
    }
    return sum;
}

TEST_CASE("the parts of the energy agree with a direct calculation", "[scf]") {
    const Model model;
    Workspace<double> workspace(workspace_shape(model));
    LinearAlgebra linear_algebra(linear_algebra_shape(model));
    GroundState<double> state(model.system, workspace, linear_algebra);
    CoefficientBlock<Complex<double>> psi("psi", model.kpoints.count(), model.band_count,
                                          model.basis.size());
    const VectorBatch<double> eigenvalues("eigenvalues", model.band_count, model.kpoints.count());
    const ScfIteration last = state.run(psi, eigenvalues);
    REQUIRE(last.converged);

    // The one-electron energy is that of the bands in the potential of the ions alone.
    const Vector<double> ion_potential("ion_potential", model.density_grid.point_count());
    local_pseudopotential(model.density_grid.basis(), model.atoms, model.species, ion_potential);
    const Hamiltonian<double> ions_only(model.basis, model.projectors, ion_potential, workspace,
                                        linear_algebra);
    const CoefficientBlock<Complex<double>> h_psi("h_psi", model.kpoints.count(), model.band_count,
                                                  model.basis.size());
    ions_only.apply(psi, h_psi);
    const VectorBatch<double> weights("weights", model.band_count, model.kpoints.count());
    fill_lowest_bands(8.0, model.kpoints, weights);
    REQUIRE(last.energies.one_electron == Approx(expectation(psi, h_psi, weights)).epsilon(1e-11));

    const Vector<double> unused("unused", model.density_grid.point_count());
    REQUIRE(last.energies.hartree ==
            Approx(add_hartree(model.density_grid, state.density(), unused)).epsilon(1e-12));
    REQUIRE(last.energies.ewald == ewald_energy(model.cell, model.atoms, {4.0, 4.0}));
    REQUIRE(last.energies.total() ==
            Approx(last.energies.one_electron + last.energies.hartree +
                   last.energies.exchange_correlation + last.energies.ewald));
}

TEST_CASE("each ion has the charge of its species", "[scf]") {
    std::vector<Pseudopotential> species{model_atom(), model_atom()};
    species[1].valence_charge = 6.0;
    const Atoms atoms({0, 1, 0}, {{0, 0, 0}, {0.3, 0, 0}, {0.6, 0, 0}});
    REQUIRE(detail::ion_charges(atoms, species) == std::vector<double>{4.0, 6.0, 4.0});
}

TEST_CASE("bands that do not match the basis are refused", "[scf]") {
    const Model model;
    Workspace<double> workspace(workspace_shape(model));
    LinearAlgebra linear_algebra(linear_algebra_shape(model));
    GroundState<double> state(model.system, workspace, linear_algebra);
    const VectorBatch<double> eigenvalues("eigenvalues", model.band_count, model.kpoints.count());
    CoefficientBlock<Complex<double>> extra_kpoint("psi", model.kpoints.count() + 1,
                                                   model.band_count, model.basis.size());
    REQUIRE_THROWS_AS(state.run(extra_kpoint, eigenvalues), std::invalid_argument);
    CoefficientBlock<Complex<double>> fewer_bands("psi", model.kpoints.count(),
                                                  model.band_count - 1, model.basis.size());
    REQUIRE_THROWS_AS(state.run(fewer_bands, eigenvalues), std::invalid_argument);
}

TEMPLATE_TEST_CASE("iterations do not allocate or copy", "[scf]", float, double) {
    // Enough of them to go through every precision.
    const Model model;
    ScfOptions options;
    options.max_iterations = 40;
    options.density_tolerance = 0;
    const Result result = ground_state<TestType>(model, options);

    REQUIRE(result.last.number == 40);
    REQUIRE_FALSE(result.last.converged);
    REQUIRE(result.last.precision ==
            (std::same_as<TestType, float> ? SolverPrecision::single_precision
                                           : SolverPrecision::double_precision));
    REQUIRE(result.allocations_after_second_iteration == 0);
}

TEST_CASE("iterations with the Davidson solver do not allocate or copy", "[scf]") {
    const Model model;
    ScfOptions options;
    options.solver.method = BandSolverMethod::davidson;
    const Result result = ground_state<double>(model, options);
    REQUIRE(result.iterations_in(SolverPrecision::single_precision) > 2);
    REQUIRE(result.iterations_in(SolverPrecision::double_precision) > 0);
    REQUIRE(result.allocations_after_second_iteration == 0);
}

}  // namespace amped::ground_state_test
