// SPDX-License-Identifier: Apache-2.0
//
// The self-consistent ground state.
//
// The Hamiltonian depends on the electron density through the Hartree and
// exchange-correlation potentials, and the density depends on the bands of the
// Hamiltonian. The ground state is the density that is consistent with itself.
// It is found by iterating:
//     1. improve the bands in the potential of the current input density
//        (one iteration of the eigensolver; the bands need not be converged
//        while the density still changes)
//     2. compute the density of the bands, the output density
//     3. compute the total energy
//     4. mix input and output into the next input density (scf/mixer.hpp)
//        and rebuild the potential from it
// until output and input agree.
//
// The first iterations are done in single precision, as far as rounding allows
// (scf/precision_switch.hpp). The density, the potential and the energies are in double
// precision throughout, so the loop goes on across the change as if nothing had happened.
//
// The energy is the Kohn-Sham energy of the current bands and their own
// density n_out. Its one-electron part comes from the band energy, which was
// computed in the potential V_in of the input density:
//     E_one = sum of w * eigenvalue - integral of (V_in - V_ion) n_out,
// with V_ion the local pseudopotential. Subtracting the integral removes the
// Hartree and exchange-correlation parts of V_in from the band energy, which
// are then added properly as E_H[n_out] and E_xc[n_out].
#pragma once

#include "amped/density/atomic_density.hpp"
#include "amped/density/density.hpp"
#include "amped/density/grid_functions.hpp"
#include "amped/eigensolver/make_band_solver.hpp"
#include "amped/eigensolver/single_precision_solver.hpp"
#include "amped/energy/ewald.hpp"
#include "amped/energy/total_energy.hpp"
#include "amped/potential/exchange_correlation.hpp"
#include "amped/potential/hartree.hpp"
#include "amped/pseudopotential/local_potential.hpp"
#include "amped/scf/mixer.hpp"
#include "amped/scf/occupations.hpp"
#include "amped/scf/precision_switch.hpp"
#include "amped/symmetry/density_symmetrizer.hpp"

#include <concepts>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace amped {

struct ScfOptions {
    /// The loop ends when the input and output densities differ by less than
    /// this, as the integral of |n_out - n_in| divided by the number of
    /// electrons. By default 1e-7 for bands in double precision and 1e-5 in single, whose
    /// rounding keeps the density from settling much further.
    std::optional<double> density_tolerance;

    int max_iterations = 60;

    /// Solver passes in the first iteration, which starts from random bands,
    /// and in every later one.
    int first_solver_passes = 4;
    int solver_passes = 1;

    /// The eigensolver. The workspace and the linear algebra must have been built for what it
    /// needs: see scratch_blocks_for and matrix_dimension_for. Davidson
    /// iterations are the default: they converge at any cutoff.
    BandSolverOptions solver;
    MixingOptions mixing;

    /// The precision of the first iterations, for bands in double precision. The loop moves on
    /// to a higher one when it needs to. With double_precision single is not used at all: this
    /// is the reference for the other choices.
    SolverPrecision first_precision = SolverPrecision::single_precision;

    /// How matrix products in double precision are done. Emulated ones need memory
    /// reserved in the LinearAlgebra; without it they are native.
    ProductPrecision products = ProductPrecision::emulated;
};

/// What one iteration found.
struct ScfIteration {
    int number = 0;
    Energies energies;
    /// Integral of |n_out - n_in| per electron.
    double density_change = 0;
    /// The residual of the bands in hartree, each counted with the electrons it holds (see
    /// weighted_residual), as the solver reports it (BandSolver::iterate).
    double band_residual = 0;
    /// How the bands were solved for.
    SolverPrecision precision = SolverPrecision::double_precision;
    /// Whether density_change is below the tolerance.
    bool converged = false;
};

/// The physical system: what is being computed, as opposed to how.
struct PhysicalSystem {
    const PlaneWaveBasis& basis;
    const DensityGrid& density_grid;
    const Atoms& atoms;
    const std::vector<Pseudopotential>& pseudopotentials;
    const NonlocalProjectors& projectors;
    xc::Functional functional;
    /// Set when the k-points were reduced by symmetry: the density of the bands is then given
    /// the symmetry of the crystal (symmetry/density_symmetrizer.hpp). Must outlive the
    /// calculation.
    const DensitySymmetrizer* symmetrizer = nullptr;
};

/// How many scratch blocks of the size of all bands GroundState<Real> borrows at once: what
/// WorkspaceShape::coefficient_blocks has to be.
template <RealScalar Real>
constexpr int scratch_blocks_for(const ScfOptions& options) {
    const bool mixed_precision =
        std::same_as<Real, double> && options.first_precision != SolverPrecision::double_precision;
    return scratch_blocks_for(options.solver, mixed_precision);
}

namespace detail {

/// The charge of each ion: the valence charge of its species.
inline std::vector<double> ion_charges(const Atoms& atoms,
                                       const std::vector<Pseudopotential>& pseudopotentials) {
    std::vector<double> charges;
    charges.reserve(atoms.species().size());
    for (const int species : atoms.species()) {
        charges.push_back(pseudopotentials.at(species).valence_charge);
    }
    return charges;
}

/// The number of bands that a workspace was built for.
template <RealScalar Real>
int bands_in(Workspace<Real>& workspace) {
    return static_cast<int>(workspace.band_matrices.borrow().view().extent(0));
}

}  // namespace detail

template <RealScalar Real>
class GroundState {
public:
    using Block = CoefficientBlock<Complex<Real>>;
    using Eigenvalues = VectorBatch<Real>;
    using Observer = std::function<void(const ScfIteration&)>;

    /// Everything passed by reference must outlive this object. The workspace
    /// and linear algebra must have been built for the bands that run() is
    /// given, and the linear algebra for as many matrices as there are
    /// k-points.
    GroundState(const PhysicalSystem& system, Workspace<Real>& workspace,
                LinearAlgebra& linear_algebra, const ScfOptions& options = {})
        : system_(system),
          workspace_(workspace),
          options_(options),
          points_(system.density_grid.point_count()),
          electrons_(electron_count(system.atoms, system.pseudopotentials)),
          ewald_(ewald_energy(system.basis.cell(), system.atoms,
                              detail::ion_charges(system.atoms, system.pseudopotentials))),
          ion_potential_("amped::GroundState::ion_potential", points_),
          potential_("amped::GroundState::potential", points_),
          input_density_("amped::GroundState::input_density", points_),
          output_density_("amped::GroundState::output_density", points_),
          hamiltonian_(system.basis, system.projectors, potential_, workspace, linear_algebra,
                       options.products),
          solver_(make_band_solver<Real>(options.solver, hamiltonian_, workspace, linear_algebra,
                                         detail::bands_in(workspace), options.products)),
          mixer_(system.density_grid, options.mixing) {
        local_pseudopotential(system.density_grid.basis(), system.atoms, system.pseudopotentials,
                              ion_potential_);
        if (workspace.coefficient_blocks.size() < scratch_blocks_for<Real>(options) ||
            linear_algebra.max_dimension() <
                matrix_dimension_for(options.solver, detail::bands_in(workspace))) {
            throw std::invalid_argument(
                "GroundState: the workspace or the linear algebra is too small for the solver (see "
                "scratch_blocks_for and matrix_dimension_for)");
        }
        if (!(electrons_ > 0)) throw std::invalid_argument("GroundState: no electrons");
        const PlaneWaveBasis& density_basis = system.density_grid.basis();
        if (system.basis.grid() != density_basis.grid() ||
            system.basis.cell().lattice_vectors() != density_basis.cell().lattice_vectors()) {
            throw std::invalid_argument(
                "GroundState: the bands and the density need the same cell and grid");
        }
        if (system.symmetrizer != nullptr && &system.symmetrizer->grid() != &system.density_grid) {
            throw std::invalid_argument("GroundState: the symmetrizer is for another density grid");
        }
        if constexpr (std::same_as<Real, double>) {
            if (options.first_precision != SolverPrecision::double_precision) {
                single_.emplace(system.basis, system.projectors, potential_, workspace,
                                linear_algebra, options.solver, detail::bands_in(workspace));
                if (auto* const davidson = solver_as<DavidsonSolver<double>>()) {
                    davidson->correct_with(
                        std::bind_front(&SinglePrecisionSolver::correct, &*single_));
                }
            }
        }
    }

    /// Iterates to self-consistency, starting from the superposition of atomic
    /// densities and random bands. On return `psi` holds the bands and
    /// `eigenvalues`, indexed (band, k-point), their energies in hartree.
    /// `observer`, if given, is called after every iteration.
    ///
    /// Ask for a few more bands than are occupied, or the loop may not converge. The
    /// highest empty bands are not converged on return. The bands are as orthonormal as they are
    /// converged (see CorrectionSpace::improve).
    ///
    /// Returns the last iteration. Look at its `converged`: the loop also ends when the
    /// iterations run out.
    ScfIteration run(Block& psi, const Eigenvalues& eigenvalues, const Observer& observer = {}) {
        require_matching(psi, eigenvalues);
        weights_ = VectorBatch<double>("amped::GroundState::weights", psi.extent(1), psi.extent(0));
        fill_lowest_bands(electrons_, system_.basis.kpoints(), weights_);
        atomic_starting_density(system_.density_grid, system_.atoms, system_.pseudopotentials,
                                input_density_);
        build_potential();
        mixer_.reset();

        PrecisionSwitch precision = make_precision_switch();
        ScfIteration latest;
        if (single_ && precision.current() == SolverPrecision::single_precision) {
            iterate_in_single(*single_, precision, latest, psi, eigenvalues, observer);
        } else {
            fill_with_noise(psi);
            solver_->prepare(psi, eigenvalues);
        }
        const BandProblem<Real> bands{hamiltonian_, *solver_, workspace_, psi, eigenvalues};
        if (single_ && precision.current() == SolverPrecision::mixed_precision) {
            iterate_in_mixed(*single_, bands, precision, latest, observer);
        }
        iterate_on(bands, precision, latest, observer);
        return latest;
    }

    /// The density of the last iteration's bands, in electrons per bohr^3,
    /// one value per grid point.
    [[nodiscard]] const Vector<double>& density() const { return output_density_; }

    [[nodiscard]] double electrons() const { return electrons_; }

private:
    /// The bands in the precision P, with what improves them.
    template <RealScalar P>
    struct BandProblem {
        const Hamiltonian<P>& hamiltonian;
        BandSolver<P>& solver;
        Workspace<P>& workspace;
        CoefficientBlock<Complex<P>>& psi;
        const VectorBatch<P>& eigenvalues;
    };

    [[nodiscard]] double density_tolerance() const {
        return options_.density_tolerance.value_or(std::same_as<Real, float> ? 1e-5 : 1e-7);
    }

    void require_matching(const Block& psi, const Eigenvalues& eigenvalues) const {
        const PlaneWaveBasis& basis = system_.basis;
        if (std::cmp_not_equal(psi.extent(0), basis.kpoints().count()) ||
            std::cmp_not_equal(psi.extent(2), basis.size())) {
            throw std::invalid_argument("GroundState: the bands do not match the basis");
        }
        if (eigenvalues.extent(0) != psi.extent(1) || eigenvalues.extent(1) != psi.extent(0)) {
            throw std::invalid_argument("GroundState: the eigenvalues do not match the bands");
        }
    }

    [[nodiscard]] PrecisionSwitch make_precision_switch() const {
        if (std::same_as<Real, float>) {
            const SolverPrecision only = SolverPrecision::single_precision;
            return {only, only, density_tolerance()};
        }
        // The corrections of the Davidson solver can stay in single precision to the end. The
        // filter limits the residual that can be reached.
        const bool stays_mixed = single_ && options_.solver.method == BandSolverMethod::davidson;
        return {options_.first_precision,
                stays_mixed ? SolverPrecision::mixed_precision : SolverPrecision::double_precision,
                density_tolerance()};
    }

    /// The first iterations, from random bands, with everything about the bands in single
    /// precision. The bands take the scratch memory of double precision and end up in `psi`.
    void iterate_in_single(SinglePrecisionSolver& single, PrecisionSwitch& precision,
                           ScfIteration& latest, Block& psi, const Eigenvalues& eigenvalues,
                           const Observer& observer) {
        {
            const WorkspaceLoan loan = single.borrow_scratch();
            const auto lease = single.workspace().coefficient_blocks.borrow();
            CoefficientBlock<Complex<float>> single_psi = lease.view();
            const VectorBatch<float> single_eigenvalues("amped::GroundState::single_eigenvalues",
                                                        psi.extent(1), psi.extent(0));
            fill_with_noise(single_psi);
            single.solver().prepare(single_psi, single_eigenvalues);
            const BandProblem<float> bands{single.hamiltonian(), single.solver(),
                                           single.workspace(), single_psi, single_eigenvalues};
            iterate_on(bands, precision, latest, observer);
            convert(single_psi, psi);
            convert(single_eigenvalues, eigenvalues);
        }
        // The next iteration makes these bands orthonormal eigenvectors to double precision.
        // If there is none, that is done here, in the potential it would have used.
        if (latest.number == options_.max_iterations) solver_->prepare(psi, eigenvalues);
    }

    /// Iterations with the bands in double precision, in which `single` does what the solver can
    /// leave to it.
    void iterate_in_mixed(SinglePrecisionSolver& single, const BandProblem<Real>& bands,
                          PrecisionSwitch& precision, ScfIteration& latest,
                          const Observer& observer) {
        if constexpr (std::same_as<Real, double>) {
            auto* const chebyshev = solver_as<ChebyshevSolver<double>>();
            if (chebyshev != nullptr) {
                chebyshev->filter_with(std::bind_front(&SinglePrecisionSolver::filter, &single));
            }
            iterate_on(bands, precision, latest, observer);
            if (chebyshev != nullptr) chebyshev->filter_with({});
        }
    }

    /// The solver of the bands in double precision as the type it is, or nullptr.
    template <typename Solver>
    [[nodiscard]] Solver* solver_as() const {
        return dynamic_cast<Solver*>(solver_.get());
    }

    /// Iterates until the loop has converged, has run out of iterations or needs another
    /// precision. `latest` is the last iteration done so far.
    template <RealScalar P>
    void iterate_on(const BandProblem<P>& bands, PrecisionSwitch& precision, ScfIteration& latest,
                    const Observer& observer) {
        const SolverPrecision current = precision.current();
        bands.solver.weigh_residual(weights_);
        while (latest.number < options_.max_iterations && !latest.converged &&
               precision.current() == current) {
            const int number = latest.number + 1;
            bands.solver.finish_bands_below(good_enough_residual(latest));
            latest =
                iterate(number == 1 ? options_.first_solver_passes : options_.solver_passes, bands);
            latest.number = number;
            latest.precision = current;
            latest.converged = std::same_as<P, Real> && latest.density_change < density_tolerance();
            precision.update(latest.density_change, latest.band_residual,
                             bands.solver.upper_bound());
            if (observer) observer(latest);
        }
    }

    /// The residual in hartree below which a band need not be improved in the next iteration.
    /// The error of the density is about its last change, and a residual r adds about r / gap to
    /// it, with the distance in energy to the empty bands. The factor 0.05 therefore suits gaps
    /// of 0.05 hartree and more. Smaller ones have not been tested. With 0.08, one of four
    /// silicon cells needed an iteration more.
    [[nodiscard]] static double good_enough_residual(const ScfIteration& latest) {
        const double no_band_is_good_enough = 0;
        if (latest.number == 0) return no_band_is_good_enough;
        // Far from the ground state every correction pays.
        if (latest.density_change > 1e-5) return no_band_is_good_enough;
        return 0.05 * latest.density_change;
    }

    /// One iteration: steps 1 to 4 of the description at the top of the file.
    template <RealScalar P>
    ScfIteration iterate(int solver_passes, const BandProblem<P>& bands) {
        ScfIteration result;
        bands.solver.refresh_upper_bound();
        for (int pass = 0; pass < solver_passes; ++pass) {
            result.band_residual = bands.solver.iterate(bands.psi, bands.eigenvalues);
        }
        {
            const auto grid = bands.workspace.grid_blocks.borrow();
            density_of(system_.basis, bands.hamiltonian.fft(), bands.psi, weights_, grid.view(),
                       output_density_);
        }
        if (system_.symmetrizer != nullptr) system_.symmetrizer->symmetrize(output_density_);
        const double volume_per_point = system_.density_grid.volume_per_point();
        result.energies = energies_of_output(band_energy(weights_, bands.eigenvalues));
        result.density_change = volume_per_point *
                                sum_of_absolute_difference(output_density_, input_density_) /
                                electrons_;

        mixer_.mix(input_density_, output_density_);
        build_potential();
        return result;
    }

    /// The energy of the current bands and their density (see the top of the
    /// file). Must be called while potential_ is still that of the input
    /// density the bands were computed in. Overwrites potential_, which must be built
    /// again afterwards.
    Energies energies_of_output(double band_energy) {
        const DensityGrid& grid = system_.density_grid;
        Energies energies;
        energies.one_electron =
            band_energy - grid.volume_per_point() *
                              sum_of_difference_times(potential_, ion_potential_, output_density_);
        // Only the energies are wanted from here on. The potentials that come with them are
        // added to potential_, which has served its purpose.
        energies.hartree = add_hartree(grid, output_density_, potential_);
        energies.exchange_correlation =
            add_exchange_correlation(system_.functional, grid, output_density_, potential_);
        energies.ewald = ewald_;
        return energies;
    }

    /// potential = V_ion + V_H[n] + V_xc[n] for the input density n. The
    /// Hamiltonian reads this array.
    void build_potential() {
        copy_values(ion_potential_, potential_);
        add_hartree(system_.density_grid, input_density_, potential_);
        add_exchange_correlation(system_.functional, system_.density_grid, input_density_,
                                 potential_);
    }

    PhysicalSystem system_;
    Workspace<Real>& workspace_;
    ScfOptions options_;
    std::size_t points_;
    double electrons_;
    double ewald_;

    Vector<double> ion_potential_;
    Vector<double> potential_;
    Vector<double> input_density_;
    Vector<double> output_density_;
    /// The electrons in each band, indexed (band, k-point).
    VectorBatch<double> weights_;

    Hamiltonian<Real> hamiltonian_;
    std::unique_ptr<BandSolver<Real>> solver_;
    /// For the iterations that use single precision, if any.
    std::optional<SinglePrecisionSolver> single_;
    DensityMixer mixer_;
};

}  // namespace amped
