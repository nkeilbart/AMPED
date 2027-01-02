// SPDX-License-Identifier: Apache-2.0
//
// The self-consistent ground state of 64 atoms of silicon with the PBE
// functional (the system is described in silicon.hpp), for comparison with
// Quantum ESPRESSO in both result and time.
//
// Three runs: bands in double precision with the first iterations in single (the default),
// all in double, and all in single. Name some of them, "mixed", "double" or "single", to do
// only these: the memory that nvidia-smi shows is then that of one run. With "davidson" as an
// argument the bands are solved for by the Davidson solver instead of the Chebyshev solver.
//
// Printed: every iteration, then the parts of the total energy in rydberg as
// Quantum ESPRESSO prints them, and some eigenvalues in electronvolt.
//
// 144 bands are carried for 128 occupied ones: the highest bands of the block
// converge slowly in the Chebyshev solver (see chebyshev_solver.hpp).
#include "amped/scf/ground_state.hpp"
#include "silicon.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using namespace amped;
using amped::benchmark::Silicon;

namespace {

constexpr int band_count = 144;
constexpr int occupied = 128;
constexpr int fft_bands = 16;
constexpr double rydberg = 2.0;                   // per hartree
constexpr double electronvolt = 27.211386245988;  // per hartree

const char* name_of(SolverPrecision precision) {
    switch (precision) {
        case SolverPrecision::single_precision:
            return "single";
        case SolverPrecision::single_precision_filter:
            return "filter in single";
        case SolverPrecision::double_precision:
            return "double";
    }
    return "";
}

template <RealScalar Real>
void run(const Silicon& silicon, const DensityGrid& density_grid, const char* name,
         const ScfOptions& options) {
    WorkspaceShape shape;
    shape.bands = band_count;
    shape.coefficients = silicon.basis.size();
    shape.grid = silicon.basis.grid();
    shape.fft_bands = fft_bands;
    shape.projectors = silicon.projectors.count();
    shape.coefficient_blocks = scratch_blocks_for(options.solver);
    Workspace<Real> workspace(shape);
    LinearAlgebra linear_algebra(
        LinearAlgebraShape{.max_dimension = matrix_dimension_for(options.solver, band_count),
                           .emulation_workspace_bytes =
                               std::same_as<Real, double>
                                   ? emulation_workspace_for(silicon.projectors.count(), band_count)
                                   : 0});

    const PhysicalSystem system{.basis = silicon.basis,
                                .density_grid = density_grid,
                                .atoms = silicon.atoms,
                                .pseudopotentials = silicon.species,
                                .projectors = silicon.projectors,
                                .functional = xc::Functional::pbe};
    GroundState<Real> state(system, workspace, linear_algebra, options);

    CoefficientBlock<Complex<Real>> psi("psi", 1, band_count, silicon.basis.size());
    VectorBatch<Real> eigenvalues("eigenvalues", band_count, 1);

    Kokkos::fence();
    const Kokkos::Timer timer;
    const ScfIteration last = state.run(psi, eigenvalues, [&](const ScfIteration& iteration) {
        std::printf(
            "%s  iteration %2d  total energy %16.8f Ry   density change %9.2e   "
            "band residual %9.2e Ha   %s\n",
            name, iteration.number, rydberg * iteration.energies.total(), iteration.density_change,
            iteration.band_residual, name_of(iteration.precision));
    });
    Kokkos::fence();
    const double seconds = timer.seconds();

    const Energies& e = last.energies;
    std::printf("%s  %d iterations in %.2f s (%.0f ms each)\n", name, last.number, seconds,
                1000 * seconds / last.number);
    std::printf("%s  total energy              = %16.8f Ry\n", name, rydberg * e.total());
    std::printf("%s  one-electron contribution = %16.8f Ry\n", name, rydberg * e.one_electron);
    std::printf("%s  hartree contribution      = %16.8f Ry\n", name, rydberg * e.hartree);
    std::printf("%s  xc contribution           = %16.8f Ry\n", name,
                rydberg * e.exchange_correlation);
    std::printf("%s  ewald contribution        = %16.8f Ry\n", name, rydberg * e.ewald);

    const auto host = host_copy(eigenvalues);
    std::printf(
        "%s  eigenvalues (eV): lowest %.4f, band 2 %.4f, band 8 %.4f, highest occupied "
        "%.4f, lowest empty %.4f\n\n",
        name, electronvolt * host(0, 0), electronvolt * host(1, 0), electronvolt * host(7, 0),
        electronvolt * host(occupied - 1, 0), electronvolt * host(occupied, 0));
}

}  // namespace

int main(int argc, char* argv[]) {
    const Kokkos::ScopeGuard kokkos(argc, argv);
    const auto file = amped::benchmark::silicon_pseudopotential_file();
    if (!file) return 1;
    const Silicon silicon(*file);
    const DensityGrid density_grid(silicon.cell, silicon.basis.grid(),
                                   4 * amped::benchmark::silicon_cutoff);
    std::printf(
        "execution space: %s, %d atoms, %d plane waves, %d bands, functional of the "
        "pseudopotential: %s\n",
        ExecutionSpace::name(), silicon.atoms.count(), silicon.basis.size(), band_count,
        silicon.species[0].functional.c_str());
    std::vector<std::string> names(argv + 1, argv + argc);
    ScfOptions options;
    if (std::erase(names, "davidson") > 0) options.solver.method = BandSolverMethod::davidson;
    const auto wanted = [&](const char* name) {
        return names.empty() || std::ranges::find(names, name) != names.end();
    };
    if (wanted("mixed")) run<double>(silicon, density_grid, "mixed", options);
    if (wanted("single")) run<float>(silicon, density_grid, "single", options);
    options.first_precision = SolverPrecision::double_precision;
    if (wanted("double")) run<double>(silicon, density_grid, "double", options);
    return 0;
}
