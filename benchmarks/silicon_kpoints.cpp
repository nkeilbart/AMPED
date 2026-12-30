// SPDX-License-Identifier: Apache-2.0
//
// Silicon in its primitive cell of two atoms, with a grid of k-points: the
// ground state from every k-point of the grid, and from the irreducible ones
// with the density symmetrized. The two must agree, and the second is faster
// by about the ratio of the numbers of k-points.
//
// AMPED_KGRID sets the divisions of the grid along each axis (default 4).
// Needs AMPED_PSEUDO_DIR (see silicon.hpp).
#include "amped/basis/fft_grid.hpp"
#include "amped/scf/ground_state.hpp"
#include "amped/symmetry/irreducible_kpoints.hpp"

#include "silicon.hpp"

#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace amped;

namespace {

constexpr int band_count = 8;
constexpr double rydberg = 2.0;  // per hartree

/// The primitive cell: the conventional cube of edge 10.2 bohr holds four.
struct PrimitiveSilicon {
    Cell cell{{{{0.0, 5.1, 5.1}, {5.1, 0.0, 5.1}, {5.1, 5.1, 0.0}}}};
    Atoms atoms{{0, 0}, {{0.0, 0.0, 0.0}, {0.25, 0.25, 0.25}}};
    GridShape grid = fft_grid_for(cell, 4 * benchmark::silicon_cutoff);
    DensityGrid density_grid{cell, grid, 4 * benchmark::silicon_cutoff};
    std::vector<Pseudopotential> species;
    std::vector<SymmetryOperation> operations = find_symmetries(cell, atoms);
    DensitySymmetrizer symmetrizer{density_grid, operations};

    explicit PrimitiveSilicon(const std::string& file) : species{read_upf(file)} {}
};

/// The ground state with the given k-points, symmetrizing the density if asked.
void run(const PrimitiveSilicon& silicon, const KPoints& kpoints, bool symmetrize,
         const char* name) {
    const PlaneWaveBasis basis(silicon.cell, silicon.grid, kpoints, benchmark::silicon_cutoff);
    const NonlocalProjectors projectors(basis, silicon.atoms, silicon.species);
    WorkspaceShape shape;
    shape.kpoints = kpoints.count();
    shape.bands = band_count;
    shape.coefficients = basis.size();
    shape.grid = silicon.grid;
    shape.fft_bands = band_count;
    shape.projectors = projectors.count();
    Workspace<double> workspace(shape);
    LinearAlgebra linear_algebra(
        LinearAlgebraShape{.max_dimension = band_count, .max_matrices = kpoints.count()});

    const PhysicalSystem system{.basis = basis,
                                .density_grid = silicon.density_grid,
                                .atoms = silicon.atoms,
                                .pseudopotentials = silicon.species,
                                .projectors = projectors,
                                .functional = xc::functional_named(silicon.species[0].functional),
                                .symmetrizer = symmetrize ? &silicon.symmetrizer : nullptr};
    GroundState<double> state(system, workspace, linear_algebra);
    CoefficientBlock<Complex<double>> psi("psi", kpoints.count(), band_count, basis.size());
    VectorBatch<double> eigenvalues("eigenvalues", band_count, kpoints.count());

    Kokkos::fence();
    const Kokkos::Timer timer;
    const ScfIteration last = state.run(psi, eigenvalues);
    Kokkos::fence();
    const double seconds = timer.seconds();

    std::printf("%-12s %4d k-points  %2d iterations%s  %7.2f s  total energy %16.8f Ry\n", name,
                kpoints.count(), last.number, last.converged ? "" : " (not converged)", seconds,
                rydberg * last.energies.total());
    std::printf("%-12s one-electron %14.8f  hartree %14.8f  xc %14.8f  ewald %14.8f Ry\n", "",
                rydberg * last.energies.one_electron, rydberg * last.energies.hartree,
                rydberg * last.energies.exchange_correlation, rydberg * last.energies.ewald);
}

}  // namespace

int main(int argc, char* argv[]) {
    const Kokkos::ScopeGuard kokkos(argc, argv);
    const auto file = benchmark::silicon_pseudopotential_file();
    if (!file) return 1;
    const PrimitiveSilicon silicon(*file);
    const char* divisions = std::getenv("AMPED_KGRID");
    const int n = divisions != nullptr ? std::atoi(divisions) : 4;

    const KPoints full = monkhorst_pack({n, n, n});
    const KPoints reduced = irreducible_kpoints(full, silicon.operations);
    std::printf(
        "execution space: %s, grid %d x %d x %d, %zu symmetry operations, k-points "
        "%d x %d x %d\n",
        ExecutionSpace::name(), silicon.grid[0], silicon.grid[1], silicon.grid[2],
        silicon.operations.size(), n, n, n);
    run(silicon, reduced, true, "irreducible");
    run(silicon, full, false, "full grid");
    return 0;
}
