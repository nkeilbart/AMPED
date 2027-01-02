// SPDX-License-Identifier: Apache-2.0
//
// Silicon with a grid of k-points: the ground state from every k-point of the grid, and from the
// irreducible ones with the density symmetrized. The two must agree. Also the time to average
// the density once.
//
//     silicon_kpoints_benchmark [primitive|cube|moved] [divisions] [double]
//
// The cell is the primitive one with two atoms (the default), the cube with eight, or the cube
// with one atom moved. `divisions` of the k-point grid along each axis are 4 by default.
// With "double" nothing is done in single precision. Needs
// AMPED_PSEUDO_DIR (see silicon.hpp).
#include "amped/basis/fft_grid.hpp"
#include "amped/scf/ground_state.hpp"
#include "amped/symmetry/irreducible_kpoints.hpp"

#include "silicon.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

using namespace amped;

namespace {

constexpr double rydberg = 2.0;  // per hartree

struct Crystal {
    Matrix3 lattice;
    std::vector<Vector3> positions;
    int band_count;  ///< two per atom are occupied
};

/// The crystal of that name (see the top of the file).
Crystal crystal_named(const std::string& name) {
    const double edge = 10.2;  // bohr
    const double half = edge / 2;
    if (name == "primitive") {
        return {.lattice = {{{0, half, half}, {half, 0, half}, {half, half, 0}}},
                .positions = {{0, 0, 0}, {0.25, 0.25, 0.25}},
                .band_count = 8};
    }
    if (name != "cube" && name != "moved") throw std::invalid_argument("no crystal " + name);
    return {.lattice = {{{edge, 0, 0}, {0, edge, 0}, {0, 0, edge}}},
            .positions = {{0, 0, name == "moved" ? 0.02 : 0.0},
                          {0, 0.5, 0.5},
                          {0.5, 0, 0.5},
                          {0.5, 0.5, 0},
                          {0.25, 0.25, 0.25},
                          {0.25, 0.75, 0.75},
                          {0.75, 0.25, 0.75},
                          {0.75, 0.75, 0.25}},
            .band_count = 24};
}

struct SymmetricSilicon {
    Cell cell;
    Atoms atoms;
    int band_count;
    GridShape grid = fft_grid_for(cell, 4 * benchmark::silicon_cutoff);
    DensityGrid density_grid{cell, grid, 4 * benchmark::silicon_cutoff};
    std::vector<Pseudopotential> species;
    std::vector<SymmetryOperation> operations = find_symmetries(cell, atoms);
    DensitySymmetrizer symmetrizer{density_grid, operations};

    SymmetricSilicon(const Crystal& crystal, const std::string& file)
        : cell(crystal.lattice),
          atoms(std::vector<int>(crystal.positions.size(), 0), crystal.positions),
          band_count(crystal.band_count),
          species{read_upf(file)} {}
};

/// Milliseconds to average the density over the operations once.
double averaging_time(const SymmetricSilicon& silicon) {
    constexpr int repeats = 100;
    const Vector<double> density("density", silicon.density_grid.point_count());
    silicon.symmetrizer.symmetrize(density);
    Kokkos::fence();
    const Kokkos::Timer timer;
    for (int i = 0; i < repeats; ++i) silicon.symmetrizer.symmetrize(density);
    Kokkos::fence();
    return 1000 * timer.seconds() / repeats;
}

/// The ground state with the given k-points, symmetrizing the density if asked.
void run(const SymmetricSilicon& silicon, const KPoints& kpoints, bool symmetrize,
         const ScfOptions& options, const char* name) {
    const PlaneWaveBasis basis(silicon.cell, silicon.grid, kpoints, benchmark::silicon_cutoff);
    const NonlocalProjectors projectors(basis, silicon.atoms, silicon.species);
    const int band_count = silicon.band_count;
    WorkspaceShape shape;
    shape.kpoints = kpoints.count();
    shape.bands = band_count;
    shape.coefficients = basis.size();
    shape.grid = silicon.grid;
    shape.fft_bands = band_count;
    shape.projectors = projectors.count();
    shape.coefficient_blocks = scratch_blocks_for<double>(options);
    Workspace<double> workspace(shape);
    LinearAlgebra linear_algebra(
        LinearAlgebraShape{.max_dimension = matrix_dimension_for(options.solver, band_count),
                           .max_matrices = kpoints.count()});

    const PhysicalSystem system{.basis = basis,
                                .density_grid = silicon.density_grid,
                                .atoms = silicon.atoms,
                                .pseudopotentials = silicon.species,
                                .projectors = projectors,
                                .functional = xc::functional_named(silicon.species[0].functional),
                                .symmetrizer = symmetrize ? &silicon.symmetrizer : nullptr};
    GroundState<double> state(system, workspace, linear_algebra, options);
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
    const SymmetricSilicon silicon(crystal_named(argc > 1 ? argv[1] : "primitive"), *file);
    const int n = argc > 2 ? std::stoi(argv[2]) : 4;

    const KPoints full = monkhorst_pack({n, n, n});
    const KPoints reduced = irreducible_kpoints(full, silicon.operations);
    std::printf(
        "execution space: %s, %d atoms, grid %d x %d x %d, %zu symmetry operations, k-points "
        "%d x %d x %d\n",
        ExecutionSpace::name(), silicon.atoms.count(), silicon.grid[0], silicon.grid[1],
        silicon.grid[2], silicon.operations.size(), n, n, n);
    std::printf("averaging the density, %d plane waves: %.3f ms\n",
                silicon.density_grid.basis().size(), averaging_time(silicon));
    ScfOptions options;
    if (argc > 3 && std::string(argv[3]) == "double") {
        options.first_precision = SolverPrecision::double_precision;
    }
    run(silicon, reduced, true, options, "irreducible");
    run(silicon, full, false, options, "full grid");
    return 0;
}
