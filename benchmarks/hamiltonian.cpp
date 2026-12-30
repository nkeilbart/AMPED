// SPDX-License-Identifier: Apache-2.0
//
// Times the application of the Hamiltonian to a block of bands for 64 atoms of
// silicon: a cubic cell of edge 20.4 bohr, a cutoff of 25 Ry, a 72^3 grid, one
// k-point and 128 bands. This is the case of the Quantum ESPRESSO comparison in
// docs/performance.md, where the matching routine is h_psi.
//
// The time is given for the whole application and for its two parts, with
// different numbers of bands on the grid at once.
//
// Needs the silicon pseudopotential of the SG15 set: set AMPED_PSEUDO_DIR to
// the directory that holds Si_ONCV_PBE-1.1.upf.
#include "amped/hamiltonian/hamiltonian.hpp"
#include "amped/pseudopotential/local_potential.hpp"
#include "amped/pseudopotential_reader/upf.hpp"
#include "timing.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace amped;
using amped::benchmark::time_ms;

namespace {

constexpr double edge = 20.4;    // bohr
constexpr double cutoff = 12.5;  // hartree
constexpr int band_count = 128;
constexpr GridShape grid = {72, 72, 72};

/// Device memory reserved for emulated products (benchmarks/emulation_memory_cuda.cpp).
constexpr std::size_t emulation_workspace_bytes = std::size_t(5) << 30;

/// 2 x 2 x 2 conventional cells of the diamond structure: 64 atoms.
Atoms silicon_atoms() {
    const std::array<Vector3, 8> conventional = {{{0, 0, 0},
                                                  {0, 0.5, 0.5},
                                                  {0.5, 0, 0.5},
                                                  {0.5, 0.5, 0},
                                                  {0.25, 0.25, 0.25},
                                                  {0.25, 0.75, 0.75},
                                                  {0.75, 0.25, 0.75},
                                                  {0.75, 0.75, 0.25}}};
    std::vector<Vector3> fractional;
    for (int x = 0; x < 2; ++x) {
        for (int y = 0; y < 2; ++y) {
            for (int z = 0; z < 2; ++z) {
                for (const Vector3& site : conventional) {
                    fractional.push_back({(site[0] + x) / 2, (site[1] + y) / 2, (site[2] + z) / 2});
                }
            }
        }
    }
    return {std::vector<int>(fractional.size(), 0), fractional};
}

/// Everything about the system that does not depend on the precision.
struct System {
    Cell cell{{{{edge, 0, 0}, {0, edge, 0}, {0, 0, edge}}}};
    PlaneWaveBasis basis{cell, grid, gamma_point(), cutoff};
    Atoms atoms = silicon_atoms();
    std::vector<Pseudopotential> species;
    NonlocalProjectors projectors;
    Vector<double> potential{"potential", static_cast<std::size_t>(grid[0]) * grid[1] * grid[2]};

    explicit System(const std::string& pseudopotential_file)
        : species{read_upf(pseudopotential_file)}, projectors(basis, atoms, species) {
        const PlaneWaveBasis density_basis(cell, grid, gamma_point(), 4 * cutoff);
        local_pseudopotential(density_basis, atoms, species, potential);
    }
};

/// Bands with different values everywhere. They need not be orthonormal.
template <RealScalar Real>
void fill_bands(const CoefficientBlock<Complex<Real>>& bands) {
    for_each(
        "fill_bands", extents(bands.extent(0), bands.extent(1), bands.extent(2)),
        AMPED_KERNEL(int k, int band, int g) {
            const Real phase = Real(0.37) * Real(band + 1) * Real(g % 1009) + Real(k);
            bands(k, band, g) = Complex<Real>(Kokkos::cos(phase), Kokkos::sin(phase));
        });
}

template <RealScalar Real>
void run(const System& system, int fft_bands, ProductPrecision precision) {
    using S = Complex<Real>;
    WorkspaceShape shape;
    shape.bands = band_count;
    shape.coefficients = system.basis.size();
    shape.grid = grid;
    shape.fft_bands = fft_bands;
    shape.projectors = system.projectors.count();
    Workspace<Real> workspace(shape);
    LinearAlgebra linear_algebra(LinearAlgebraShape{
        .max_dimension = band_count,
        .emulation_workspace_bytes =
            precision == ProductPrecision::emulated ? emulation_workspace_bytes : 0});
    const Hamiltonian<Real> hamiltonian(system.basis, system.projectors, system.potential,
                                        workspace, linear_algebra, precision);

    CoefficientBlock<S> psi("psi", 1, band_count, system.basis.size());
    CoefficientBlock<S> h_psi("h_psi", 1, band_count, system.basis.size());
    fill_bands(psi);
    const double whole_ms = time_ms([&] { hamiltonian.apply(psi, h_psi); });

    // The two parts on their own.
    const NonlocalTerm<Real> nonlocal(system.projectors);
    double local_ms = 0;
    {
        const auto grid_scratch = workspace.grid_blocks.borrow();
        // In pieces of the fastest size, as the Hamiltonian does it.
        const BatchedFft<Real> fft(
            grid_scratch.view(),
            BatchedFft<Real>::fastest_transforms_per_call(grid_scratch.view()));
        local_ms = time_ms([&] {
            apply_kinetic_and_local(system.basis, fft, system.potential, psi, grid_scratch.view(),
                                    h_psi);
        });
    }
    const auto projections = workspace.projection_batches.borrow();
    const auto coupled = workspace.projection_batches.borrow();
    const double nonlocal_ms = time_ms([&] {
        nonlocal.add_to(linear_algebra, precision, psi, projections.view(), coupled.view(), h_psi);
    });

    std::printf(
        "%s%s  %3d bands on the grid  H psi %8.3f ms  (%6.4f ms per band)   kinetic and local "
        "%8.3f ms   nonlocal %8.3f ms\n",
        std::same_as<Real, float> ? "single" : "double",
        precision == ProductPrecision::emulated ? ", emulated products" : "                   ",
        fft_bands, whole_ms, whole_ms / band_count, local_ms, nonlocal_ms);
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    const char* directory = std::getenv("AMPED_PSEUDO_DIR");
    if (directory == nullptr) {
        std::printf("set AMPED_PSEUDO_DIR to the directory holding Si_ONCV_PBE-1.1.upf\n");
        return 1;
    }
    const System system(std::string(directory) + "/Si_ONCV_PBE-1.1.upf");
    std::printf("execution space: %s, %d atoms, %d plane waves, %d projectors, %d bands\n",
                ExecutionSpace::name(), system.atoms.count(), system.basis.size(),
                system.projectors.count(), band_count);

    for (const int fft_bands : {8, 16, 32, 128}) {
        run<float>(system, fft_bands, ProductPrecision::native);
    }
    for (const int fft_bands : {8, 16, 32, 128}) {
        run<double>(system, fft_bands, ProductPrecision::native);
    }
    run<double>(system, 16, ProductPrecision::emulated);
    return 0;
}
