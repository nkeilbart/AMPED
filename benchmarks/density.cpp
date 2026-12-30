// SPDX-License-Identifier: Apache-2.0
//
// Times the density of 128 bands and the potentials made from a density, for the system
// of silicon.hpp: 64 atoms, a 72^3 grid and one k-point. Each of these is computed once
// per step of the self-consistent loop.
#include "amped/density/density.hpp"
#include "amped/density/atomic_density.hpp"
#include "amped/potential/exchange_correlation.hpp"
#include "amped/potential/hartree.hpp"
#include "silicon.hpp"
#include "timing.hpp"

#include <cstdio>

using namespace amped;
using amped::benchmark::silicon_grid;
using amped::benchmark::time_ms;
using System = amped::benchmark::Silicon;

namespace {

constexpr int band_count = 128;

template <RealScalar Real>
void time_density_of_bands(const System& system, int fft_bands, const Vector<double>& density) {
    const GridBlock<Complex<Real>> grid("grid", 1, fft_bands, silicon_grid[0], silicon_grid[1],
                                        silicon_grid[2]);
    const BatchedFft<Real> fft(grid);
    const CoefficientBlock<Complex<Real>> psi("psi", 1, band_count, system.basis.size());
    amped::benchmark::fill_bands(psi);
    const VectorBatch<double> weights("weights", band_count, 1);
    fill("weights", weights, 2.0);

    const double milliseconds =
        time_ms([&] { density_of(system.basis, fft, psi, weights, grid, density); });
    std::printf("density of the bands, %s, %3d on the grid %8.3f ms\n",
                std::same_as<Real, float> ? "single" : "double", fft_bands, milliseconds);
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    const auto file = amped::benchmark::silicon_pseudopotential_file();
    if (!file) return 1;
    const System system(*file);
    const DensityGrid grid(system.cell, silicon_grid, 4 * amped::benchmark::silicon_cutoff);
    const Vector<double> density("density", grid.point_count());
    const Vector<double> potential("potential", grid.point_count());

    std::printf("execution space: %s, %d bands\n", ExecutionSpace::name(), band_count);
    for (const int fft_bands : {8, 16}) {
        time_density_of_bands<float>(system, fft_bands, density);
        time_density_of_bands<double>(system, fft_bands, density);
    }

    std::printf("sum of atomic densities %8.3f ms\n", time_ms([&] {
                    atomic_starting_density(grid, system.atoms, system.species, density);
                }));
    std::printf("Hartree potential %8.3f ms\n",
                time_ms([&] { add_hartree(grid, density, potential); }));
    std::printf("LDA %8.3f ms\n", time_ms([&] {
                    add_exchange_correlation(xc::Functional::lda, grid, density, potential);
                }));
    std::printf("PBE %8.3f ms\n", time_ms([&] {
                    add_exchange_correlation(xc::Functional::pbe, grid, density, potential);
                }));
    return 0;
}
