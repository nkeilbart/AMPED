// SPDX-License-Identifier: Apache-2.0
//
// Times the trip of a block of bands from plane-wave coefficients to real space
// and back, in single and double precision:
//   - placing the coefficients on the FFT grid
//   - the two FFTs (to real space, and back without the 1/N scaling)
//   - reading the coefficients off the grid, with the 1/N folded in
//   - the whole trip, without and with a multiplication by a local potential
//     in real space
//
// The trip with the potential is the work of Quantum ESPRESSO's vloc_psi, which
// on a GPU handles 16 bands per call. The last two cases are 64-atom silicon as
// QE sets it up (edge 20.4 bohr, 25 Ry, 72^3 grid), for a direct comparison
// with the vloc_psi line of its timing report.
#include "amped/basis/transfer.hpp"
#include "amped/device/fft.hpp"
#include "timing.hpp"

#include <array>
#include <cstdio>
#include <numbers>

using namespace amped;
using amped::benchmark::time_ms;

namespace {

/// A cubic cell, a wave-function cutoff, a grid and a number of bands.
struct Case {
    double edge;    // bohr
    double cutoff;  // hartree
    int grid_points_per_side;
    int bands;
};

/// A case in a cell of edge 2 pi whose density just fits on a grid with n
/// points a side.
Case case_filling_grid(int n, int bands) {
    // With edge 2 pi the Miller indices of the density reach sqrt(8 * cutoff).
    const double largest_index = 0.5 * n - 1;
    return {.edge = 2 * std::numbers::pi,
            .cutoff = largest_index * largest_index / 8,
            .grid_points_per_side = n,
            .bands = bands};
}

/// Multiplies every band on the real-space grid by a local potential.
template <RealScalar Real>
void apply_potential(const Vector<Real>& potential, const GridBlock<Complex<Real>>& grid) {
    const auto points = flattened(grid);
    for_each(
        "apply_potential", extents(points.extent(0), points.extent(1), points.extent(2)),
        AMPED_KERNEL(int k, int band, int point) { points(k, band, point) *= potential(point); });
}

template <RealScalar Real>
void run(const Case& c) {
    using S = Complex<Real>;
    const char* precision = std::same_as<Real, float> ? "single" : "double";

    const int n = c.grid_points_per_side;
    const Cell cell({{{c.edge, 0, 0}, {0, c.edge, 0}, {0, 0, c.edge}}});
    const GridShape shape{n, n, n};
    const PlaneWaveBasis basis(cell, shape, gamma_point(), c.cutoff);

    CoefficientBlock<S> coefficients("coefficients", 1, c.bands, basis.size());
    GridBlock<S> grid("grid", 1, c.bands, n, n, n);
    Vector<Real> potential("potential", static_cast<std::size_t>(n) * n * n);
    fill("ones", coefficients, S(1, 0));
    fill("one", potential, Real(1));
    BatchedFft<Real> fft(grid);
    const Real scale = BatchedFft<Real>::inverse_grid_size(grid);
    const BandRange bands{.first = 0, .count = c.bands};

    const double to_grid_ms =
        time_ms([&] { coefficients_to_grid(basis, coefficients, bands, grid); });
    const double fft_ms = time_ms([&] {
        fft.to_real(grid);
        fft.to_reciprocal_unscaled(grid);
    });
    const double from_grid_ms =
        time_ms([&] { grid_to_coefficients(basis, grid, scale, bands, coefficients); });
    const double round_trip_ms = time_ms([&] {
        coefficients_to_grid(basis, coefficients, bands, grid);
        fft.to_real(grid);
        fft.to_reciprocal_unscaled(grid);
        grid_to_coefficients(basis, grid, scale, bands, coefficients);
    });
    const double with_potential_ms = time_ms([&] {
        coefficients_to_grid(basis, coefficients, bands, grid);
        fft.to_real(grid);
        apply_potential(potential, grid);
        fft.to_reciprocal_unscaled(grid);
        grid_to_coefficients(basis, grid, scale, bands, coefficients);
    });

    std::printf(
        "%4d^3 x %4d bands  %7d plane waves  %s  to grid %6.3f ms  ffts %7.3f ms  "
        "from grid %6.3f ms  round trip %7.3f ms  with potential %7.3f ms\n",
        n, c.bands, basis.size(), precision, to_grid_ms, fft_ms, from_grid_ms, round_trip_ms,
        with_potential_ms);
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    std::printf("execution space: %s\n", ExecutionSpace::name());

    const Case silicon_64_atoms{
        .edge = 20.4, .cutoff = 12.5, .grid_points_per_side = 72, .bands = 16};
    Case silicon_all_bands = silicon_64_atoms;
    silicon_all_bands.bands = 128;

    const std::array<Case, 5> cases = {{
        case_filling_grid(32, 512),
        case_filling_grid(64, 64),
        case_filling_grid(128, 8),
        silicon_64_atoms,
        silicon_all_bands,
    }};
    for (const Case& c : cases) {
        run<float>(c);
        run<double>(c);
    }
    return 0;
}
