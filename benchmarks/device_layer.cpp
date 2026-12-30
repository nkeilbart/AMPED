// SPDX-License-Identifier: Apache-2.0
//
// Times the device-layer operations that dominate a plane-wave calculation, in
// single and double precision:
//   - a batched FFT round trip (to reciprocal space and back)
//   - the band overlap matrix, native and with emulated double precision
//
// Every case has the same total number of grid points, so the numbers show how
// the cost depends on batch shape and precision.
#include "amped/device/fft.hpp"
#include "amped/device/linear_algebra.hpp"
#include "timing.hpp"

#include <array>
#include <cstdio>

using namespace amped;
using amped::benchmark::time_ms;

namespace {

/// Device memory reserved for emulated products: more than the largest case
/// here was seen to need (benchmarks/emulation_memory_cuda.cpp).
constexpr std::size_t emulation_workspace_bytes = std::size_t(5) << 30;

template <RealScalar Real>
void run(int n, int bands) {
    using S = Complex<Real>;
    const char* precision = std::same_as<Real, float> ? "single" : "double";

    GridBlock<S> grid("grid", 1, bands, n, n, n);
    Kokkos::deep_copy(grid, S(1, 0));
    BatchedFft<Real> fft(grid);
    const double fft_ms = time_ms([&] {
        fft.to_reciprocal(grid);
        fft.to_real(grid);
    });

    // The same round trip without the 1/N scaling pass. The values grow
    // by a factor of N with every repetition and overflow in single precision,
    // which does not change the time; they are set anew afterwards.
    const double unscaled_ms = time_ms([&] {
        fft.to_reciprocal_unscaled(grid);
        fft.to_real(grid);
    });
    Kokkos::deep_copy(grid, S(1, 0));

    // Reuse the grid data as a (bands x coefficients) block for the overlap.
    BandBlock<S> block(grid.data(), bands, n * n * n);
    DenseMatrix<S> overlap("overlap", bands, bands);
    LinearAlgebra linear_algebra(LinearAlgebraShape{
        .max_dimension = bands, .emulation_workspace_bytes = emulation_workspace_bytes});
    const double native_ms =
        time_ms([&] { linear_algebra.overlap(block, block, overlap, ProductPrecision::native); });
    const double emulated_ms =
        time_ms([&] { linear_algebra.overlap(block, block, overlap, ProductPrecision::emulated); });

    std::printf(
        "%4d^3 x %4d bands  %s  fft %7.3f ms  unscaled %7.3f ms  overlap %8.3f ms  "
        "emulated %8.3f ms\n",
        n, bands, precision, fft_ms, unscaled_ms, native_ms, emulated_ms);
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    std::printf("execution space: %s\n", ExecutionSpace::name());

    struct Case {
        int grid_points_per_side;
        int bands;
    };
    const std::array<Case, 3> cases = {{
        {.grid_points_per_side = 32, .bands = 512},
        {.grid_points_per_side = 64, .bands = 64},
        {.grid_points_per_side = 128, .bands = 8},
    }};
    for (const Case& c : cases) {
        run<float>(c.grid_points_per_side, c.bands);
        run<double>(c.grid_points_per_side, c.bands);
    }
    return 0;
}
