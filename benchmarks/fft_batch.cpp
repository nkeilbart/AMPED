// SPDX-License-Identifier: Apache-2.0
//
// Times the batched FFT round trip against the amount of data in one call.
//
// For each grid, the number of bands doubles until the block reaches about a
// gigabyte. The cost per grid point is printed for the whole block in one call,
// for the same block transformed in two and in four pieces, and for the piece
// size that BatchedFft measures to be fastest. If one call over a large block
// is slower per point than several calls over smaller ones, the columns show
// where that starts: at a number of bytes (the hardware) or at a number of
// bands or a grid size (the FFT library).
#include "amped/device/fft.hpp"
#include "timing.hpp"

#include <array>
#include <cstdio>

using namespace amped;
using amped::benchmark::time_ms;

namespace {

constexpr double megabyte = 1024.0 * 1024.0;

/// Nanoseconds per grid point and transform, for a round trip over the block
/// with `bands_per_call` bands handed to the FFT library at a time.
template <RealScalar Real>
double cost_per_point(const GridBlock<Complex<Real>>& grid, int bands_per_call) {
    const BatchedFft<Real> fft(grid, bands_per_call);
    const double ms = time_ms([&] {
        fft.to_reciprocal_unscaled(grid);
        fft.to_real(grid);
    });
    Kokkos::deep_copy(grid, Complex<Real>(1, 0));
    return 1e6 * ms / (2.0 * static_cast<double>(grid.size()));
}

template <RealScalar Real>
void run(int n, int bands) {
    using S = Complex<Real>;
    const char* precision = std::same_as<Real, float> ? "single" : "double";

    GridBlock<S> grid("grid", 1, bands, n, n, n);
    Kokkos::deep_copy(grid, S(1, 0));
    const double megabytes = static_cast<double>(grid.size() * sizeof(S)) / megabyte;

    const double whole = cost_per_point<Real>(grid, bands);
    const double halves = bands >= 2 ? cost_per_point<Real>(grid, bands / 2) : 0.0;
    const double quarters = bands >= 4 ? cost_per_point<Real>(grid, bands / 4) : 0.0;

    const int measured_bands = BatchedFft<Real>::fastest_transforms_per_call(grid);
    Kokkos::deep_copy(grid, S(1, 0));
    const double measured = cost_per_point<Real>(grid, measured_bands);

    std::printf(
        "%4d^3 x %5d bands  %s  %7.1f MB  ns/point: whole %6.3f  halves %6.3f  quarters %6.3f  "
        "measured choice %6.3f with %7.1f MB per call\n",
        n, bands, precision, megabytes, whole, halves, quarters, measured,
        megabytes * measured_bands / bands);
}

template <RealScalar Real>
void sweep(int n) {
    constexpr double largest_megabytes = 1100.0;
    const double band_megabytes = static_cast<double>(n) * n * n * sizeof(Complex<Real>) / megabyte;
    for (int bands = 1; bands * band_megabytes <= largest_megabytes; bands *= 2) {
        if (bands * band_megabytes < 4.0) continue;
        run<Real>(n, bands);
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    std::printf("execution space: %s\n", ExecutionSpace::name());

    for (const int n : std::array{32, 48, 64, 96, 128}) sweep<float>(n);
    for (const int n : std::array{32, 64, 128}) sweep<double>(n);
    return 0;
}
