// SPDX-License-Identifier: Apache-2.0
//
// Times a batched FFT round trip on cubic grids of every size in a range, to
// show which grid sizes are cheap. The result is the time per grid point, which
// would be the same for every size if only the number of points mattered.
//
// Usage: fft_sizes_benchmark [smallest] [largest] [grid points per call] [all]
//
// Only the sizes that fft_grid_for may choose are timed, unless "all" is given.
// The cost table in basis/fft_size_costs.hpp holds the double-precision column
// of this program's output.
#include "amped/basis/fft_grid.hpp"
#include "amped/device/fft.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string_view>

using namespace amped;

namespace {

constexpr int repetitions = 10;

/// Grid points transformed per call unless given, shared between the bands of the batch.
constexpr long default_points_per_call = 1L << 23;

/// Average wall time of one round trip in milliseconds, after one warm-up call.
template <RealScalar Real>
double round_trip_ms(int n, int bands) {
    GridBlock<Complex<Real>> grid("grid", 1, bands, n, n, n);
    BatchedFft<Real> fft(grid);

    double seconds = 0;
    for (int r = 0; r <= repetitions; ++r) {
        // The transforms are not scaled, so each trip multiplies the values by N.
        Kokkos::deep_copy(grid, Complex<Real>(1, 0));
        Kokkos::fence();
        Kokkos::Timer timer;
        fft.to_reciprocal_unscaled(grid);
        fft.to_real(grid);
        Kokkos::fence();
        const bool is_warm_up = (r == 0);
        if (!is_warm_up) seconds += timer.seconds();
    }
    return 1000.0 * seconds / repetitions;
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    const int smallest = (argc > 1) ? std::atoi(argv[1]) : 16;
    const int largest = (argc > 2) ? std::atoi(argv[2]) : 200;
    const long points_per_call = (argc > 3) ? std::atol(argv[3]) : default_points_per_call;
    const bool every_size = (argc > 4) && std::string_view(argv[4]) == "all";

    std::printf("# execution space: %s\n", ExecutionSpace::name());
    std::printf("# size  bands  single ns/point  double ns/point\n");
    for (int n = smallest; n <= largest; ++n) {
        if (!every_size && !is_fft_friendly(n)) continue;
        const long points = static_cast<long>(n) * n * n;
        const int bands = static_cast<int>(std::max(1L, points_per_call / points));
        const double nanoseconds_per_ms = 1e6;
        const double batch_points = static_cast<double>(points) * bands;
        const double single_ns = nanoseconds_per_ms * round_trip_ms<float>(n, bands) / batch_points;
        const double double_ns =
            nanoseconds_per_ms * round_trip_ms<double>(n, bands) / batch_points;
        std::printf("%5d  %5d  %8.4f  %8.4f\n", n, bands, single_ns, double_ns);
        std::fflush(stdout);
    }
    return 0;
}
