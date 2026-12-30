// SPDX-License-Identifier: Apache-2.0
//
// Wall-clock timing shared by the benchmark programs.
#pragma once

#include <Kokkos_Core.hpp>

namespace amped::benchmark {

/// Average wall time of `operation` in milliseconds, after one warm-up call.
template <typename Operation>
double time_ms(Operation&& operation, int repetitions = 20) {
    operation();
    Kokkos::fence();
    Kokkos::Timer timer;
    for (int r = 0; r < repetitions; ++r) operation();
    Kokkos::fence();
    return 1000.0 * timer.seconds() / repetitions;
}

}  // namespace amped::benchmark
