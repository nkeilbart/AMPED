// SPDX-License-Identifier: Apache-2.0
//
// Measured cost of FFTs for the grid sizes from 8 to 400 that fft_grid_for may choose.
//
// The time of a transform is not simply proportional to the number of grid
// points: it depends on how the size factorizes, and sizes close to each other
// can differ by a factor of two. This table lets the grid choice weigh that.
//
// Each entry is the time per grid point, in nanoseconds, of a double-precision
// round trip (to reciprocal space and back) on a cubic grid of that size,
// measured with benchmarks/fft_sizes.cpp on an NVIDIA RTX 5080 with cuFFT from
// CUDA 13.4. The same table is used on every backend so that a calculation
// gets the same grid, and so the same numbers, wherever it runs.
#pragma once

#include <array>

namespace amped {

struct FftSizeCost {
    int size;
    double nanoseconds_per_point;
};

// Positional entries keep the table readable as {size, cost}, and a measured
// cost that happens to resemble a mathematical constant is not one.
// NOLINTBEGIN(modernize-use-designated-initializers,modernize-use-std-numbers)
// clang-format off
inline constexpr std::array<FftSizeCost, 87> fft_size_costs = {{
    {8, 0.163},
    {9, 0.184},
    {10, 0.244},
    {12, 0.236},
    {14, 0.253},
    {15, 0.294},
    {16, 0.207},
    {18, 0.315},
    {20, 0.277},
    {21, 0.422},
    {24, 0.292},
    {25, 0.336},
    {27, 0.332},
    {28, 0.372},
    {30, 0.314},
    {32, 0.275},
    {35, 0.392},
    {36, 0.330},
    {40, 0.344},
    {42, 0.384},
    {45, 0.434},
    {48, 0.329},
    {49, 0.445},
    {50, 0.483},
    {54, 0.417},
    {56, 0.367},
    {60, 0.462},
    {63, 0.489},
    {64, 0.358},
    {70, 0.497},
    {72, 0.377},
    {75, 0.699},
    {80, 0.390},
    {81, 0.454},
    {84, 0.489},
    {90, 0.495},
    {96, 0.401},
    {98, 0.796},
    {100, 0.424},
    {105, 0.618},
    {108, 0.461},
    {112, 0.513},
    {120, 0.447},
    {125, 0.544},
    {126, 0.613},
    {128, 0.470},
    {135, 0.514},
    {140, 0.551},
    {144, 0.428},
    {147, 0.927},
    {150, 0.530},
    {160, 0.511},
    {162, 0.548},
    {168, 0.601},
    {175, 0.599},
    {180, 0.615},
    {189, 0.559},
    {192, 0.456},
    {196, 0.526},
    {200, 0.572},
    {210, 0.616},
    {216, 0.505},
    {224, 0.543},
    {225, 0.634},
    {240, 0.544},
    {243, 0.574},
    {245, 0.713},
    {250, 0.714},
    {252, 0.572},
    {256, 0.541},
    {270, 0.590},
    {280, 0.568},
    {288, 0.506},
    {294, 1.117},
    {300, 0.686},
    {315, 0.678},
    {320, 0.508},
    {324, 0.594},
    {336, 0.590},
    {343, 0.680},
    {350, 0.737},
    {360, 0.616},
    {375, 0.874},
    {378, 0.636},
    {384, 0.503},
    {392, 0.597},
    {400, 0.724},
}};
// clang-format on
// NOLINTEND(modernize-use-designated-initializers,modernize-use-std-numbers)

}  // namespace amped
