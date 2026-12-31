// SPDX-License-Identifier: Apache-2.0
//
// Choice of the FFT grid for a cell and a cutoff.
//
// The grid must be large enough to hold every plane wave within the cutoff.
// Above that minimum the choice is free, and it matters: the time of an FFT
// depends strongly on how the grid size factorizes. The grid is therefore
// chosen as the one with the lowest estimated FFT time, using the measured
// costs in fft_size_costs.hpp, and not simply as the smallest that fits.
#pragma once

#include "amped/basis/cell.hpp"

#include <array>

namespace amped {

/// The number of grid points along each lattice vector.
using GridShape = std::array<int, 3>;

/// True if n has no prime factor other than 2, 3, 5 and 7. Only such sizes are
/// used: cuFFT and FFTW have special algorithms for them, though not all are equally
/// fast.
bool is_fft_friendly(int n);

/// The smallest FFT-friendly size that is at least `minimum`.
int next_fft_size(int minimum);

/// The largest Miller index |m_i| that a grid of this shape represents for both
/// signs. An even grid has one unpaired index, n/2, which is not counted.
constexpr GridShape largest_miller_index(const GridShape& grid) {
    return {(grid[0] - 1) / 2, (grid[1] - 1) / 2, (grid[2] - 1) / 2};
}

/// The smallest grid, FFT-friendly or not, that holds every reciprocal lattice
/// vector G with |G|^2 / 2 <= cutoff (in hartree).
GridShape minimum_grid_for(const Cell& cell, double cutoff);

/// The smallest FFT-friendly grid with at least `minimum` points along each axis.
GridShape smallest_fft_grid(const GridShape& minimum);

/// The estimated time in nanoseconds of one FFT round trip on this grid.
///
/// A three-dimensional transform is one pass of one-dimensional transforms
/// along each axis, so the cost per point is the average over the three axes
/// of the measured cost for that axis's size.
double estimated_fft_time(const GridShape& grid);

/// The FFT-friendly grid with at least `minimum` points along each axis that
/// has the lowest estimated FFT time. Only sizes a limited way above the minimum are
/// considered, since every other array on the grid grows with it.
GridShape cheapest_fft_grid(const GridShape& minimum);

/// How the grid is chosen among those large enough for the cutoff.
enum class GridChoice {
    /// The grid with the lowest estimated FFT time. It can be somewhat larger
    /// than necessary.
    fastest,
    /// The smallest FFT-friendly grid, as most plane-wave codes choose it. Use
    /// this on hardware for which the measured costs do not hold. To use exactly
    /// the grid of another code, pass it to the basis: which sizes count as
    /// friendly differs (Quantum ESPRESSO leaves out the factor 7).
    smallest,
};

/// The choice made when none is given. It is set when the code is built, with
/// the CMake option AMPED_DEFAULT_GRID_CHOICE (fastest or smallest).
#ifndef AMPED_DEFAULT_GRID_CHOICE
#error "AMPED_DEFAULT_GRID_CHOICE is not defined: link to the CMake target amped_basis"
#endif
inline constexpr GridChoice default_grid_choice = GridChoice::AMPED_DEFAULT_GRID_CHOICE;

/// The grid to use for plane waves with |G|^2 / 2 <= cutoff (in hartree).
///
/// For the density of norm-conserving wave functions with cutoff E, pass 4 E:
/// the density contains products of two plane waves, so its wave vectors reach
/// twice as far.
GridShape fft_grid_for(const Cell& cell, double cutoff, GridChoice choice = default_grid_choice);

}  // namespace amped
