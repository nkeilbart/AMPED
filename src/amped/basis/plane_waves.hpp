// SPDX-License-Identifier: Apache-2.0
//
// The plane-wave basis of the wave functions.
//
// At k-point k a wave function is expanded as
//     psi(r) = sum_G c(G) exp(i (k + G) . r),
// over the reciprocal lattice vectors G whose kinetic energy |k + G|^2 / 2 is
// at most the cutoff (see cutoff.hpp for the exact comparison). The set of G differs from one
// k-point to the next.
//
// The basis stores, for every k-point, a list of its plane waves. All lists
// have the length of the longest one so that they fit one rectangular table;
// the unused entries at the end of a shorter list are padding. Coefficients at
// padding entries are zero and stay zero.
//
// Plane waves are listed in the order in which they lie on the FFT grid, so
// that moving coefficients to and from the grid walks through memory in one
// direction.
#pragma once

#include "amped/basis/cell.hpp"
#include "amped/basis/fft_grid.hpp"
#include "amped/basis/kpoints.hpp"
#include "amped/device/types.hpp"

#include <vector>

namespace amped {

class PlaneWaveBasis {
public:
    /// Marks a padding entry in grid_index().
    static constexpr int padding = -1;

    /// Lists the plane waves with |k + G|^2 / 2 <= cutoff (in hartree) at every
    /// k-point. Throws std::invalid_argument if one of them does not fit on
    /// the grid, or if a k-point has none.
    ///
    /// The density holds products of two wave functions, with wave vectors twice as
    /// long. For a density without errors from the grid, make the grid for four times
    /// the cutoff (see fft_grid_for); this is not checked.
    PlaneWaveBasis(const Cell& cell, const GridShape& grid, const KPoints& kpoints, double cutoff);

    [[nodiscard]] const Cell& cell() const { return cell_; }
    [[nodiscard]] const GridShape& grid() const { return grid_; }
    [[nodiscard]] const KPoints& kpoints() const { return kpoints_; }
    [[nodiscard]] double cutoff() const { return cutoff_; }

    /// The number of plane waves at each k-point, without padding.
    [[nodiscard]] const std::vector<int>& counts() const { return counts_; }

    /// The length of every list: the largest of counts().
    [[nodiscard]] int size() const { return size_; }

    /// Where each plane wave lies on the FFT grid: the point index
    /// (x * ny + y) * nz + z, or `padding`. Indexed (k-point, plane wave).
    [[nodiscard]] const PlaneWaveTable<int>& grid_index() const { return grid_index_; }

    /// |k + G|^2 / 2 in hartree; zero at padding. Indexed (k-point, plane wave).
    [[nodiscard]] const PlaneWaveTable<double>& kinetic_energy() const { return kinetic_energy_; }

    /// The integers m with G = m1 b1 + m2 b2 + m3 b3; zero at padding.
    /// Indexed (k-point, plane wave, component).
    [[nodiscard]] const PlaneWaveVectorTable<int>& miller_indices() const {
        return miller_indices_;
    }

private:
    Cell cell_;
    GridShape grid_;
    KPoints kpoints_;
    double cutoff_;

    std::vector<int> counts_;
    int size_ = 0;

    PlaneWaveTable<int> grid_index_;
    PlaneWaveTable<double> kinetic_energy_;
    PlaneWaveVectorTable<int> miller_indices_;
};

}  // namespace amped
