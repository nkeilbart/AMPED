// SPDX-License-Identifier: Apache-2.0
//
// The electron density of a block of bands.
//
//     n(r) = sum over k-points and bands of  w * |psi(r)|^2 / volume,
//
// where w is the number of electrons the band holds: its occupation times the
// weight of its k-point. With orthonormal bands, each normalized to
// sum_G |c(G)|^2 = 1, the density integrates to the sum of the w.
//
// The bands go through the grid block a few at a time, as in the Hamiltonian.
#pragma once

#include "amped/basis/transfer.hpp"
#include "amped/device/fft.hpp"
#include "amped/device/parallel.hpp"

#include <algorithm>
#include <stdexcept>

namespace amped {

namespace detail {

/// density(r) += scale * sum over k-points and bands of weight * |psi(r)|^2,
/// for the bands of `bands`, which are on the grid in real space.
template <RealScalar Real>
void add_squares(const GridBlock<Complex<Real>>& grid, const VectorBatch<double>& weights,
                 const BandRange& bands, double scale, const Vector<double>& density) {
    const auto points = flattened(grid);
    const int kpoints = static_cast<int>(points.extent(0));
    const int first_band = bands.first;
    const int band_count = bands.count;
    for_each(
        "add_squares", extents(points.extent(2)), AMPED_KERNEL(int point) {
            double sum = 0;
            for (int k = 0; k < kpoints; ++k) {
                for (int band = 0; band < band_count; ++band) {
                    const Complex<Real> value = points(k, band, point);
                    const auto square = static_cast<double>(value.real() * value.real() +
                                                            value.imag() * value.imag());
                    sum += weights(first_band + band, k) * square;
                }
            }
            density(point) += scale * sum;
        });
}

}  // namespace detail

/// Fills `density` with the density of the bands `psi`, in electrons per
/// bohr^3, one value per point of the FFT grid of the basis.
///
/// `weights`, indexed (band, k-point), holds the electrons in each band:
/// occupation times k-point weight. `grid` is scratch with the grid of the
/// basis and room for any number of bands; `fft` must have been planned for it.
template <RealScalar Real>
void density_of(const PlaneWaveBasis& basis, const BatchedFft<Real>& fft,
                const CoefficientBlock<Complex<Real>>& psi, const VectorBatch<double>& weights,
                const GridBlock<Complex<Real>>& grid, const Vector<double>& density) {
    if (weights.extent(0) != psi.extent(1) || weights.extent(1) != psi.extent(0)) {
        throw std::invalid_argument("density_of: the weights do not match the bands");
    }
    if (density.extent(0) != grid.extent(2) * grid.extent(3) * grid.extent(4)) {
        throw std::invalid_argument("density_of: the density does not match the grid");
    }
    const int band_count = static_cast<int>(psi.extent(1));
    const int bands_per_pass = static_cast<int>(grid.extent(1));
    const double scale = 1 / basis.cell().volume();

    fill("clear_density", density, 0.0);
    for (int first = 0; first < band_count; first += bands_per_pass) {
        const BandRange bands{.first = first,
                              .count = std::min(bands_per_pass, band_count - first)};
        coefficients_to_grid(basis, psi, bands, grid);
        if (bands.count < bands_per_pass) clear_unused_bands(grid, bands.count);
        fft.to_real(grid);
        detail::add_squares(grid, weights, bands, scale, density);
    }
}

}  // namespace amped
