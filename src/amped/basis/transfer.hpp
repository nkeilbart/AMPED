// SPDX-License-Identifier: Apache-2.0
//
// Moving wave functions between their plane-wave coefficients and the FFT grid.
//
// A wave function is stored as one coefficient per plane wave. To transform it
// to real space the coefficients are first placed on the reciprocal-space FFT
// grid, each at the point of its G vector, with zeros everywhere else. After
// the transform back, the coefficients are read off the grid again.
//
// Grid blocks usually hold fewer bands than coefficient blocks, so both
// functions work on a range of bands.
#pragma once

#include "amped/basis/plane_waves.hpp"
#include "amped/device/parallel.hpp"

#include <stdexcept>
#include <utility>

namespace amped {

/// Bands first ... first + count - 1 of a coefficient block. They correspond to
/// bands 0 ... count - 1 of a grid block.
struct BandRange {
    int first;
    int count;
};

namespace detail {

template <typename S>
void check_transfer(const PlaneWaveBasis& basis, const CoefficientBlock<S>& coefficients,
                    const BandRange& bands, const GridBlock<S>& grid) {
    const GridShape& shape = basis.grid();
    const bool grid_matches = std::cmp_equal(grid.extent(0), basis.kpoints().count()) &&
                              std::cmp_equal(grid.extent(2), shape[0]) &&
                              std::cmp_equal(grid.extent(3), shape[1]) &&
                              std::cmp_equal(grid.extent(4), shape[2]);
    const bool coefficients_match =
        std::cmp_equal(coefficients.extent(0), basis.kpoints().count()) &&
        std::cmp_equal(coefficients.extent(2), basis.size());
    const bool bands_fit = bands.first >= 0 && bands.count >= 0 &&
                           std::cmp_less_equal(bands.count, grid.extent(1)) &&
                           std::cmp_less_equal(bands.first + bands.count, coefficients.extent(1));

    if (!grid_matches) throw std::invalid_argument("transfer: the grid block does not match");
    if (!coefficients_match) throw std::invalid_argument("transfer: the coefficients do not match");
    if (!bands_fit) throw std::invalid_argument("transfer: the band range does not fit");
}

}  // namespace detail

/// Sets the padding entries of a coefficient block to zero.
template <RealScalar Real>
void clear_padding(const PlaneWaveBasis& basis, const CoefficientBlock<Complex<Real>>& block) {
    const auto& grid_index = basis.grid_index();
    for_each(
        "clear_padding", extents(block.extent(0), block.extent(1), block.extent(2)),
        AMPED_KERNEL(int k, int band, int g) {
            if (grid_index(k, g) == PlaneWaveBasis::padding) block(k, band, g) = Complex<Real>(0);
        });
}

/// Sets the bands of the grid block from number `first` on to zero. A pass with fewer
/// bands than the block holds transforms the others too, and what is left in them would
/// grow from pass to pass until it overflows.
template <RealScalar Real>
void clear_unused_bands(const GridBlock<Complex<Real>>& grid, int first) {
    const auto points = flattened(grid);
    for_each(
        "clear_unused_bands", extents(points.extent(0), points.extent(1) - first, points.extent(2)),
        AMPED_KERNEL(int k, int band, int point) {
            points(k, first + band, point) = Complex<Real>(0);
        });
}

/// Places the coefficients of `bands` on the reciprocal-space grid. Grid points
/// that carry no plane wave are set to zero. Bands of the grid block beyond
/// `bands.count` are not touched.
template <RealScalar Real>
void coefficients_to_grid(const PlaneWaveBasis& basis,
                          const Input<CoefficientBlock<Complex<Real>>>& coefficients,
                          const BandRange& bands, const GridBlock<Complex<Real>>& grid) {
    detail::check_transfer(basis, coefficients, bands, grid);

    const auto& grid_index = basis.grid_index();
    const auto points = flattened(grid);
    const int first_band = bands.first;

    for_each(
        "clear_grid", extents(basis.kpoints().count(), bands.count, points.extent(2)),
        AMPED_KERNEL(int k, int band, int point) { points(k, band, point) = Complex<Real>(0); });
    for_each(
        "coefficients_to_grid", extents(basis.kpoints().count(), bands.count, basis.size()),
        AMPED_KERNEL(int k, int band, int g) {
            const int point = grid_index(k, g);
            if (point != PlaneWaveBasis::padding) {
                points(k, band, point) = coefficients(k, first_band + band, g);
            }
        });
}

/// Reads the coefficients of `bands` off the reciprocal-space grid, multiplied
/// by `scale`. Padding entries are set to zero.
///
/// Passing the FFT's 1/N as `scale` after an unscaled transform saves a pass
/// over the grid.
template <RealScalar Real>
void grid_to_coefficients(const PlaneWaveBasis& basis, const Input<GridBlock<Complex<Real>>>& grid,
                          Input<Real> scale, const BandRange& bands,
                          const CoefficientBlock<Complex<Real>>& coefficients) {
    detail::check_transfer(basis, coefficients, bands, grid);

    const auto& grid_index = basis.grid_index();
    const auto points = flattened(grid);
    const int first_band = bands.first;

    for_each(
        "grid_to_coefficients", extents(basis.kpoints().count(), bands.count, basis.size()),
        AMPED_KERNEL(int k, int band, int g) {
            const int point = grid_index(k, g);
            const bool is_plane_wave = (point != PlaneWaveBasis::padding);
            coefficients(k, first_band + band, g) =
                is_plane_wave ? scale * points(k, band, point) : Complex<Real>(0);
        });
}

}  // namespace amped
