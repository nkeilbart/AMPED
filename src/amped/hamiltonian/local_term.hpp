// SPDX-License-Identifier: Apache-2.0
//
// The kinetic energy and the local potential, applied to a block of bands.
//
// With psi(r) = exp(i k.r) u(r) and u(r) = sum_G c(G) exp(i G.r), these two terms of
// H psi are
//     (T psi)(G) = |k+G|^2 / 2 * c(G)
//     (V psi)(G) = (1/N) sum_r V(r) u(r) exp(-i G.r),
// with N the number of grid points. The kinetic term is diagonal in the plane
// waves and the local potential is diagonal on the real-space grid, so V psi is
// formed by going to the grid, multiplying, and coming back: two FFTs per band.
//
// The grid block usually holds fewer bands than the coefficient block, so the
// bands go through it a few at a time. Every pass transforms the whole block, so
// the number of bands is best a multiple of what the block holds. The kinetic term
// costs no pass of its own: it is added in the kernel that reads the coefficients
// off the grid.
#pragma once

#include "amped/basis/transfer.hpp"
#include "amped/device/fft.hpp"
#include "amped/device/parallel.hpp"

#include <algorithm>
#include <stdexcept>

namespace amped {

namespace detail {

/// u(r) <- V(r) u(r) for every band on the grid. The potential holds one
/// value per grid point, in hartree.
template <RealScalar Real>
void multiply_by_potential(const Vector<double>& potential, const GridBlock<Complex<Real>>& grid) {
    const auto points = flattened(grid);
    for_each(
        "multiply_by_potential", extents(points.extent(0), points.extent(1), points.extent(2)),
        AMPED_KERNEL(int k, int band, int point) {
            points(k, band, point) *= static_cast<Real>(potential(point));
        });
}

/// h_psi(G) = |k+G|^2 / 2 * psi(G) + scale * (the grid value at G), for the
/// bands of `bands`. Padding entries are set to zero.
template <RealScalar Real>
void collect_kinetic_and_local(const PlaneWaveBasis& basis,
                               const CoefficientBlock<Complex<Real>>& psi,
                               const GridBlock<Complex<Real>>& grid, Real scale,
                               const BandRange& bands,
                               const CoefficientBlock<Complex<Real>>& h_psi) {
    const auto& grid_index = basis.grid_index();
    const auto& kinetic_energy = basis.kinetic_energy();
    const auto points = flattened(grid);
    const int first_band = bands.first;

    for_each(
        "collect_kinetic_and_local", extents(basis.kpoints().count(), bands.count, basis.size()),
        AMPED_KERNEL(int k, int band, int g) {
            const int point = grid_index(k, g);
            const int b = first_band + band;
            if (point == PlaneWaveBasis::padding) {
                h_psi(k, b, g) = Complex<Real>(0);
            } else {
                h_psi(k, b, g) = static_cast<Real>(kinetic_energy(k, g)) * psi(k, b, g) +
                                 scale * points(k, band, point);
            }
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

}  // namespace detail

/// h_psi = (T + V) psi for every band of the block.
///
/// `potential` is the local potential on the FFT grid of the basis, in hartree,
/// one value per point in the order (x * ny + y) * nz + z. `grid` is scratch
/// with the grid of the basis and room for any number of bands; `fft` must
/// have been planned for it. `h_psi` must not alias `psi`.
template <RealScalar Real>
void apply_kinetic_and_local(const PlaneWaveBasis& basis, const BatchedFft<Real>& fft,
                             const Vector<double>& potential,
                             const CoefficientBlock<Complex<Real>>& psi,
                             const GridBlock<Complex<Real>>& grid,
                             const CoefficientBlock<Complex<Real>>& h_psi) {
    if (h_psi.data() == psi.data()) {
        throw std::invalid_argument("apply_kinetic_and_local: h_psi must not alias psi");
    }
    if (h_psi.layout() != psi.layout()) {
        throw std::invalid_argument("apply_kinetic_and_local: h_psi and psi differ in shape");
    }
    if (potential.extent(0) != grid.extent(2) * grid.extent(3) * grid.extent(4)) {
        throw std::invalid_argument("apply_kinetic_and_local: the potential does not fit the grid");
    }
    const int band_count = static_cast<int>(psi.extent(1));
    const int bands_per_pass = static_cast<int>(grid.extent(1));
    const Real scale = BatchedFft<Real>::inverse_grid_size(grid);

    for (int first = 0; first < band_count; first += bands_per_pass) {
        const BandRange bands{.first = first,
                              .count = std::min(bands_per_pass, band_count - first)};
        coefficients_to_grid(basis, psi, bands, grid);
        if (bands.count < bands_per_pass) detail::clear_unused_bands(grid, bands.count);
        fft.to_real(grid);
        detail::multiply_by_potential(potential, grid);
        fft.to_reciprocal_unscaled(grid);
        detail::collect_kinetic_and_local(basis, psi, grid, scale, bands, h_psi);
    }
}

}  // namespace amped
