// SPDX-License-Identifier: Apache-2.0
//
// A small model system for tests that need a Hamiltonian.
#pragma once

#include "amped/basis/plane_waves.hpp"
#include "amped/device/parallel.hpp"
#include "amped/device/workspace.hpp"
#include "amped/pseudopotential/projectors.hpp"
#include "amped/pseudopotential/testing.hpp"
#include "amped/testing/helpers.hpp"

#include <array>
#include <vector>

namespace amped::testing {

/// Three atoms of two species in a skewed cell, with two k-points whose plane
/// wave sets differ in size.
///   species 0: projectors with l = 0, 1, 0 (the two with l = 0 are coupled)
///   species 1: one projector with l = 2
struct ModelSystem {
    static constexpr double cutoff = 10.0;

    Cell cell{{{{7.0, 0.4, -0.3}, {0.6, 6.5, 0.5}, {-0.2, 0.7, 8.0}}}};
    KPoints kpoints = monkhorst_pack({2, 1, 1}, {0, 0, 1});
    PlaneWaveBasis basis{cell, fft_grid_for(cell, 4 * cutoff), kpoints, cutoff};
    Atoms atoms{{0, 1, 0}, {{0.1, 0.2, 0.3}, {0.6, 0.55, 0.8}, {0.9, 0.05, 0.45}}};
    NonlocalProjectors projectors{basis, atoms, species()};

    static std::vector<Pseudopotential> species() {
        Pseudopotential first = empty_pseudopotential(10.0, 2001);
        add_gaussian_projector(first, 0, 0.7);
        add_gaussian_projector(first, 1, 0.7);
        add_gaussian_projector(first, 0, 0.9);
        first.coupling = {2.0, 0.0,  0.3,  //
                          0.0, -1.0, 0.0,  //
                          0.3, 0.0,  0.5};

        Pseudopotential second = empty_pseudopotential(10.0, 2001);
        add_gaussian_projector(second, 2, 0.7);
        second.coupling = {4.0};
        return {first, second};
    }
};

/// The scratch for `band_count` bands of `system`, with room for `fft_bands` of them on
/// the grid at once.
inline WorkspaceShape shape_for(const ModelSystem& system, int band_count, int fft_bands) {
    WorkspaceShape shape;
    shape.kpoints = system.kpoints.count();
    shape.bands = band_count;
    shape.coefficients = system.basis.size();
    shape.grid = system.basis.grid();
    shape.fft_bands = fft_bands;
    shape.projectors = system.projectors.count();
    return shape;
}

/// A block of bands with different values everywhere and zeros at padding.
template <typename Real>
CoefficientBlock<Complex<Real>> sample_bands(const ModelSystem& system, int band_count, int seed) {
    CoefficientBlock<Complex<Real>> block("bands", system.kpoints.count(), band_count,
                                          system.basis.size());
    for (int k = 0; k < system.kpoints.count(); ++k) {
        fill_with_samples(bands_at(block, k), seed + k);
    }
    const auto& grid_index = system.basis.grid_index();
    for_each(
        "clear_padding", extents(block.extent(0), block.extent(1), block.extent(2)),
        AMPED_KERNEL(int k, int band, int g) {
            if (grid_index(k, g) == PlaneWaveBasis::padding) block(k, band, g) = Complex<Real>(0);
        });
    return block;
}

/// A potential on the grid of `system` with value(i) at every point whose index along
/// `axis` is i.
template <typename Value>
Vector<double> potential_by_plane(const ModelSystem& system, const Value& value, int axis = 0) {
    const GridShape& grid = system.basis.grid();
    std::vector<double> values;
    for (int x = 0; x < grid[0]; ++x) {
        for (int y = 0; y < grid[1]; ++y) {
            for (int z = 0; z < grid[2]; ++z) {
                values.push_back(value(std::array<int, 3>{x, y, z}[axis]));
            }
        }
    }
    Vector<double> potential("potential", values.size());
    copy_from_host(values, potential);
    return potential;
}

}  // namespace amped::testing
