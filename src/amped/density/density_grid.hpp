// SPDX-License-Identifier: Apache-2.0
//
// The grid on which the density and the potentials live, and the transforms
// between their real-space values and their Fourier coefficients.
//
// A real-space function with the periodicity of the cell is
//     f(r) = sum_G f(G) exp(i G . r).
// The density is a sum of squares of wave functions, so it contains
// reciprocal lattice vectors up to twice as long as those of the wave
// functions: its cutoff energy is four times theirs. The Hartree potential and
// the gradients that exchange-correlation functionals need are computed from
// the coefficients f(G), where they are simple multiplications.
//
// The DensityGrid holds the list of these G vectors and scratch for a few
// fields at once. A caller fills fields in real space, transforms, works on
// the coefficients, and transforms back. The fields are transformed one after the
// other, which needs working memory for only one. Everything is in double precision:
// the work here is small next to the wave functions, and the total energy is
// taken from it.
#pragma once

#include "amped/basis/plane_waves.hpp"
#include "amped/device/fft.hpp"
#include "amped/device/parallel.hpp"

#include <cstddef>

namespace amped {

/// The Cartesian components of G vectors in 1/bohr, for use in loop bodies. They are
/// computed where they are needed, which costs less than reading them from memory.
struct WaveVectors {
    PlaneWaveVectorTable<int> miller;
    Kokkos::Array<Kokkos::Array<double, 3>, 3> reciprocal;  ///< b1, b2 and b3

    /// Component `axis` of G = m1 b1 + m2 b2 + m3 b3.
    AMPED_DEVICE_FUNCTION double operator()(int g, int axis) const {
        return miller(0, g, 0) * reciprocal[0][axis] + miller(0, g, 1) * reciprocal[1][axis] +
               miller(0, g, 2) * reciprocal[2][axis];
    }
};

class DensityGrid {
public:
    /// Fields that can be transformed together. The fields are complex and the functions
    /// real, so two of them hold the three components of a gradient.
    static constexpr int field_count = 2;

    /// Real- or reciprocal-space values on the FFT grid. Indexed (0, field, x, y, z).
    using Fields = GridBlock<Complex<double>>;

    /// Fourier coefficients. Indexed (0, field, G vector).
    using Coefficients = CoefficientBlock<Complex<double>>;

    /// `cutoff` is the cutoff of the density in hartree: four times that of
    /// the wave functions. Every G vector below it must fit on `grid`.
    DensityGrid(const Cell& cell, const GridShape& grid, double cutoff);

    /// The G vectors, as a basis with the single k-point Gamma.
    [[nodiscard]] const PlaneWaveBasis& basis() const { return basis_; }

    /// The Cartesian components of the G vectors.
    [[nodiscard]] WaveVectors wave_vectors() const;

    /// The number of points of the FFT grid.
    [[nodiscard]] std::size_t point_count() const { return point_count_; }

    /// The volume each grid point stands for, in bohr^3: integrals over the
    /// cell are sums over the grid points times this.
    [[nodiscard]] double volume_per_point() const {
        return basis_.cell().volume() / static_cast<double>(point_count_);
    }

    /// Scratch for the fields on the grid.
    [[nodiscard]] const Fields& fields() const { return fields_; }

    /// Scratch for the coefficients of the fields.
    [[nodiscard]] const Coefficients& coefficients() const { return coefficients_; }

    /// Copies a real function, one value per grid point, into a field.
    void load(const Vector<double>& values, int field) const;

    /// Adds factor * (the real part of a field) to `values`.
    void add_real_part(int field, double factor, const Vector<double>& values) const;

    /// From real-space values in fields 0 ... count - 1 to their coefficients
    /// f(G). Coefficients beyond the cutoff are dropped. The fields then hold all the
    /// coefficients that fit on the grid, times the number of grid points.
    void to_reciprocal(int count) const;

    /// From coefficients 0 ... count - 1 to real-space values in the fields.
    void to_real(int count) const;

private:
    /// One field, as a grid block of its own in the same memory.
    [[nodiscard]] Fields field(int number) const;

    PlaneWaveBasis basis_;
    std::size_t point_count_;
    Fields fields_;
    Coefficients coefficients_;
    BatchedFft<double> fft_;  // for one field
};

}  // namespace amped
