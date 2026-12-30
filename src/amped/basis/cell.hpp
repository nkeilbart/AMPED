// SPDX-License-Identifier: Apache-2.0
//
// The periodic simulation cell.
//
// Lengths are in bohr, as everywhere in the code (Hartree atomic units). The
// reciprocal lattice vectors b_j are defined by a_i . b_j = 2 pi delta_ij, so a
// plane wave exp(i G.r) with G = m1 b1 + m2 b2 + m3 b3 and integer m has the
// periodicity of the cell.
#pragma once

#include "amped/basis/vector3.hpp"

namespace amped {

class Cell {
public:
    /// Builds a cell from its three lattice vectors, given as rows, in bohr.
    /// Throws std::invalid_argument if the vectors do not span a volume.
    explicit Cell(const Matrix3& lattice_vectors);

    /// The lattice vectors a_1, a_2, a_3 as rows, in bohr.
    [[nodiscard]] const Matrix3& lattice_vectors() const { return lattice_vectors_; }

    /// The reciprocal lattice vectors b_1, b_2, b_3 as rows, in 1/bohr.
    [[nodiscard]] const Matrix3& reciprocal_vectors() const { return reciprocal_vectors_; }

    /// The cell volume in bohr^3.
    [[nodiscard]] double volume() const { return volume_; }

    /// The Cartesian wave vector f[0] b_1 + f[1] b_2 + f[2] b_3, in 1/bohr.
    [[nodiscard]] Vector3 wave_vector(const Vector3& fractional) const {
        return combination(fractional, reciprocal_vectors_);
    }

private:
    Matrix3 lattice_vectors_;
    Matrix3 reciprocal_vectors_;
    double volume_;
};

}  // namespace amped
