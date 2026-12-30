// SPDX-License-Identifier: Apache-2.0
#include "amped/basis/cell.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace amped {

Cell::Cell(const Matrix3& lattice_vectors) : lattice_vectors_(lattice_vectors) {
    const Vector3& a1 = lattice_vectors_[0];
    const Vector3& a2 = lattice_vectors_[1];
    const Vector3& a3 = lattice_vectors_[2];

    // Negative for a left-handed set of vectors; the sign cancels in b_j below.
    const double signed_volume = dot(a1, cross(a2, a3));
    volume_ = std::abs(signed_volume);

    const double longest = std::max({norm(a1), norm(a2), norm(a3)});
    const double flatness_limit = 1e-12 * longest * longest * longest;
    if (!(volume_ > flatness_limit)) {
        throw std::invalid_argument("Cell: the lattice vectors do not span a volume");
    }

    const double factor = 2.0 * std::numbers::pi / signed_volume;
    reciprocal_vectors_[0] = scaled(factor, cross(a2, a3));
    reciprocal_vectors_[1] = scaled(factor, cross(a3, a1));
    reciprocal_vectors_[2] = scaled(factor, cross(a1, a2));
}

}  // namespace amped
