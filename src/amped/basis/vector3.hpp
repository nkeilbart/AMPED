// SPDX-License-Identifier: Apache-2.0
//
// Three-component vectors and 3x3 matrices for geometry on the host.
//
// These are for setup code: lattice vectors, k-points, atomic positions. Data
// that loops run over on the device lives in the arrays of device/types.hpp.
#pragma once

#include <array>
#include <cmath>

namespace amped {

using Vector3 = std::array<double, 3>;

/// Three vectors, stored as the rows of a matrix.
using Matrix3 = std::array<Vector3, 3>;

constexpr double dot(const Vector3& a, const Vector3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

constexpr Vector3 cross(const Vector3& a, const Vector3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

constexpr Vector3 scaled(double factor, const Vector3& a) {
    return {factor * a[0], factor * a[1], factor * a[2]};
}

inline double norm(const Vector3& a) {
    return std::sqrt(dot(a, a));
}

/// The vector c[0] * rows[0] + c[1] * rows[1] + c[2] * rows[2].
constexpr Vector3 combination(const Vector3& c, const Matrix3& rows) {
    Vector3 result{};
    for (int axis = 0; axis < 3; ++axis) {
        result[axis] = c[0] * rows[0][axis] + c[1] * rows[1][axis] + c[2] * rows[2][axis];
    }
    return result;
}

}  // namespace amped
