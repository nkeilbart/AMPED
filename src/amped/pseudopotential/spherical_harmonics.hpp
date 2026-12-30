// SPDX-License-Identifier: Apache-2.0
//
// Real spherical harmonics up to l = 3.
//
// They are the real combinations of the complex Y_lm: for m > 0 proportional to
// cos(m phi), for m < 0 to sin(|m| phi). They are orthonormal on the unit
// sphere. Written in the Cartesian components (x, y, z) of the unit vector.
#pragma once

#include "amped/basis/vector3.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace amped {

/// Y_lm in the direction of `vector`, which need not have unit length.
///
/// The zero vector has no direction; for it Y_00 is returned for l = 0 and zero
/// otherwise, which is the right limit wherever the harmonic multiplies a
/// radial function that vanishes like q^l.
inline double real_spherical_harmonic(int l, int m, const Vector3& vector) {
    const double pi = std::numbers::pi;
    if (l == 0) return 0.5 / std::sqrt(pi);

    const double length = norm(vector);
    if (length == 0) return 0;
    const double x = vector[0] / length;
    const double y = vector[1] / length;
    const double z = vector[2] / length;

    if (l == 1) {
        const double c = std::sqrt(3 / (4 * pi));
        switch (m) {
            case -1:
                return c * y;
            case 0:
                return c * z;
            case 1:
                return c * x;
            default:
                break;
        }
    }
    if (l == 2) {
        const double c = 0.5 * std::sqrt(15 / pi);
        switch (m) {
            case -2:
                return c * x * y;
            case -1:
                return c * y * z;
            case 0:
                return 0.25 * std::sqrt(5 / pi) * (3 * z * z - 1);
            case 1:
                return c * x * z;
            case 2:
                return 0.5 * c * (x * x - y * y);
            default:
                break;
        }
    }
    if (l == 3) {
        const double c3 = 0.25 * std::sqrt(35 / (2 * pi));
        const double c2 = 0.5 * std::sqrt(105 / pi);
        const double c1 = 0.25 * std::sqrt(21 / (2 * pi));
        switch (m) {
            case -3:
                return c3 * y * (3 * x * x - y * y);
            case -2:
                return c2 * x * y * z;
            case -1:
                return c1 * y * (5 * z * z - 1);
            case 0:
                return 0.25 * std::sqrt(7 / pi) * z * (5 * z * z - 3);
            case 1:
                return c1 * x * (5 * z * z - 1);
            case 2:
                return 0.5 * c2 * (x * x - y * y) * z;
            case 3:
                return c3 * x * (x * x - 3 * y * y);
            default:
                break;
        }
    }
    throw std::invalid_argument("real_spherical_harmonic: need 0 <= l <= 3 and |m| <= l");
}

}  // namespace amped
