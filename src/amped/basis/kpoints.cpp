// SPDX-License-Identifier: Apache-2.0
#include "amped/basis/kpoints.hpp"

#include <stdexcept>

namespace amped {

namespace {

/// The coordinate of grid point n along one axis, in (-1/2, 1/2].
double grid_coordinate(int n, int divisions, int shift) {
    // Work in half steps so that the folding below is exact integer arithmetic.
    const int half_steps = 2 * n + shift;
    const int period = 2 * divisions;
    const int folded = (half_steps > divisions) ? half_steps - period : half_steps;
    return static_cast<double>(folded) / period;
}

void check_arguments(const std::array<int, 3>& divisions, const std::array<int, 3>& shift) {
    for (int axis = 0; axis < 3; ++axis) {
        if (divisions[axis] < 1) {
            throw std::invalid_argument("monkhorst_pack: divisions must be at least 1");
        }
        if (shift[axis] != 0 && shift[axis] != 1) {
            throw std::invalid_argument("monkhorst_pack: a shift must be 0 or 1");
        }
    }
}

}  // namespace

KPoints monkhorst_pack(const std::array<int, 3>& divisions, const std::array<int, 3>& shift) {
    check_arguments(divisions, shift);

    const int total = divisions[0] * divisions[1] * divisions[2];
    KPoints kpoints;
    kpoints.fractional.reserve(total);
    kpoints.weights.assign(total, 1.0 / total);

    for (int n1 = 0; n1 < divisions[0]; ++n1) {
        for (int n2 = 0; n2 < divisions[1]; ++n2) {
            for (int n3 = 0; n3 < divisions[2]; ++n3) {
                kpoints.fractional.push_back({grid_coordinate(n1, divisions[0], shift[0]),
                                              grid_coordinate(n2, divisions[1], shift[1]),
                                              grid_coordinate(n3, divisions[2], shift[2])});
            }
        }
    }
    return kpoints;
}

KPoints gamma_point() {
    return monkhorst_pack({1, 1, 1});
}

}  // namespace amped
