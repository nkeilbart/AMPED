// SPDX-License-Identifier: Apache-2.0
//
// Sums over real functions on the grid, one value per grid point. Multiplied
// by the volume per grid point they are integrals over the cell.
#pragma once

#include "amped/device/parallel.hpp"

namespace amped {

/// sum of (a(r) - b(r)) * c(r) over the grid points.
inline double sum_of_difference_times(const Vector<double>& a, const Vector<double>& b,
                                      const Vector<double>& c) {
    return sum_over<double>(
        "sum_of_difference_times", extents(a.extent(0)),
        AMPED_KERNEL(int point, double& sum) { sum += (a(point) - b(point)) * c(point); });
}

/// sum of |a(r) - b(r)| over the grid points.
inline double sum_of_absolute_difference(const Vector<double>& a, const Vector<double>& b) {
    return sum_over<double>(
        "sum_of_absolute_difference", extents(a.extent(0)),
        AMPED_KERNEL(int point, double& sum) { sum += Kokkos::abs(a(point) - b(point)); });
}

/// to(r) = from(r) at every grid point.
inline void copy_values(const Vector<double>& from, const Vector<double>& to) {
    for_each(
        "copy_values", extents(from.extent(0)),
        AMPED_KERNEL(int point) { to(point) = from(point); });
}

}  // namespace amped
