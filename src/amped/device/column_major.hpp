// SPDX-License-Identifier: Apache-2.0
//
// The arrays of the device layer as BLAS and LAPACK see them.
//
// Those libraries take column-major matrices: a pointer and the leading dimension,
// the distance between the starts of two columns. A block of bands is such a
// matrix too, with one band per column: (coefficients x bands).
#pragma once

#include "amped/device/types.hpp"

#include <algorithm>

namespace amped::detail {

// The distance is read from the array and not taken to be its number of rows: for
// a part of a larger array, such as the corner of a matrix, it is larger. BLAS
// wants at least 1, also for an empty array.

template <typename S>
int leading_dimension(const DenseMatrix<S>& matrix) {
    return std::max(1, static_cast<int>(matrix.stride(1)));
}

template <typename S>
int leading_dimension(const BandBlock<S>& bands) {
    return std::max(1, static_cast<int>(bands.stride(0)));
}

}  // namespace amped::detail
