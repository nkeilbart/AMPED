// SPDX-License-Identifier: Apache-2.0
//
// The arrays of the device layer as BLAS and LAPACK see them.
//
// Those libraries take column-major matrices: a pointer, the distance between
// columns and, for many matrices at once, the distance between matrices. A block
// of bands is such a matrix too, with one band per column: (coefficients x bands).
#pragma once

#include "amped/device/types.hpp"

#include <cstdint>

namespace amped::detail {

/// One matrix, or several that follow one another in memory.
template <typename S>
struct ColumnMajor {
    S* first;                      ///< where the first matrix starts
    int leading_dimension;         ///< entries between the starts of two columns
    std::int64_t matrix_distance;  ///< entries between the starts of two matrices

    /// Where matrix number `index` starts.
    [[nodiscard]] S* matrix(int index) const { return first + index * matrix_distance; }
};

/// The extents of a product c = op(a) * b, and how many of them there are.
struct ProductShape {
    int rows;       ///< of c and op(a)
    int columns;    ///< of c and b
    int inner;      ///< columns of op(a) and rows of b
    int count = 1;  ///< number of products, one per k-point
};

template <typename S>
ColumnMajor<S> column_major(const DenseMatrix<S>& matrix) {
    return {matrix.data(), static_cast<int>(matrix.extent(0)), 0};
}

template <typename S>
ColumnMajor<S> column_major(const DenseMatrixBatch<S>& matrices) {
    const auto rows = static_cast<std::int64_t>(matrices.extent(0));
    const auto columns = static_cast<std::int64_t>(matrices.extent(1));
    return {matrices.data(), static_cast<int>(rows), rows * columns};
}

template <typename S>
ColumnMajor<S> column_major(const BandBlock<S>& bands) {
    return {bands.data(), static_cast<int>(bands.extent(1)), 0};
}

template <typename S>
ColumnMajor<S> column_major(const CoefficientBlock<S>& blocks) {
    const auto bands = static_cast<std::int64_t>(blocks.extent(1));
    const auto coefficients = static_cast<std::int64_t>(blocks.extent(2));
    return {blocks.data(), static_cast<int>(coefficients), bands * coefficients};
}

/// left^H * right for the bands of one k-point.
template <typename S>
ProductShape overlap_shape(const BandBlock<S>& left, const BandBlock<S>& right) {
    return {.rows = static_cast<int>(left.extent(0)),
            .columns = static_cast<int>(right.extent(0)),
            .inner = static_cast<int>(left.extent(1))};
}

/// left^H * right for the bands of every k-point.
template <typename S>
ProductShape overlap_shape(const CoefficientBlock<S>& left, const CoefficientBlock<S>& right) {
    return {.rows = static_cast<int>(left.extent(1)),
            .columns = static_cast<int>(right.extent(1)),
            .inner = static_cast<int>(left.extent(2)),
            .count = static_cast<int>(left.extent(0))};
}

/// bands * rotation for the bands of one k-point.
template <typename S, typename Result>
ProductShape rotation_shape(const BandBlock<S>& bands, const BandBlock<Result>& rotated) {
    return {.rows = static_cast<int>(bands.extent(1)),
            .columns = static_cast<int>(rotated.extent(0)),
            .inner = static_cast<int>(bands.extent(0))};
}

/// bands * rotation for the bands of every k-point.
template <typename S, typename Result>
ProductShape rotation_shape(const CoefficientBlock<S>& bands,
                            const CoefficientBlock<Result>& rotated) {
    return {.rows = static_cast<int>(bands.extent(2)),
            .columns = static_cast<int>(rotated.extent(1)),
            .inner = static_cast<int>(bands.extent(1)),
            .count = static_cast<int>(bands.extent(0))};
}

/// left * right for the leading `columns` columns, with small matrices at every k-point.
template <typename S>
ProductShape product_shape(const DenseMatrixBatch<S>& left, int columns) {
    return {.rows = static_cast<int>(left.extent(0)),
            .columns = columns,
            .inner = static_cast<int>(left.extent(1)),
            .count = static_cast<int>(left.extent(2))};
}

}  // namespace amped::detail
