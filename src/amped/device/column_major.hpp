// SPDX-License-Identifier: Apache-2.0
//
// The arrays of the device layer as BLAS and LAPACK see them.
//
// Those libraries take column-major matrices: a pointer, the distance between
// columns and, for many matrices at once, the distance between matrices. A block
// of bands is such a matrix too, with one band per column: (coefficients x bands).
#pragma once

#include "amped/device/types.hpp"

#include <algorithm>
#include <cstddef>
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

// Distances are read from the array and not computed from its extents: for a part of
// a larger array, such as the corner of a matrix, they are larger. BLAS wants a
// leading dimension of at least 1, also for an empty array.

inline int at_least_one(std::size_t distance) {
    return std::max(1, static_cast<int>(distance));
}

template <typename S>
ColumnMajor<S> column_major(const DenseMatrix<S>& matrix) {
    return {matrix.data(), at_least_one(matrix.stride(1)), 0};
}

template <typename S>
ColumnMajor<S> column_major(const DenseMatrixBatch<S>& matrices) {
    return {matrices.data(), at_least_one(matrices.stride(1)),
            static_cast<std::int64_t>(matrices.stride(2))};
}

template <typename S>
ColumnMajor<S> column_major(const BandBlock<S>& bands) {
    return {bands.data(), at_least_one(bands.stride(0)), 0};
}

template <typename S>
ColumnMajor<S> column_major(const CoefficientBlock<S>& blocks) {
    return {blocks.data(), at_least_one(blocks.stride(1)),
            static_cast<std::int64_t>(blocks.stride(0))};
}

template <typename ArrayType>
int leading_dimension(const ArrayType& array) {
    return column_major(array).leading_dimension;
}

/// What becomes of the numbers already in the result of a product.
enum class Keep {
    nothing,  ///< they are overwritten
    result,   ///< the product is added to them
};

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

/// The same for left^H * right.
template <typename S>
ProductShape adjoint_product_shape(const DenseMatrixBatch<S>& left, int columns) {
    return {.rows = static_cast<int>(left.extent(1)),
            .columns = columns,
            .inner = static_cast<int>(left.extent(0)),
            .count = static_cast<int>(left.extent(2))};
}

}  // namespace amped::detail
