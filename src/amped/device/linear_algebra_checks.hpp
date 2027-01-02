// SPDX-License-Identifier: Apache-2.0
//
// Checks of the arguments of LinearAlgebra, shared by all its backends.
//
// Each function throws std::invalid_argument if the arrays do not fit together.
// A backend calls one of them first and can then pass the arrays on to its
// vendor library, which would not notice, or not say what is wrong.
#pragma once

#include "amped/device/types.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace amped::detail {

/// Throws "<operation>: <message>" unless the condition holds.
inline void require(bool condition, const char* operation, const char* message) {
    if (!condition) throw std::invalid_argument(std::string(operation) + ": " + message);
}

/// overlap = left^H * right, for blocks of bands.
template <typename Left, typename Right, typename Matrix>
void require_overlap_fits(const Left& left, const Right& right, const Matrix& overlap) {
    require(right.extent(1) == left.extent(1), "overlap", "blocks differ in coefficient count");
    require(overlap.extent(0) == left.extent(0) && overlap.extent(1) == right.extent(0), "overlap",
            "result must be (left bands) x (right bands)");
}

/// The same at every k-point.
template <typename Left, typename Right, typename Matrices>
void require_overlaps_fit(const Left& left, const Right& right, const Matrices& overlaps) {
    require(right.extent(0) == left.extent(0) && overlaps.extent(2) == left.extent(0),
            "overlap_each", "arguments differ in k-points");
    require(right.extent(2) == left.extent(2), "overlap_each",
            "blocks differ in coefficient count");
    require(overlaps.extent(0) == left.extent(1) && overlaps.extent(1) >= right.extent(1),
            "overlap_each", "results must be (left bands) x (at least the right bands)");
}

/// rotated = bands * rotation, for blocks of bands.
template <typename Bands, typename Matrix, typename Rotated>
void require_rotation_fits(const char* operation, const Bands& bands, const Matrix& rotation,
                           const Rotated& rotated) {
    require(rotated.extent(1) == bands.extent(1), operation, "blocks differ in coefficient count");
    require(rotation.extent(0) == bands.extent(0) && rotation.extent(1) == rotated.extent(0),
            operation, "rotation must be (bands in) x (bands out)");
    require(bands.data() != rotated.data(), operation, "result must not alias the input");
}

/// The same at every k-point.
template <typename Bands, typename Matrices, typename Rotated>
void require_rotations_fit(const char* operation, const Bands& bands, const Matrices& rotations,
                           const Rotated& rotated) {
    require(rotated.extent(0) == bands.extent(0) && rotations.extent(2) == bands.extent(0),
            operation, "arguments differ in k-points");
    require(rotated.extent(2) == bands.extent(2), operation, "blocks differ in coefficient count");
    require(rotations.extent(0) == bands.extent(1) && rotations.extent(1) >= rotated.extent(1),
            operation, "rotations must be (bands in) x (at least the bands out)");
    require(bands.data() != rotated.data(), operation, "result must not alias the input");
}

/// product = left * right for `columns` columns, with small matrices at every k-point.
/// `rows` and `inner` are the sizes of `left`.
template <typename Right, typename Product>
void require_products_fit(const char* operation, std::size_t rows, std::size_t inner,
                          std::size_t kpoints, const Right& right, const Product& product,
                          int columns) {
    require(right.extent(2) == kpoints && product.extent(2) == kpoints, operation,
            "arguments differ in k-points");
    require(right.extent(0) == inner && product.extent(0) == rows, operation,
            "the matrices do not fit together");
    require(columns >= 0 && static_cast<std::size_t>(columns) <= right.extent(1) &&
                static_cast<std::size_t>(columns) <= product.extent(1),
            operation, "more columns than the matrices have");
    require(right.data() != product.data(), operation, "result must not alias the input");
}

template <typename Left, typename Right, typename Product>
void require_products_fit(const Left& left, const Right& right, const Product& product,
                          int columns) {
    require(left.data() != product.data(), "multiply_each", "result must not alias the input");
    require_products_fit("multiply_each", left.extent(0), left.extent(1), left.extent(2), right,
                         product, columns);
}

/// bands <- bands * factor^{-1}.
template <typename Matrix, typename Bands>
void require_triangular_solve_fits(const Matrix& factor, const Bands& bands) {
    require(factor.extent(0) == bands.extent(0) && factor.extent(1) == bands.extent(0),
            "solve_upper_triangular", "factor must be bands x bands");
}

/// The inverse of each factor times the first `columns` columns of each matrix, or those times
/// the inverse if it is on the right.
template <typename Factors, typename Matrices>
void require_inverses_fit(const Factors& factors, bool on_the_right, const Matrices& matrices,
                          int columns) {
    const char* const operation = "apply_inverse_each";
    const std::size_t n = factors.extent(0);
    const auto used = static_cast<std::size_t>(columns);
    require(factors.extent(1) == n, operation, "the factors must be square");
    require(matrices.extent(2) == factors.extent(2), operation, "one factor per matrix is needed");
    require(columns >= 0 && used <= matrices.extent(1), operation, "too many columns");
    require(on_the_right ? used == n : matrices.extent(0) == n, operation,
            "the factors and the matrices differ in size");
}

/// A square matrix, or a batch of them, within the size that scratch was reserved for.
template <typename Matrix>
void require_square(const char* operation, const Matrix& matrix, std::size_t max_dimension) {
    require(matrix.extent(0) == matrix.extent(1), operation, "matrix must be square");
    require(matrix.extent(0) <= max_dimension, operation,
            "matrix is larger than the reserved max_dimension");
}

/// A batch no larger than the number of matrices that scratch was reserved for.
template <typename Matrices>
void require_batch_fits(const char* operation, const Matrices& matrices, std::size_t max_matrices) {
    require(matrices.extent(2) <= max_matrices, operation,
            "more matrices than the reserved max_matrices");
}

/// Matrices that follow one another without gaps, for a library that has no
/// argument for the distance between them.
template <typename Matrices>
void require_contiguous(const char* operation, const Matrices& matrices) {
    require(matrices.span_is_contiguous(), operation, "the matrices must be contiguous");
}

/// Room for the eigenvalues of a matrix, or of every matrix of a batch. For a
/// single matrix and its vector the extents compared last are both 1: that is what
/// Kokkos returns for an index that an array does not have.
template <typename Matrix, typename Values>
void require_eigenvalues_fit(const char* operation, const Matrix& matrix,
                             const Values& eigenvalues) {
    require(eigenvalues.extent(0) == matrix.extent(0) && eigenvalues.extent(1) == matrix.extent(2),
            operation, "one eigenvalue per row of each matrix is required");
}

}  // namespace amped::detail
