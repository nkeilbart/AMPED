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

namespace amped::detail {

inline void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

/// overlap = left^H * right, for blocks of bands.
template <typename Left, typename Right, typename Matrix>
void require_overlap_fits(const Left& left, const Right& right, const Matrix& overlap) {
    require(right.extent(1) == left.extent(1), "overlap: blocks differ in coefficient count");
    require(overlap.extent(0) == left.extent(0) && overlap.extent(1) == right.extent(0),
            "overlap: result must be (left bands) x (right bands)");
}

/// rotated = bands * rotation, for blocks of bands.
template <typename Bands, typename Matrix, typename Rotated>
void require_rotation_fits(const Bands& bands, const Matrix& rotation, const Rotated& rotated) {
    require(rotated.extent(1) == bands.extent(1), "rotate: blocks differ in coefficient count");
    require(rotation.extent(0) == bands.extent(0) && rotation.extent(1) == rotated.extent(0),
            "rotate: rotation must be (bands in) x (bands out)");
    require(bands.data() != rotated.data(), "rotate: result must not alias the input");
}

/// bands <- bands * factor^{-1}.
template <typename Matrix, typename Bands>
void require_triangular_solve_fits(const Matrix& factor, const Bands& bands) {
    require(factor.extent(0) == bands.extent(0) && factor.extent(1) == bands.extent(0),
            "solve_upper_triangular: factor must be bands x bands");
}

/// A matrix to factorize, within the size that scratch was reserved for.
template <typename Matrix>
void require_factorization_fits(const Matrix& matrix, std::size_t max_dimension) {
    require(matrix.extent(0) == matrix.extent(1), "cholesky: matrix must be square");
    require(matrix.extent(0) <= max_dimension,
            "cholesky: matrix is larger than the reserved max_dimension");
}

/// A matrix to diagonalize, within the size that scratch was reserved for.
template <typename Matrix, typename Values>
void require_eigensolve_fits(const Matrix& matrix, const Values& eigenvalues,
                             std::size_t max_dimension) {
    require(matrix.extent(0) == matrix.extent(1), "hermitian_eigensolve: matrix must be square");
    require(eigenvalues.extent(0) == matrix.extent(0),
            "hermitian_eigensolve: one eigenvalue per row is required");
    require(matrix.extent(0) <= max_dimension,
            "hermitian_eigensolve: matrix is larger than the reserved max_dimension");
}

}  // namespace amped::detail
