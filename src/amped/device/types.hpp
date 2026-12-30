// SPDX-License-Identifier: Apache-2.0
//
// Scalar and array types shared by the whole code.
//
// Every array on the device is one of the aliases below. Keeping to one set of
// types means modules can hand arrays to each other without converting them.
#pragma once

#include <Kokkos_Core.hpp>

#include <concepts>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace amped {

/// Where kernels run and where arrays live. Fixed when Kokkos is configured.
using ExecutionSpace = Kokkos::DefaultExecutionSpace;
using MemorySpace = ExecutionSpace::memory_space;

template <typename T>
concept RealScalar = std::same_as<T, float> || std::same_as<T, double>;

template <RealScalar Real>
using Complex = Kokkos::complex<Real>;

/// An element type the device layer supports: real or complex, single or double.
template <typename T>
concept Scalar =
    RealScalar<T> || std::same_as<T, Complex<float>> || std::same_as<T, Complex<double>>;

namespace detail {
template <typename S>
struct RealOf {
    using type = S;
};
template <typename Real>
struct RealOf<Kokkos::complex<Real>> {
    using type = Real;
};
}  // namespace detail

/// The real type underlying a scalar: RealOf<Complex<float>> is float.
template <Scalar S>
using RealOf = typename detail::RealOf<S>::type;

template <Scalar S>
inline constexpr bool is_complex = !RealScalar<S>;

// --- Arrays -----------------------------------------------------------------
//
// Large blocks are row-major (LayoutRight) with the batch indices first, so the
// data of one band is contiguous and FFTs batch over the leading indices.
// Small dense matrices are column-major (LayoutLeft), the layout BLAS and LAPACK
// expect.

/// One value per entry, for example eigenvalues.
template <typename S>
using Vector = Kokkos::View<S*, MemorySpace>;

/// A small dense matrix, typically bands x bands. Indexed (row, column).
template <typename S>
using DenseMatrix = Kokkos::View<S**, Kokkos::LayoutLeft, MemorySpace>;

/// One small dense matrix per k-point. Indexed (row, column, k-point), so that
/// each matrix is contiguous and column-major like a DenseMatrix.
template <typename S>
using DenseMatrixBatch = Kokkos::View<S***, Kokkos::LayoutLeft, MemorySpace>;

/// One vector per k-point, for example eigenvalues. Indexed (entry, k-point).
template <typename S>
using VectorBatch = Kokkos::View<S**, Kokkos::LayoutLeft, MemorySpace>;

/// Bands at one k-point. Indexed (band, coefficient).
template <typename S>
using BandBlock = Kokkos::View<S**, Kokkos::LayoutRight, MemorySpace>;

/// Bands at several k-points. Indexed (k-point, band, coefficient).
template <typename S>
using CoefficientBlock = Kokkos::View<S***, Kokkos::LayoutRight, MemorySpace>;

/// Bands on the real- or reciprocal-space grid. Indexed (k-point, band, x, y, z).
template <typename S>
using GridBlock = Kokkos::View<S*****, Kokkos::LayoutRight, MemorySpace>;

/// A rectangular table of values, for data that is none of the others. Indexed
/// (row, column); what the rows and columns are is stated where it is used.
template <typename T>
using Table = Kokkos::View<T**, Kokkos::LayoutRight, MemorySpace>;

/// One value per plane wave at each k-point. Indexed (k-point, plane wave).
template <typename T>
using PlaneWaveTable = Kokkos::View<T**, Kokkos::LayoutRight, MemorySpace>;

/// A few values per plane wave at each k-point, for example the three Miller
/// indices. Indexed (k-point, plane wave, component).
template <typename T>
using PlaneWaveVectorTable = Kokkos::View<T***, Kokkos::LayoutRight, MemorySpace>;

// --- Parts of arrays --------------------------------------------------------
//
// These name a part of an array. Nothing is allocated or copied.

/// A grid block with the three grid axes merged into one, so that a grid point is
/// addressed by the single index (x * ny + y) * nz + z. Indexed (k-point, band,
/// grid point). The block must be contiguous; any other is refused.
template <typename S>
CoefficientBlock<S> flattened(const GridBlock<S>& grid) {
    if (!grid.span_is_contiguous()) {
        throw std::invalid_argument("flattened: the grid block is not contiguous");
    }
    const auto points = grid.extent(2) * grid.extent(3) * grid.extent(4);
    return CoefficientBlock<S>(grid.data(), grid.extent(0), grid.extent(1), points);
}

/// A grid block for fewer bands, in the memory of `grid`. Its bands are not those of
/// `grid`, unless there is one k-point.
template <typename S>
GridBlock<S> smaller_grid_block(const GridBlock<S>& grid, int bands) {
    if (!grid.span_is_contiguous() || std::cmp_greater(bands, grid.extent(1))) {
        throw std::invalid_argument("smaller_grid_block: the grid block has no room for it");
    }
    return GridBlock<S>(grid.data(), grid.extent(0), bands, grid.extent(2), grid.extent(3),
                        grid.extent(4));
}

/// The bands of one k-point.
template <typename S>
BandBlock<S> bands_at(const CoefficientBlock<S>& block, int kpoint) {
    return Kokkos::subview(block, kpoint, Kokkos::ALL, Kokkos::ALL);
}

/// The matrix of one k-point.
template <typename S>
DenseMatrix<S> matrix_at(const DenseMatrixBatch<S>& batch, int kpoint) {
    return Kokkos::subview(batch, Kokkos::ALL, Kokkos::ALL, kpoint);
}

/// The vector of one k-point.
template <typename S>
Vector<S> vector_at(const VectorBatch<S>& batch, int kpoint) {
    return Kokkos::subview(batch, Kokkos::ALL, kpoint);
}

/// The first `count` columns of a matrix.
template <typename S>
DenseMatrix<S> leading_columns(const DenseMatrix<S>& matrix, int count) {
    return Kokkos::subview(matrix, Kokkos::ALL, Kokkos::make_pair(0, count));
}

/// A dense matrix read as a block of bands with rows and columns exchanged:
/// entry (row, column) of the matrix is entry (column, row) of the block. The
/// matrix must be contiguous, as whole matrices and their leading columns are;
/// any other is refused.
template <typename S>
BandBlock<S> transposed(const DenseMatrix<S>& matrix) {
    if (!matrix.span_is_contiguous()) {
        throw std::invalid_argument("transposed: the matrix is not contiguous");
    }
    return BandBlock<S>(matrix.data(), matrix.extent(1), matrix.extent(0));
}

// --- Arguments --------------------------------------------------------------

/// Marks a read-only argument whose scalar type is fixed by another argument of
/// the same call, so that callers can pass arrays without naming the type.
template <typename T>
using Input = std::type_identity_t<T>;

}  // namespace amped
