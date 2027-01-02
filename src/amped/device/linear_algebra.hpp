// SPDX-License-Identifier: Apache-2.0
//
// Dense linear algebra on blocks of bands.
//
// This is the one interface the rest of the code uses for matrix products,
// Cholesky factorization and Hermitian eigenproblems. Each backend implements it
// with its vendor library: cuBLAS and cuSOLVER on NVIDIA GPUs
// (linear_algebra_cuda.cpp), BLAS and LAPACK on CPUs (linear_algebra_host.cpp).
//
// All scratch memory is reserved when the object is built, so no call allocates an
// array. What a vendor library allocates for itself is out of our hands: cuBLAS does
// so for an emulated product if the memory reserved for it is too small.
#pragma once

#include "amped/device/types.hpp"

#include <cstddef>
#include <memory>

namespace amped {

/// How a double-precision matrix product is computed.
enum class ProductPrecision {
    /// The hardware's own arithmetic.
    native,
    /// Double precision emulated with fixed-point products wherever that is faster, on
    /// NVIDIA cards with slow double precision: up to ten times with several hundred bands.
    ///
    /// Each band has one scale in an overlap, and each coefficient has one across all bands
    /// in a rotation. The error is that of native products as long as the bands have similar
    /// norms. If their norms spread over a factor s, the smallest bands of a rotation lose
    /// about that factor in accuracy.
    ///
    /// Emulation needs memory that is reserved when the LinearAlgebra is built (see
    /// LinearAlgebraShape). Without it, for small products, in single precision and on
    /// other hardware, the product is native.
    emulated,
};

/// The device memory that is enough for cuBLAS to do one emulated product of a block of
/// `left` and a block of `right` bands or projectors, with `coefficients` each. Measured with
/// cuBLAS 13.4 for 35 pairs of sizes from 64 x 64 to 4096 x 1024: never too little, close for
/// large complex products, and up to 2.5 times too much for real ones.
constexpr double emulated_product_bytes(int left, int right, double coefficients) {
    const auto rounded_up = [](int size) { return (size + 511) / 512 * 512; };
    const double rows = rounded_up(left);
    const double columns = rounded_up(right);
    return 34 * (coefficients * (rows + columns) + rows * columns);
}

/// The memory to reserve for emulated products of up to `left` x `right` bands or
/// projectors: enough to take 4096 coefficients at a time, which costs little speed.
constexpr std::size_t emulation_workspace_for(int left, int right) {
    return static_cast<std::size_t>(emulated_product_bytes(left, right, 4096));
}

/// Where LinearAlgebra::apply_inverse_each puts the inverse of an upper-triangular R.
enum class InverseSide {
    left,          ///< M <- R^{-1} M
    left_adjoint,  ///< M <- R^{-H} M
    right,         ///< M <- M R^{-1}
};

/// The sizes that determine how much scratch the linear algebra reserves.
struct LinearAlgebraShape {
    /// Largest matrix dimension, usually the number of bands.
    int max_dimension = 1;

    /// Most matrices handled by one call of the `_each` routines, usually the
    /// number of k-points in a batch.
    int max_matrices = 1;

    /// Device memory to reserve for emulated double-precision products, in bytes: see
    /// emulation_workspace_for. Zero turns emulation off. The products are cut into pieces
    /// that fit. Those that do not fit even so are native.
    std::size_t emulation_workspace_bytes = 0;
};

class LinearAlgebra {
public:
    /// Reserves solver scratch for the given sizes. Larger matrices and batches
    /// are refused.
    explicit LinearAlgebra(const LinearAlgebraShape& shape);

    /// Reserves solver scratch for single matrices up to max_dimension x
    /// max_dimension, without emulation.
    explicit LinearAlgebra(int max_dimension)
        : LinearAlgebra(LinearAlgebraShape{.max_dimension = max_dimension}) {}

    ~LinearAlgebra();

    LinearAlgebra(const LinearAlgebra&) = delete;
    LinearAlgebra& operator=(const LinearAlgebra&) = delete;

    /// The largest matrix dimension that scratch was reserved for.
    [[nodiscard]] int max_dimension() const;

    /// Whether products can be emulated: memory was reserved, and the hardware gains by it.
    [[nodiscard]] bool can_emulate() const;

    /// overlap(i, j) = sum_g conj(left(i, g)) * right(j, g)
    template <Scalar S>
    void overlap(Input<BandBlock<const S>> left, Input<BandBlock<const S>> right,
                 DenseMatrix<S> overlap, ProductPrecision precision = ProductPrecision::native);

    /// rotated(j, g) = sum_i bands(i, g) * rotation(i, j)
    ///
    /// Forms linear combinations of bands. `rotated` must not alias `bands`.
    template <Scalar S>
    void rotate(Input<BandBlock<const S>> bands, Input<DenseMatrix<const S>> rotation,
                BandBlock<S> rotated, ProductPrecision precision = ProductPrecision::native);

    /// result(j, g) += sum_i bands(i, g) * rotation(i, j)
    ///
    /// As rotate, but added to what `result` already holds. The nonlocal
    /// potential uses it to add combinations of projectors to H psi.
    template <Scalar S>
    void rotate_add(Input<BandBlock<const S>> bands, Input<DenseMatrix<const S>> rotation,
                    BandBlock<S> result, ProductPrecision precision = ProductPrecision::native);

    // Products for every k-point in one call. With many k-points and few plane
    // waves, as in a small cell, a product takes far less time than starting it
    // on a GPU, and one call per k-point would be nearly all waiting.
    //
    // Small matrices are indexed (row, column, k-point). They may have more
    // columns than there are bands; only the leading ones are read or written.
    // Emulated products are done one k-point at a time: emulation is for large
    // matrices.

    /// overlaps(i, j, k) = sum_g conj(left(k, i, g)) * right(k, j, g)
    template <Scalar S>
    void overlap_each(Input<CoefficientBlock<const S>> left, Input<CoefficientBlock<const S>> right,
                      DenseMatrixBatch<S> overlaps,
                      ProductPrecision precision = ProductPrecision::native);

    /// rotated(k, j, g) = sum_i bands(k, i, g) * rotations(i, j, k). `rotated`
    /// must not alias `bands`.
    template <Scalar S>
    void rotate_each(Input<CoefficientBlock<const S>> bands,
                     Input<DenseMatrixBatch<const S>> rotations, CoefficientBlock<S> rotated,
                     ProductPrecision precision = ProductPrecision::native);

    /// result(k, j, g) += sum_i bands(k, i, g) * rotations(i, j, k). `result`
    /// must not alias `bands`.
    template <Scalar S>
    void rotate_add_each(Input<CoefficientBlock<const S>> bands,
                         Input<DenseMatrixBatch<const S>> rotations, CoefficientBlock<S> result,
                         ProductPrecision precision = ProductPrecision::native);

    /// product(i, j, k) = sum_l left(i, l, k) * right(l, j, k) for the first
    /// `columns` columns j: a product of small matrices at every k-point.
    template <Scalar S>
    void multiply_each(Input<DenseMatrixBatch<const S>> left,
                       Input<DenseMatrixBatch<const S>> right, DenseMatrixBatch<S> product,
                       int columns, ProductPrecision precision = ProductPrecision::native);

    /// Replaces the upper triangle of a Hermitian positive-definite matrix by its
    /// Cholesky factor R, where matrix = R^H R. The lower triangle is not touched.
    /// Throws if the matrix is not positive definite.
    template <Scalar S>
    void cholesky(DenseMatrix<S> matrix);

    /// As cholesky, for every matrix of a batch in one call.
    template <Scalar S>
    void cholesky_each(DenseMatrixBatch<S> matrices);

    /// bands <- bands * R^{-1}, with R upper triangular.
    ///
    /// With R = cholesky(overlap(bands, bands)), this orthonormalizes the bands.
    template <Scalar S>
    void solve_upper_triangular(Input<DenseMatrix<const S>> factor, BandBlock<S> bands);

    /// Multiplies the first `columns` columns of every matrix M of a batch by the inverse of
    /// the upper-triangular R of the same k-point, on the side that `side` names. Of R only the
    /// upper triangle is read. One call for all k-points: with many small matrices it
    /// is a thousand times faster than inverting them one by one.
    template <Scalar S>
    void apply_inverse_each(Input<DenseMatrixBatch<const S>> factors, InverseSide side,
                            DenseMatrixBatch<S> matrices, int columns);

    /// Replaces an upper-triangular matrix R by its inverse, and sets the part
    /// below the diagonal to zero.
    ///
    /// rotate(bands, R^{-1}, result) then gives the same bands as
    /// solve_upper_triangular, as a matrix product. That is the faster way in
    /// double precision with many bands, because the product can be emulated
    /// and the triangular solve cannot. In single precision the solve is faster.
    template <Scalar S>
    void invert_upper_triangular(DenseMatrix<S> factor);

    /// Solves matrix * v = lambda * v for a Hermitian matrix.
    ///
    /// On return the columns of `matrix` are the orthonormal eigenvectors and
    /// `eigenvalues` holds the eigenvalues in ascending order. Only the upper
    /// triangle of the input is read.
    template <Scalar S>
    void hermitian_eigensolve(DenseMatrix<S> matrix, Vector<RealOf<S>> eigenvalues);

    /// As hermitian_eigensolve, for every matrix of a batch in one call.
    ///
    /// With one small matrix per k-point this is many times faster on a GPU
    /// than one call per matrix.
    template <Scalar S>
    void hermitian_eigensolve_each(DenseMatrixBatch<S> matrices,
                                   VectorBatch<RealOf<S>> eigenvalues);

private:
    struct Backend;
    std::unique_ptr<Backend> backend_;
};

}  // namespace amped
