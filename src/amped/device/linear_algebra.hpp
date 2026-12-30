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
    /// Double precision emulated with fixed-point products, where the backend
    /// offers it (NVIDIA only). Several times faster than native double on
    /// consumer GPUs once there are a few hundred bands.
    ///
    /// Emulation needs gigabytes of temporary device memory. It is used only if
    /// that memory was reserved when the LinearAlgebra was built (see
    /// LinearAlgebraShape); otherwise, in single precision and on other
    /// backends, the product is native.
    emulated,
};

/// The sizes that determine how much scratch the linear algebra reserves.
struct LinearAlgebraShape {
    /// Largest matrix dimension, usually the number of bands.
    int max_dimension = 1;

    /// Most matrices handled by one call of the `_each` routines, usually the
    /// number of k-points in a batch.
    int max_matrices = 1;

    /// Device memory to reserve for emulated double-precision products, in
    /// bytes. Zero turns emulation off.
    ///
    /// On an RTX 5080, products of 512 to 1024 bands took 3.9 to 4.6 GB
    /// (benchmarks/emulation_memory_cuda.cpp). A reservation that is too small is
    /// not an error: the vendor library then allocates what it needs itself,
    /// which is slower, and if that fails the product is redone natively.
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

    /// Whether memory for emulated products was reserved. Without it they are native;
    /// with it, the vendor library decides for each product, and computes small ones
    /// natively.
    [[nodiscard]] bool emulation_reserved() const;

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
