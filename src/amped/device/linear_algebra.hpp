// SPDX-License-Identifier: Apache-2.0
//
// Dense linear algebra on blocks of bands.
//
// This is the one interface the rest of the code uses for matrix products,
// Cholesky factorization and Hermitian eigenproblems. Each backend implements it
// with its vendor library: cuBLAS and cuSOLVER on NVIDIA GPUs
// (linear_algebra_cuda.cpp), BLAS and LAPACK on CPUs (linear_algebra_host.cpp).
//
// All scratch memory is reserved when the object is built, so no call allocates.
#pragma once

#include "amped/device/types.hpp"

#include <memory>

namespace amped {

class LinearAlgebra {
public:
    /// Reserves solver scratch for matrices up to max_dimension x max_dimension.
    /// Larger matrices are refused.
    explicit LinearAlgebra(int max_dimension);
    ~LinearAlgebra();

    LinearAlgebra(const LinearAlgebra&) = delete;
    LinearAlgebra& operator=(const LinearAlgebra&) = delete;

    /// overlap(i, j) = sum_g conj(left(i, g)) * right(j, g)
    template <Scalar S>
    void overlap(Input<BandBlock<const S>> left, Input<BandBlock<const S>> right,
                 DenseMatrix<S> overlap);

    /// rotated(j, g) = sum_i bands(i, g) * rotation(i, j)
    ///
    /// Forms linear combinations of bands. `rotated` must not alias `bands`.
    template <Scalar S>
    void rotate(Input<BandBlock<const S>> bands, Input<DenseMatrix<const S>> rotation,
                BandBlock<S> rotated);

    /// Replaces the upper triangle of a Hermitian positive-definite matrix by its
    /// Cholesky factor R, where matrix = R^H R. The lower triangle is not touched.
    /// Throws if the matrix is not positive definite.
    template <Scalar S>
    void cholesky(DenseMatrix<S> matrix);

    /// bands <- bands * R^{-1}, with R upper triangular.
    ///
    /// With R = cholesky(overlap(bands, bands)), this orthonormalizes the bands.
    template <Scalar S>
    void solve_upper_triangular(Input<DenseMatrix<const S>> factor, BandBlock<S> bands);

    /// Solves matrix * v = lambda * v for a Hermitian matrix.
    ///
    /// On return the columns of `matrix` are the orthonormal eigenvectors and
    /// `eigenvalues` holds the eigenvalues in ascending order. Only the upper
    /// triangle of the input is read.
    template <Scalar S>
    void hermitian_eigensolve(DenseMatrix<S> matrix, Vector<RealOf<S>> eigenvalues);

private:
    struct Backend;
    std::unique_ptr<Backend> backend_;
};

}  // namespace amped
