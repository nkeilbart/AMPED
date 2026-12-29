// SPDX-License-Identifier: Apache-2.0
//
// CPU backend of LinearAlgebra: BLAS for products, LAPACK for factorizations.
//
// The libraries are called through their Fortran interface, which every BLAS and
// LAPACK implementation provides. ProductPrecision is ignored: CPUs have fast
// native double precision. Batches are handled one matrix at a time.
#include "amped/device/column_major.hpp"
#include "amped/device/linear_algebra.hpp"
#include "amped/device/linear_algebra_checks.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

// Fortran BLAS and LAPACK routines. The leading letter is the scalar type:
// s = float, d = double, c = complex float, z = complex double.
extern "C" {
#define AMPED_DECLARE_GEMM(name, S)                                                         \
    void name(const char* op_a, const char* op_b, const int* m, const int* n, const int* k, \
              const S* alpha, const S* a, const int* lda, const S* b, const int* ldb,       \
              const S* beta, S* c, const int* ldc);
AMPED_DECLARE_GEMM(sgemm_, float)
AMPED_DECLARE_GEMM(dgemm_, double)
AMPED_DECLARE_GEMM(cgemm_, amped::Complex<float>)
AMPED_DECLARE_GEMM(zgemm_, amped::Complex<double>)
#undef AMPED_DECLARE_GEMM

#define AMPED_DECLARE_TRSM(name, S)                                                               \
    void name(const char* side, const char* uplo, const char* op, const char* diag, const int* m, \
              const int* n, const S* alpha, const S* a, const int* lda, S* b, const int* ldb);
AMPED_DECLARE_TRSM(strsm_, float)
AMPED_DECLARE_TRSM(dtrsm_, double)
AMPED_DECLARE_TRSM(ctrsm_, amped::Complex<float>)
AMPED_DECLARE_TRSM(ztrsm_, amped::Complex<double>)
#undef AMPED_DECLARE_TRSM

#define AMPED_DECLARE_POTRF(name, S) \
    void name(const char* uplo, const int* n, S* a, const int* lda, int* info);
AMPED_DECLARE_POTRF(spotrf_, float)
AMPED_DECLARE_POTRF(dpotrf_, double)
AMPED_DECLARE_POTRF(cpotrf_, amped::Complex<float>)
AMPED_DECLARE_POTRF(zpotrf_, amped::Complex<double>)
#undef AMPED_DECLARE_POTRF

#define AMPED_DECLARE_TRTRI(name, S) \
    void name(const char* uplo, const char* diag, const int* n, S* a, const int* lda, int* info);
AMPED_DECLARE_TRTRI(strtri_, float)
AMPED_DECLARE_TRTRI(dtrtri_, double)
AMPED_DECLARE_TRTRI(ctrtri_, amped::Complex<float>)
AMPED_DECLARE_TRTRI(ztrtri_, amped::Complex<double>)
#undef AMPED_DECLARE_TRTRI

void ssyevd_(const char* jobz, const char* uplo, const int* n, float* a, const int* lda, float* w,
             float* work, const int* lwork, int* iwork, const int* liwork, int* info);
void dsyevd_(const char* jobz, const char* uplo, const int* n, double* a, const int* lda, double* w,
             double* work, const int* lwork, int* iwork, const int* liwork, int* info);
void cheevd_(const char* jobz, const char* uplo, const int* n, amped::Complex<float>* a,
             const int* lda, float* w, amped::Complex<float>* work, const int* lwork, float* rwork,
             const int* lrwork, int* iwork, const int* liwork, int* info);
void zheevd_(const char* jobz, const char* uplo, const int* n, amped::Complex<double>* a,
             const int* lda, double* w, amped::Complex<double>* work, const int* lwork,
             double* rwork, const int* lrwork, int* iwork, const int* liwork, int* info);
}

namespace amped {

namespace {

using detail::column_major;
using detail::ColumnMajor;
using detail::ProductShape;

/// What becomes of the numbers already in the result of a product.
enum class Keep {
    nothing,  ///< they are overwritten
    result,   ///< the product is added to them
};

void check_status(int info, const char* operation) {
    if (info != 0) {
        throw std::runtime_error(std::string("LAPACK ") + operation + " did not succeed, info " +
                                 std::to_string(info));
    }
}

/// c = op(a) * b + kept * c, where op is 'N' (none), 'T' (transpose) or
/// 'C' (conjugate transpose).
template <Scalar S>
void multiply_one(char op_a, const ProductShape& shape, const S* a, int lda, const S* b, int ldb,
                  S* c, int ldc, S kept) {
    const auto& [m, n, k, count] = shape;
    const char none = 'N';
    const S one(1);
    if constexpr (std::same_as<S, float>) {
        sgemm_(&op_a, &none, &m, &n, &k, &one, a, &lda, b, &ldb, &kept, c, &ldc);
    } else if constexpr (std::same_as<S, double>) {
        dgemm_(&op_a, &none, &m, &n, &k, &one, a, &lda, b, &ldb, &kept, c, &ldc);
    } else if constexpr (std::same_as<S, Complex<float>>) {
        cgemm_(&op_a, &none, &m, &n, &k, &one, a, &lda, b, &ldb, &kept, c, &ldc);
    } else {
        zgemm_(&op_a, &none, &m, &n, &k, &one, a, &lda, b, &ldb, &kept, c, &ldc);
    }
}

/// The operation that gives left^H * right: for real scalars the transpose.
template <Scalar S>
constexpr char adjoint = is_complex<S> ? 'C' : 'T';

/// b <- b * r^{-1} for an upper-triangular r.
template <Scalar S>
void solve_right_upper(int rows, int columns, const S* r, int r_stride, S* b, int b_stride) {
    const char right = 'R';
    const char upper = 'U';
    const char none = 'N';
    const char non_unit = 'N';
    const S one(1);
    if constexpr (std::same_as<S, float>) {
        strsm_(&right, &upper, &none, &non_unit, &rows, &columns, &one, r, &r_stride, b, &b_stride);
    } else if constexpr (std::same_as<S, double>) {
        dtrsm_(&right, &upper, &none, &non_unit, &rows, &columns, &one, r, &r_stride, b, &b_stride);
    } else if constexpr (std::same_as<S, Complex<float>>) {
        ctrsm_(&right, &upper, &none, &non_unit, &rows, &columns, &one, r, &r_stride, b, &b_stride);
    } else {
        ztrsm_(&right, &upper, &none, &non_unit, &rows, &columns, &one, r, &r_stride, b, &b_stride);
    }
}

template <Scalar S>
int factorize_upper(int n, S* a) {
    const char upper = 'U';
    int info = 0;
    if constexpr (std::same_as<S, float>) {
        spotrf_(&upper, &n, a, &n, &info);
    } else if constexpr (std::same_as<S, double>) {
        dpotrf_(&upper, &n, a, &n, &info);
    } else if constexpr (std::same_as<S, Complex<float>>) {
        cpotrf_(&upper, &n, a, &n, &info);
    } else {
        zpotrf_(&upper, &n, a, &n, &info);
    }
    return info;
}

/// Replaces an upper-triangular matrix by its inverse.
template <Scalar S>
int invert_upper(int n, S* a) {
    const char upper = 'U';
    const char non_unit = 'N';
    int info = 0;
    if constexpr (std::same_as<S, float>) {
        strtri_(&upper, &non_unit, &n, a, &n, &info);
    } else if constexpr (std::same_as<S, double>) {
        dtrtri_(&upper, &non_unit, &n, a, &n, &info);
    } else if constexpr (std::same_as<S, Complex<float>>) {
        ctrtri_(&upper, &non_unit, &n, a, &n, &info);
    } else {
        ztrtri_(&upper, &non_unit, &n, a, &n, &info);
    }
    return info;
}

}  // namespace

struct LinearAlgebra::Backend {
    /// Largest matrix the scratch was sized for, and most matrices in a batch.
    std::size_t max_dimension;
    std::size_t max_matrices;

    // LAPACK's divide-and-conquer eigensolver needs three scratch arrays. They are
    // sized for complex double, the largest case, and reused for the other types.
    // Sizes are the documented minimums for computing eigenvectors.
    std::vector<Complex<double>> work;
    std::vector<double> real_work;
    std::vector<int> integer_work;

    Backend(std::size_t n, std::size_t matrices)
        : max_dimension(n),
          max_matrices(matrices),
          work(1 + 6 * n + 2 * n * n),
          real_work(1 + 5 * n + 2 * n * n),
          integer_work(3 + 5 * n) {}

    /// c = op(a) * b, or c += op(a) * b, for every product of the shape.
    template <Scalar S>
    void multiply(char op_a, const ProductShape& shape, ColumnMajor<const S> a,
                  ColumnMajor<const S> b, ColumnMajor<S> c, Keep keep) const {
        const S kept(keep == Keep::result ? 1 : 0);
        for (int i = 0; i < shape.count; ++i) {
            multiply_one<S>(op_a, shape, a.matrix(i), a.leading_dimension, b.matrix(i),
                            b.leading_dimension, c.matrix(i), c.leading_dimension, kept);
        }
    }

    template <Scalar S>
    int eigensolve(int n, S* a, RealOf<S>* w) {
        const char vectors = 'V';
        const char upper = 'U';
        const int work_size = static_cast<int>(work.size());
        const int real_work_size = static_cast<int>(real_work.size());
        const int integer_work_size = static_cast<int>(integer_work.size());
        int info = 0;
        auto* scratch = reinterpret_cast<S*>(work.data());
        auto* real_scratch = reinterpret_cast<RealOf<S>*>(real_work.data());
        if constexpr (std::same_as<S, float>) {
            ssyevd_(&vectors, &upper, &n, a, &n, w, scratch, &work_size, integer_work.data(),
                    &integer_work_size, &info);
        } else if constexpr (std::same_as<S, double>) {
            dsyevd_(&vectors, &upper, &n, a, &n, w, scratch, &work_size, integer_work.data(),
                    &integer_work_size, &info);
        } else if constexpr (std::same_as<S, Complex<float>>) {
            cheevd_(&vectors, &upper, &n, a, &n, w, scratch, &work_size, real_scratch,
                    &real_work_size, integer_work.data(), &integer_work_size, &info);
        } else {
            zheevd_(&vectors, &upper, &n, a, &n, w, scratch, &work_size, real_scratch,
                    &real_work_size, integer_work.data(), &integer_work_size, &info);
        }
        return info;
    }
};

LinearAlgebra::LinearAlgebra(const LinearAlgebraShape& shape) {
    detail::require(shape.max_dimension > 0, "LinearAlgebra", "max_dimension must be positive");
    detail::require(shape.max_matrices > 0, "LinearAlgebra", "max_matrices must be positive");
    backend_ = std::make_unique<Backend>(static_cast<std::size_t>(shape.max_dimension),
                                         static_cast<std::size_t>(shape.max_matrices));
}

LinearAlgebra::~LinearAlgebra() = default;

bool LinearAlgebra::emulation_reserved() const {
    return false;
}

template <Scalar S>
void LinearAlgebra::overlap(Input<BandBlock<const S>> left, Input<BandBlock<const S>> right,
                            DenseMatrix<S> overlap, ProductPrecision /*precision*/) {
    detail::require_overlap_fits(left, right, overlap);
    backend_->multiply<S>(adjoint<S>, detail::overlap_shape(left, right), column_major(left),
                          column_major(right), column_major(overlap), Keep::nothing);
}

template <Scalar S>
void LinearAlgebra::overlap_each(Input<CoefficientBlock<const S>> left,
                                 Input<CoefficientBlock<const S>> right,
                                 DenseMatrixBatch<S> overlaps, ProductPrecision /*precision*/) {
    detail::require_overlaps_fit(left, right, overlaps);
    backend_->multiply<S>(adjoint<S>, detail::overlap_shape(left, right), column_major(left),
                          column_major(right), column_major(overlaps), Keep::nothing);
}

template <Scalar S>
void LinearAlgebra::rotate(Input<BandBlock<const S>> bands, Input<DenseMatrix<const S>> rotation,
                           BandBlock<S> rotated, ProductPrecision /*precision*/) {
    detail::require_rotation_fits("rotate", bands, rotation, rotated);
    backend_->multiply<S>('N', detail::rotation_shape(bands, rotated), column_major(bands),
                          column_major(rotation), column_major(rotated), Keep::nothing);
}

template <Scalar S>
void LinearAlgebra::rotate_each(Input<CoefficientBlock<const S>> bands,
                                Input<DenseMatrixBatch<const S>> rotations,
                                CoefficientBlock<S> rotated, ProductPrecision /*precision*/) {
    detail::require_rotations_fit("rotate_each", bands, rotations, rotated);
    backend_->multiply<S>('N', detail::rotation_shape(bands, rotated), column_major(bands),
                          column_major(rotations), column_major(rotated), Keep::nothing);
}

template <Scalar S>
void LinearAlgebra::rotate_add(Input<BandBlock<const S>> bands,
                               Input<DenseMatrix<const S>> rotation, BandBlock<S> result,
                               ProductPrecision /*precision*/) {
    detail::require_rotation_fits("rotate_add", bands, rotation, result);
    backend_->multiply<S>('N', detail::rotation_shape(bands, result), column_major(bands),
                          column_major(rotation), column_major(result), Keep::result);
}

template <Scalar S>
void LinearAlgebra::rotate_add_each(Input<CoefficientBlock<const S>> bands,
                                    Input<DenseMatrixBatch<const S>> rotations,
                                    CoefficientBlock<S> result, ProductPrecision /*precision*/) {
    detail::require_rotations_fit("rotate_add_each", bands, rotations, result);
    backend_->multiply<S>('N', detail::rotation_shape(bands, result), column_major(bands),
                          column_major(rotations), column_major(result), Keep::result);
}

template <Scalar S>
void LinearAlgebra::multiply_each(Input<DenseMatrixBatch<const S>> left,
                                  Input<DenseMatrixBatch<const S>> right,
                                  DenseMatrixBatch<S> product, int columns,
                                  ProductPrecision /*precision*/) {
    detail::require_products_fit(left, right, product, columns);
    backend_->multiply<S>('N', detail::product_shape(left, columns), column_major(left),
                          column_major(right), column_major(product), Keep::nothing);
}

template <Scalar S>
void LinearAlgebra::cholesky(DenseMatrix<S> matrix) {
    detail::require_square("cholesky", matrix, backend_->max_dimension);
    const int n = static_cast<int>(matrix.extent(0));
    check_status(factorize_upper<S>(n, matrix.data()), "Cholesky factorization");
}

template <Scalar S>
void LinearAlgebra::cholesky_each(DenseMatrixBatch<S> matrices) {
    detail::require_batch_fits("cholesky_each", matrices, backend_->max_matrices);
    const int count = static_cast<int>(matrices.extent(2));
    for (int k = 0; k < count; ++k) cholesky(matrix_at(matrices, k));
}

template <Scalar S>
void LinearAlgebra::solve_upper_triangular(Input<DenseMatrix<const S>> factor, BandBlock<S> bands) {
    detail::require_triangular_solve_fits(factor, bands);
    const int coefficients = static_cast<int>(bands.extent(1));
    const int band_count = static_cast<int>(bands.extent(0));
    solve_right_upper<S>(coefficients, band_count, factor.data(), band_count, bands.data(),
                         coefficients);
}

template <Scalar S>
void LinearAlgebra::invert_upper_triangular(DenseMatrix<S> factor) {
    detail::require_square("invert_upper_triangular", factor, backend_->max_dimension);
    const int n = static_cast<int>(factor.extent(0));
    check_status(invert_upper<S>(n, factor.data()), "triangular inverse");
    for (int column = 0; column < n; ++column) {
        for (int row = column + 1; row < n; ++row) factor(row, column) = S(0);
    }
}

template <Scalar S>
void LinearAlgebra::hermitian_eigensolve(DenseMatrix<S> matrix, Vector<RealOf<S>> eigenvalues) {
    detail::require_square("hermitian_eigensolve", matrix, backend_->max_dimension);
    detail::require_eigenvalues_fit("hermitian_eigensolve", matrix, eigenvalues);
    const int n = static_cast<int>(matrix.extent(0));
    check_status(backend_->eigensolve<S>(n, matrix.data(), eigenvalues.data()),
                 "Hermitian eigensolver");
}

template <Scalar S>
void LinearAlgebra::hermitian_eigensolve_each(DenseMatrixBatch<S> matrices,
                                              VectorBatch<RealOf<S>> eigenvalues) {
    detail::require_batch_fits("hermitian_eigensolve_each", matrices, backend_->max_matrices);
    detail::require_eigenvalues_fit("hermitian_eigensolve_each", matrices, eigenvalues);
    const int count = static_cast<int>(matrices.extent(2));
    for (int k = 0; k < count; ++k) {
        hermitian_eigensolve(matrix_at(matrices, k), vector_at(eigenvalues, k));
    }
}

// The interface is implemented for exactly these four scalar types.
#define AMPED_INSTANTIATE_LINEAR_ALGEBRA(S)                                                        \
    template void LinearAlgebra::overlap<S>(BandBlock<const S>, BandBlock<const S>,                \
                                            DenseMatrix<S>, ProductPrecision);                     \
    template void LinearAlgebra::rotate<S>(BandBlock<const S>, DenseMatrix<const S>, BandBlock<S>, \
                                           ProductPrecision);                                      \
    template void LinearAlgebra::rotate_add<S>(BandBlock<const S>, DenseMatrix<const S>,           \
                                               BandBlock<S>, ProductPrecision);                    \
    template void LinearAlgebra::overlap_each<S>(CoefficientBlock<const S>,                        \
                                                 CoefficientBlock<const S>, DenseMatrixBatch<S>,   \
                                                 ProductPrecision);                                \
    template void LinearAlgebra::rotate_each<S>(CoefficientBlock<const S>,                         \
                                                DenseMatrixBatch<const S>, CoefficientBlock<S>,    \
                                                ProductPrecision);                                 \
    template void LinearAlgebra::rotate_add_each<S>(CoefficientBlock<const S>,                     \
                                                    DenseMatrixBatch<const S>,                     \
                                                    CoefficientBlock<S>, ProductPrecision);        \
    template void LinearAlgebra::multiply_each<S>(DenseMatrixBatch<const S>,                       \
                                                  DenseMatrixBatch<const S>, DenseMatrixBatch<S>,  \
                                                  int, ProductPrecision);                          \
    template void LinearAlgebra::cholesky<S>(DenseMatrix<S>);                                      \
    template void LinearAlgebra::cholesky_each<S>(DenseMatrixBatch<S>);                            \
    template void LinearAlgebra::solve_upper_triangular<S>(DenseMatrix<const S>, BandBlock<S>);    \
    template void LinearAlgebra::invert_upper_triangular<S>(DenseMatrix<S>);                       \
    template void LinearAlgebra::hermitian_eigensolve<S>(DenseMatrix<S>, Vector<RealOf<S>>);       \
    template void LinearAlgebra::hermitian_eigensolve_each<S>(DenseMatrixBatch<S>,                 \
                                                              VectorBatch<RealOf<S>>);

AMPED_INSTANTIATE_LINEAR_ALGEBRA(float)
AMPED_INSTANTIATE_LINEAR_ALGEBRA(double)
AMPED_INSTANTIATE_LINEAR_ALGEBRA(Complex<float>)
AMPED_INSTANTIATE_LINEAR_ALGEBRA(Complex<double>)

#undef AMPED_INSTANTIATE_LINEAR_ALGEBRA

}  // namespace amped
