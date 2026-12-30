// SPDX-License-Identifier: Apache-2.0
//
// CPU backend of LinearAlgebra: BLAS for products, LAPACK for factorizations.
//
// The libraries are called through their Fortran interface, which every BLAS and
// LAPACK implementation provides.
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

using detail::leading_dimension;

void check_status(int info, const char* operation) {
    if (info != 0) {
        throw std::runtime_error(std::string("LAPACK ") + operation + " did not succeed, info " +
                                 std::to_string(info));
    }
}

/// c = op(a) * b, where op is 'N' (none), 'T' (transpose) or 'C' (conjugate transpose).
template <Scalar S>
void multiply(char op_a, int m, int n, int k, const S* a, int lda, const S* b, int ldb, S* c,
              int ldc) {
    const char none = 'N';
    const S one(1);
    const S zero(0);
    if constexpr (std::same_as<S, float>) {
        sgemm_(&op_a, &none, &m, &n, &k, &one, a, &lda, b, &ldb, &zero, c, &ldc);
    } else if constexpr (std::same_as<S, double>) {
        dgemm_(&op_a, &none, &m, &n, &k, &one, a, &lda, b, &ldb, &zero, c, &ldc);
    } else if constexpr (std::same_as<S, Complex<float>>) {
        cgemm_(&op_a, &none, &m, &n, &k, &one, a, &lda, b, &ldb, &zero, c, &ldc);
    } else {
        zgemm_(&op_a, &none, &m, &n, &k, &one, a, &lda, b, &ldb, &zero, c, &ldc);
    }
}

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
int factorize_upper(int n, S* a, int lda) {
    const char upper = 'U';
    int info = 0;
    if constexpr (std::same_as<S, float>) {
        spotrf_(&upper, &n, a, &lda, &info);
    } else if constexpr (std::same_as<S, double>) {
        dpotrf_(&upper, &n, a, &lda, &info);
    } else if constexpr (std::same_as<S, Complex<float>>) {
        cpotrf_(&upper, &n, a, &lda, &info);
    } else {
        zpotrf_(&upper, &n, a, &lda, &info);
    }
    return info;
}

}  // namespace

struct LinearAlgebra::Backend {
    /// Largest matrix the scratch was sized for.
    std::size_t max_dimension;

    // LAPACK's divide-and-conquer eigensolver needs three scratch arrays. They are
    // sized for complex double, the largest case, and reused for the other types.
    // Sizes are the documented minimums for computing eigenvectors.
    std::vector<Complex<double>> work;
    std::vector<double> real_work;
    std::vector<int> integer_work;

    explicit Backend(std::size_t n)
        : max_dimension(n),
          work(1 + 6 * n + 2 * n * n),
          real_work(1 + 5 * n + 2 * n * n),
          integer_work(3 + 5 * n) {}

    template <Scalar S>
    int eigensolve(int n, S* a, int lda, RealOf<S>* w) {
        const char vectors = 'V';
        const char upper = 'U';
        const int work_size = static_cast<int>(work.size());
        const int real_work_size = static_cast<int>(real_work.size());
        const int integer_work_size = static_cast<int>(integer_work.size());
        int info = 0;
        auto* scratch = reinterpret_cast<S*>(work.data());
        auto* real_scratch = reinterpret_cast<RealOf<S>*>(real_work.data());
        if constexpr (std::same_as<S, float>) {
            ssyevd_(&vectors, &upper, &n, a, &lda, w, scratch, &work_size, integer_work.data(),
                    &integer_work_size, &info);
        } else if constexpr (std::same_as<S, double>) {
            dsyevd_(&vectors, &upper, &n, a, &lda, w, scratch, &work_size, integer_work.data(),
                    &integer_work_size, &info);
        } else if constexpr (std::same_as<S, Complex<float>>) {
            cheevd_(&vectors, &upper, &n, a, &lda, w, scratch, &work_size, real_scratch,
                    &real_work_size, integer_work.data(), &integer_work_size, &info);
        } else {
            zheevd_(&vectors, &upper, &n, a, &lda, w, scratch, &work_size, real_scratch,
                    &real_work_size, integer_work.data(), &integer_work_size, &info);
        }
        return info;
    }
};

LinearAlgebra::LinearAlgebra(int max_dimension) {
    detail::require(max_dimension > 0, "LinearAlgebra: max_dimension must be positive");
    // The eigensolver takes the size of its scratch, 1 + 6 n + 2 n^2, as an int.
    detail::require(max_dimension <= 32766,
                    "LinearAlgebra: max_dimension is too large for LAPACK's eigensolver");
    backend_ = std::make_unique<Backend>(static_cast<std::size_t>(max_dimension));
}

LinearAlgebra::~LinearAlgebra() = default;

template <Scalar S>
void LinearAlgebra::overlap(Input<BandBlock<const S>> left, Input<BandBlock<const S>> right,
                            DenseMatrix<S> overlap) {
    detail::require_overlap_fits(left, right, overlap);
    const int coefficients = static_cast<int>(left.extent(1));
    const int left_bands = static_cast<int>(left.extent(0));
    const int right_bands = static_cast<int>(right.extent(0));

    // A band block is, in column-major terms, a (coefficients x bands) matrix
    // with one band per column, so the overlap is left^H * right.
    const char adjoint = is_complex<S> ? 'C' : 'T';
    multiply<S>(adjoint, left_bands, right_bands, coefficients, left.data(),
                leading_dimension(left), right.data(), leading_dimension(right), overlap.data(),
                leading_dimension(overlap));
}

template <Scalar S>
void LinearAlgebra::rotate(Input<BandBlock<const S>> bands, Input<DenseMatrix<const S>> rotation,
                           BandBlock<S> rotated) {
    detail::require_rotation_fits(bands, rotation, rotated);
    const int coefficients = static_cast<int>(bands.extent(1));
    const int bands_in = static_cast<int>(bands.extent(0));
    const int bands_out = static_cast<int>(rotated.extent(0));

    multiply<S>('N', coefficients, bands_out, bands_in, bands.data(), leading_dimension(bands),
                rotation.data(), leading_dimension(rotation), rotated.data(),
                leading_dimension(rotated));
}

template <Scalar S>
void LinearAlgebra::cholesky(DenseMatrix<S> matrix) {
    detail::require_factorization_fits(matrix, backend_->max_dimension);
    const int n = static_cast<int>(matrix.extent(0));
    check_status(factorize_upper<S>(n, matrix.data(), leading_dimension(matrix)),
                 "Cholesky factorization");
}

template <Scalar S>
void LinearAlgebra::solve_upper_triangular(Input<DenseMatrix<const S>> factor, BandBlock<S> bands) {
    detail::require_triangular_solve_fits(factor, bands);
    const int coefficients = static_cast<int>(bands.extent(1));
    const int band_count = static_cast<int>(bands.extent(0));
    solve_right_upper<S>(coefficients, band_count, factor.data(), leading_dimension(factor),
                         bands.data(), leading_dimension(bands));
}

template <Scalar S>
void LinearAlgebra::hermitian_eigensolve(DenseMatrix<S> matrix, Vector<RealOf<S>> eigenvalues) {
    detail::require_eigensolve_fits(matrix, eigenvalues, backend_->max_dimension);
    const int n = static_cast<int>(matrix.extent(0));
    check_status(
        backend_->eigensolve<S>(n, matrix.data(), leading_dimension(matrix), eigenvalues.data()),
        "Hermitian eigensolver");
}

// The interface is implemented for exactly these four scalar types.
#define AMPED_INSTANTIATE_LINEAR_ALGEBRA(S)                                                     \
    template void LinearAlgebra::overlap<S>(BandBlock<const S>, BandBlock<const S>,             \
                                            DenseMatrix<S>);                                    \
    template void LinearAlgebra::rotate<S>(BandBlock<const S>, DenseMatrix<const S>,            \
                                           BandBlock<S>);                                       \
    template void LinearAlgebra::cholesky<S>(DenseMatrix<S>);                                   \
    template void LinearAlgebra::solve_upper_triangular<S>(DenseMatrix<const S>, BandBlock<S>); \
    template void LinearAlgebra::hermitian_eigensolve<S>(DenseMatrix<S>, Vector<RealOf<S>>);

AMPED_INSTANTIATE_LINEAR_ALGEBRA(float)
AMPED_INSTANTIATE_LINEAR_ALGEBRA(double)
AMPED_INSTANTIATE_LINEAR_ALGEBRA(Complex<float>)
AMPED_INSTANTIATE_LINEAR_ALGEBRA(Complex<double>)

#undef AMPED_INSTANTIATE_LINEAR_ALGEBRA

}  // namespace amped
