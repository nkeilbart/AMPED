// SPDX-License-Identifier: Apache-2.0
//
// NVIDIA backend of LinearAlgebra: cuBLAS for products, cuSOLVER for factorizations.
//
// Both libraries run on the same CUDA stream as Kokkos, so their work is ordered
// with the Kokkos kernels before and after it.
#include "amped/device/column_major.hpp"
#include "amped/device/linear_algebra.hpp"
#include "amped/device/linear_algebra_checks.hpp"

#include <cublas_v2.h>
#include <cusolverDn.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

namespace amped {

namespace {

using detail::leading_dimension;

void check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuBLAS failed in ") + operation + ", status " +
                                 std::to_string(status));
    }
}

void check(cusolverStatus_t status, const char* operation) {
    if (status != CUSOLVER_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("cuSOLVER failed in ") + operation + ", status " +
                                 std::to_string(status));
    }
}

template <Scalar S>
constexpr cudaDataType data_type() {
    if constexpr (std::same_as<S, float>) return CUDA_R_32F;
    if constexpr (std::same_as<S, double>) return CUDA_R_64F;
    if constexpr (std::same_as<S, Complex<float>>) return CUDA_C_32F;
    return CUDA_C_64F;
}

template <Scalar S>
constexpr cublasComputeType_t compute_type() {
    return std::same_as<RealOf<S>, float> ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_64F;
}

/// The conjugate transpose, which for real scalars is the plain transpose.
template <Scalar S>
constexpr cublasOperation_t adjoint() {
    return is_complex<S> ? CUBLAS_OP_C : CUBLAS_OP_T;
}

// cuBLAS has no type-generic triangular solve, so one overload per scalar type.
// Each computes b <- b * r^{-1} for an upper-triangular r.
cublasStatus_t solve_right_upper(cublasHandle_t blas, int rows, int columns, const float* r,
                                 int r_stride, float* b, int b_stride) {
    const float one = 1;
    return cublasStrsm(blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                       CUBLAS_DIAG_NON_UNIT, rows, columns, &one, r, r_stride, b, b_stride);
}

cublasStatus_t solve_right_upper(cublasHandle_t blas, int rows, int columns, const double* r,
                                 int r_stride, double* b, int b_stride) {
    const double one = 1;
    return cublasDtrsm(blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                       CUBLAS_DIAG_NON_UNIT, rows, columns, &one, r, r_stride, b, b_stride);
}

cublasStatus_t solve_right_upper(cublasHandle_t blas, int rows, int columns,
                                 const Complex<float>* r, int r_stride, Complex<float>* b,
                                 int b_stride) {
    const cuComplex one = {1, 0};
    return cublasCtrsm(blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                       CUBLAS_DIAG_NON_UNIT, rows, columns, &one,
                       reinterpret_cast<const cuComplex*>(r), r_stride,
                       reinterpret_cast<cuComplex*>(b), b_stride);
}

cublasStatus_t solve_right_upper(cublasHandle_t blas, int rows, int columns,
                                 const Complex<double>* r, int r_stride, Complex<double>* b,
                                 int b_stride) {
    const cuDoubleComplex one = {1, 0};
    return cublasZtrsm(blas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                       CUBLAS_DIAG_NON_UNIT, rows, columns, &one,
                       reinterpret_cast<const cuDoubleComplex*>(r), r_stride,
                       reinterpret_cast<cuDoubleComplex*>(b), b_stride);
}

}  // namespace

struct LinearAlgebra::Backend {
    Backend() = default;
    Backend(const Backend&) = delete;
    Backend& operator=(const Backend&) = delete;

    // The handles belong to the backend, so that they are released also when
    // the constructor of LinearAlgebra throws half way.
    ~Backend() {
        if (parameters != nullptr) cusolverDnDestroyParams(parameters);
        if (solver != nullptr) cusolverDnDestroy(solver);
        if (blas != nullptr) cublasDestroy(blas);
    }

    /// Largest matrix the scratch was sized for.
    std::size_t max_dimension = 0;

    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t solver = nullptr;
    cusolverDnParams_t parameters = nullptr;

    /// Scratch for cuSOLVER, sized once for the largest matrix.
    Kokkos::View<std::byte*, MemorySpace> device_scratch;
    std::vector<std::byte> host_scratch;

    /// cuSOLVER reports success or failure of a factorization through this.
    Kokkos::View<int*, MemorySpace> status{"amped::LinearAlgebra::status", 1};

    /// Throws if the last factorization reported a failure.
    void check_status(const char* operation) const {
        ExecutionSpace().fence();
        int value = 0;
        if (cudaMemcpy(&value, status.data(), sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
            throw std::runtime_error(std::string("CUDA could not read the status of ") + operation);
        }
        if (value != 0) {
            throw std::runtime_error(std::string("cuSOLVER ") + operation +
                                     " did not succeed, info " + std::to_string(value));
        }
    }

    /// Opens the libraries, on the stream that Kokkos uses.
    void open_libraries() {
        const cudaStream_t stream = ExecutionSpace().cuda_stream();
        check(cublasCreate(&blas), "cublasCreate");
        check(cublasSetStream(blas, stream), "cublasSetStream");
        check(cusolverDnCreate(&solver), "cusolverDnCreate");
        check(cusolverDnSetStream(solver, stream), "cusolverDnSetStream");
        check(cusolverDnCreateParams(&parameters), "cusolverDnCreateParams");
    }

    /// Allocates solver scratch for matrices up to n x n of every scalar type.
    void reserve_scratch(int n) {
        // The scratch queries need real arrays to point at, so make the largest
        // ones briefly. Complex double is the largest of the four scalar types.
        const DenseMatrix<Complex<double>> matrix(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "probe"), n, n);
        const Vector<double> eigenvalues(Kokkos::view_alloc(Kokkos::WithoutInitializing, "probe"),
                                         n);
        std::size_t device_bytes = 0;
        std::size_t host_bytes = 0;
        const auto raise_for = [&]<Scalar S>(S /*type*/) {
            raise_scratch_sizes<S>(n, matrix.data(), eigenvalues.data(), device_bytes, host_bytes);
        };
        raise_for(float());
        raise_for(double());
        raise_for(Complex<float>());
        raise_for(Complex<double>());

        device_scratch = Kokkos::View<std::byte*, MemorySpace>(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "amped::LinearAlgebra::scratch"),
            device_bytes);
        host_scratch.resize(host_bytes);
        max_dimension = static_cast<std::size_t>(n);
    }

    /// c = op(a) * b, with op(a) an m x k and b a k x n matrix.
    template <Scalar S>
    void multiply(cublasOperation_t op_a, int m, int n, int k, const S* a, int lda, const S* b,
                  int ldb, S* c, int ldc, const char* operation) const {
        const S one(1);
        const S zero(0);
        check(cublasGemmEx(blas, op_a, CUBLAS_OP_N, m, n, k, &one, a, data_type<S>(), lda, b,
                           data_type<S>(), ldb, &zero, c, data_type<S>(), ldc, compute_type<S>(),
                           CUBLAS_GEMM_DEFAULT),
              operation);
    }

    /// Raises `device` and `host` to the scratch that the Cholesky factorization
    /// and the eigensolver need for an n x n matrix of scalar type S.
    template <Scalar S>
    void raise_scratch_sizes(int n, const void* matrix, const void* eigenvalues,
                             std::size_t& device, std::size_t& host) const {
        std::size_t cholesky_device = 0;
        std::size_t cholesky_host = 0;
        std::size_t eigen_device = 0;
        std::size_t eigen_host = 0;
        check(cusolverDnXpotrf_bufferSize(solver, parameters, CUBLAS_FILL_MODE_UPPER, n,
                                          data_type<S>(), matrix, n, data_type<S>(),
                                          &cholesky_device, &cholesky_host),
              "Cholesky scratch query");
        check(cusolverDnXsyevd_bufferSize(solver, parameters, CUSOLVER_EIG_MODE_VECTOR,
                                          CUBLAS_FILL_MODE_UPPER, n, data_type<S>(), matrix, n,
                                          data_type<RealOf<S>>(), eigenvalues, data_type<S>(),
                                          &eigen_device, &eigen_host),
              "eigensolver scratch query");
        device = std::max({device, cholesky_device, eigen_device});
        host = std::max({host, cholesky_host, eigen_host});
    }
};

LinearAlgebra::LinearAlgebra(int max_dimension) : backend_(std::make_unique<Backend>()) {
    detail::require(max_dimension > 0, "LinearAlgebra: max_dimension must be positive");
    backend_->open_libraries();
    backend_->reserve_scratch(max_dimension);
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
    backend_->multiply<S>(adjoint<S>(), left_bands, right_bands, coefficients, left.data(),
                          leading_dimension(left), right.data(), leading_dimension(right),
                          overlap.data(), leading_dimension(overlap), "overlap");
}

template <Scalar S>
void LinearAlgebra::rotate(Input<BandBlock<const S>> bands, Input<DenseMatrix<const S>> rotation,
                           BandBlock<S> rotated) {
    detail::require_rotation_fits(bands, rotation, rotated);
    const int coefficients = static_cast<int>(bands.extent(1));
    const int bands_in = static_cast<int>(bands.extent(0));
    const int bands_out = static_cast<int>(rotated.extent(0));

    backend_->multiply<S>(CUBLAS_OP_N, coefficients, bands_out, bands_in, bands.data(),
                          leading_dimension(bands), rotation.data(), leading_dimension(rotation),
                          rotated.data(), leading_dimension(rotated), "rotate");
}

template <Scalar S>
void LinearAlgebra::cholesky(DenseMatrix<S> matrix) {
    detail::require_factorization_fits(matrix, backend_->max_dimension);
    const int n = static_cast<int>(matrix.extent(0));
    Backend& backend = *backend_;

    check(cusolverDnXpotrf(backend.solver, backend.parameters, CUBLAS_FILL_MODE_UPPER, n,
                           data_type<S>(), matrix.data(), leading_dimension(matrix), data_type<S>(),
                           backend.device_scratch.data(), backend.device_scratch.size(),
                           backend.host_scratch.data(), backend.host_scratch.size(),
                           backend.status.data()),
          "cholesky");
    backend.check_status("Cholesky factorization");
}

template <Scalar S>
void LinearAlgebra::solve_upper_triangular(Input<DenseMatrix<const S>> factor, BandBlock<S> bands) {
    detail::require_triangular_solve_fits(factor, bands);
    const int coefficients = static_cast<int>(bands.extent(1));
    const int band_count = static_cast<int>(bands.extent(0));

    check(solve_right_upper(backend_->blas, coefficients, band_count, factor.data(),
                            leading_dimension(factor), bands.data(), leading_dimension(bands)),
          "solve_upper_triangular");
}

template <Scalar S>
void LinearAlgebra::hermitian_eigensolve(DenseMatrix<S> matrix, Vector<RealOf<S>> eigenvalues) {
    detail::require_eigensolve_fits(matrix, eigenvalues, backend_->max_dimension);
    const int n = static_cast<int>(matrix.extent(0));
    Backend& backend = *backend_;

    check(cusolverDnXsyevd(backend.solver, backend.parameters, CUSOLVER_EIG_MODE_VECTOR,
                           CUBLAS_FILL_MODE_UPPER, n, data_type<S>(), matrix.data(),
                           leading_dimension(matrix), data_type<RealOf<S>>(), eigenvalues.data(),
                           data_type<S>(), backend.device_scratch.data(),
                           backend.device_scratch.size(), backend.host_scratch.data(),
                           backend.host_scratch.size(), backend.status.data()),
          "hermitian_eigensolve");
    backend.check_status("Hermitian eigensolver");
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
