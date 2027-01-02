// SPDX-License-Identifier: Apache-2.0
//
// NVIDIA backend of LinearAlgebra: cuBLAS for products, cuSOLVER for factorizations.
//
// Both libraries run on the same CUDA stream as Kokkos, so their work is ordered
// with the Kokkos kernels before and after it.
#include "amped/device/column_major.hpp"
#include "amped/device/linear_algebra.hpp"
#include "amped/device/linear_algebra_checks.hpp"
#include "amped/device/parallel.hpp"

#include <cublas_v2.h>
#include <cusolverDn.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace amped {

namespace {

using detail::column_major;
using detail::ColumnMajor;
using detail::Keep;
using detail::leading_dimension;
using detail::ProductShape;

using Bytes = Kokkos::View<std::byte*, MemorySpace>;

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
constexpr cublasComputeType_t native_compute_type() {
    return std::same_as<RealOf<S>, float> ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_64F;
}

/// Bits of the fixed-point numbers of an emulated product. With 55 bits, products of real
/// projectors and bands differed from native ones by 2e-15 of the largest element, as much
/// as rounding. By default cuBLAS chooses the number for each product, which took 1.7 times
/// as long.
constexpr int emulation_bits = 55;

/// A product of two blocks of bands or projectors, or of one block and a small matrix.
struct BlockSizes {
    int coefficients;
    int left;   ///< bands in the block on the left
    int right;  ///< bands in the block on the right, or in the result
};

BlockSizes block_sizes(cublasOperation_t op_a, const ProductShape& shape) {
    const bool is_overlap = op_a != CUBLAS_OP_N;
    // An overlap sums over the coefficients, a rotation has a row for each.
    return is_overlap ? BlockSizes{shape.inner, shape.rows, shape.columns}
                      : BlockSizes{shape.rows, shape.inner, shape.columns};
}

/// How many coefficients of an emulated product to do at a time in `workspace_bytes` of
/// memory. Zero if the product is better done natively: emulation converts every element
/// first, so it pays when each is used often enough. The limits were measured on an
/// RTX 5080 (docs/performance.md).
int coefficients_per_piece(std::size_t workspace_bytes, const BlockSizes& sizes) {
    const double left = sizes.left;
    const double right = sizes.right;
    if (sizes.coefficients < 2000 || left * right < 40 * (left + right)) return 0;

    const double fixed = emulated_product_bytes(sizes.left, sizes.right, 0);
    const double each = emulated_product_bytes(sizes.left, sizes.right, 1) - fixed;
    const double fitting = (static_cast<double>(workspace_bytes) - fixed) / each;
    constexpr double smallest_piece = 512;
    if (fitting < smallest_piece) return 0;
    return static_cast<int>(std::min<double>(fitting, sizes.coefficients));
}

/// Whether double precision is so much slower than single on this card that emulating it
/// can pay: 64 times on consumer cards, 2 on those made for computing.
bool double_precision_is_slow() {
    int device = 0;
    int ratio = 0;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio, device) !=
            cudaSuccess) {
        return false;
    }
    return ratio >= 16;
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

cublasSideMode_t side_of(InverseSide side) {
    return side == InverseSide::right ? CUBLAS_SIDE_RIGHT : CUBLAS_SIDE_LEFT;
}

/// The adjoint of a real matrix is its transpose: cuBLAS takes CUBLAS_OP_C for both.
cublasOperation_t operation_of(InverseSide side) {
    return side == InverseSide::left_adjoint ? CUBLAS_OP_C : CUBLAS_OP_N;
}

// The same for `count` pairs of matrices, given as arrays of pointers to them. Each multiplies
// every b by the inverse of its r, on the side that `side` names.
cublasStatus_t solve_each(cublasHandle_t blas, InverseSide side, int rows, int columns,
                          const float* const* r, int r_stride, float* const* b, int b_stride,
                          int count) {
    const float one = 1;
    return cublasStrsmBatched(blas, side_of(side), CUBLAS_FILL_MODE_UPPER, operation_of(side),
                              CUBLAS_DIAG_NON_UNIT, rows, columns, &one, r, r_stride, b, b_stride,
                              count);
}

cublasStatus_t solve_each(cublasHandle_t blas, InverseSide side, int rows, int columns,
                          const double* const* r, int r_stride, double* const* b, int b_stride,
                          int count) {
    const double one = 1;
    return cublasDtrsmBatched(blas, side_of(side), CUBLAS_FILL_MODE_UPPER, operation_of(side),
                              CUBLAS_DIAG_NON_UNIT, rows, columns, &one, r, r_stride, b, b_stride,
                              count);
}

cublasStatus_t solve_each(cublasHandle_t blas, InverseSide side, int rows, int columns,
                          const Complex<float>* const* r, int r_stride, Complex<float>* const* b,
                          int b_stride, int count) {
    const cuComplex one = {1, 0};
    return cublasCtrsmBatched(blas, side_of(side), CUBLAS_FILL_MODE_UPPER, operation_of(side),
                              CUBLAS_DIAG_NON_UNIT, rows, columns, &one,
                              reinterpret_cast<const cuComplex* const*>(r), r_stride,
                              reinterpret_cast<cuComplex* const*>(b), b_stride, count);
}

cublasStatus_t solve_each(cublasHandle_t blas, InverseSide side, int rows, int columns,
                          const Complex<double>* const* r, int r_stride, Complex<double>* const* b,
                          int b_stride, int count) {
    const cuDoubleComplex one = {1, 0};
    return cublasZtrsmBatched(blas, side_of(side), CUBLAS_FILL_MODE_UPPER, operation_of(side),
                              CUBLAS_DIAG_NON_UNIT, rows, columns, &one,
                              reinterpret_cast<const cuDoubleComplex* const*>(r), r_stride,
                              reinterpret_cast<cuDoubleComplex* const*>(b), b_stride, count);
}

// Nor has cuSOLVER a type-generic batched Cholesky factorization. Each of these
// factorizes `count` n x n matrices, given as an array of pointers to them.
cusolverStatus_t factorize_each(cusolverDnHandle_t solver, int n, float** matrices, int lda,
                                int* status, int count) {
    return cusolverDnSpotrfBatched(solver, CUBLAS_FILL_MODE_UPPER, n, matrices, lda, status, count);
}

cusolverStatus_t factorize_each(cusolverDnHandle_t solver, int n, double** matrices, int lda,
                                int* status, int count) {
    return cusolverDnDpotrfBatched(solver, CUBLAS_FILL_MODE_UPPER, n, matrices, lda, status, count);
}

cusolverStatus_t factorize_each(cusolverDnHandle_t solver, int n, Complex<float>** matrices,
                                int lda, int* status, int count) {
    return cusolverDnCpotrfBatched(solver, CUBLAS_FILL_MODE_UPPER, n,
                                   reinterpret_cast<cuComplex**>(matrices), lda, status, count);
}

cusolverStatus_t factorize_each(cusolverDnHandle_t solver, int n, Complex<double>** matrices,
                                int lda, int* status, int count) {
    return cusolverDnZpotrfBatched(solver, CUBLAS_FILL_MODE_UPPER, n,
                                   reinterpret_cast<cuDoubleComplex**>(matrices), lda, status,
                                   count);
}

// The kernels below are free functions because CUDA does not allow a device
// kernel to be written inside a private nested class such as the Backend.

/// The largest absolute value among the first `count` status entries.
int worst_status(const Vector<int>& status, int count) {
    return max_over<int>(
        "amped::LinearAlgebra::worst_status", extents(count),
        AMPED_KERNEL(int matrix, int& largest) {
            largest = Kokkos::max(largest, Kokkos::abs(status(matrix)));
        });
}

/// Writes the address at which each matrix of the batch starts.
template <typename S>
void fill_matrix_pointers(const Vector<std::uintptr_t>& pointers, const ColumnMajor<S>& matrices,
                          int count) {
    for_each(
        "amped::LinearAlgebra::fill_matrix_pointers", extents(count), AMPED_KERNEL(int index) {
            const S* const start = matrices.first + index * matrices.matrix_distance;
            pointers(index) = reinterpret_cast<std::uintptr_t>(start);
        });
}

/// Sets the entries below the diagonal to zero.
template <Scalar S>
void clear_lower_triangle(const DenseMatrix<S>& matrix) {
    for_each(
        "amped::LinearAlgebra::clear_lower_triangle", extents(matrix.extent(0), matrix.extent(1)),
        AMPED_KERNEL(int row, int column) {
            if (row > column) matrix(row, column) = S(0);
        });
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

    /// Largest matrix and batch the scratch was sized for.
    std::size_t max_dimension = 0;
    std::size_t max_matrices = 0;

    cublasHandle_t blas = nullptr;
    cusolverDnHandle_t solver = nullptr;
    cusolverDnParams_t parameters = nullptr;

    /// Scratch for cuSOLVER, sized once for the largest matrix and batch.
    Bytes device_scratch;
    std::vector<std::byte> host_scratch;

    /// cuSOLVER reports success or failure of each factorization through this,
    /// one entry per matrix of a batch.
    Vector<int> status;

    /// Where each matrix of a batch starts, for the routines that want pointers.
    Vector<std::uintptr_t> matrix_pointers;
    Vector<std::uintptr_t> factor_pointers;

    /// Memory handed to cuBLAS for emulated products. Empty turns emulation off.
    Bytes emulation_workspace;

    void open_libraries();
    void reserve_solver_scratch(int n, int count);
    void reserve_emulation_workspace(std::size_t bytes);

    template <Scalar S>
    void raise_scratch_sizes(int n, int count, void* matrix, const void* eigenvalues,
                             std::size_t& device, std::size_t& host) const;

    /// Throws if any of the last `count` factorizations reported a failure.
    void check_status(int count, const char* operation) const {
        const int worst = worst_status(status, count);
        if (worst != 0) {
            throw std::runtime_error(std::string("cuSOLVER ") + operation +
                                     " did not succeed, info " + std::to_string(worst));
        }
    }

    /// c = op(a) * b, or c += op(a) * b, for every product of the shape.
    template <Scalar S>
    void multiply(cublasOperation_t op_a, const ProductShape& shape, ColumnMajor<const S> a,
                  ColumnMajor<const S> b, ColumnMajor<S> c, Keep keep, ProductPrecision precision);

    /// The same for product number `index` alone, emulated, `piece` coefficients at a time.
    template <Scalar S>
    void multiply_emulated(cublasOperation_t op_a, const ProductShape& shape,
                           ColumnMajor<const S> a, ColumnMajor<const S> b, ColumnMajor<S> c, S kept,
                           int index, int piece);
};

/// Opens cuBLAS and cuSOLVER on the stream that Kokkos uses.
void LinearAlgebra::Backend::open_libraries() {
    const cudaStream_t stream = ExecutionSpace().cuda_stream();
    check(cublasCreate(&blas), "cublasCreate");
    check(cublasSetStream(blas, stream), "cublasSetStream");
    check(cusolverDnCreate(&solver), "cusolverDnCreate");
    check(cusolverDnSetStream(solver, stream), "cusolverDnSetStream");
    check(cusolverDnCreateParams(&parameters), "cusolverDnCreateParams");
}

/// Allocates what cuSOLVER needs for `count` matrices up to n x n of every
/// scalar type.
void LinearAlgebra::Backend::reserve_solver_scratch(int n, int count) {
    max_dimension = static_cast<std::size_t>(n);
    max_matrices = static_cast<std::size_t>(count);

    const auto uninitialized = [](const std::string& label) {
        return Kokkos::view_alloc(Kokkos::WithoutInitializing, label);
    };
    status = Vector<int>("amped::LinearAlgebra::status", count);
    matrix_pointers =
        Vector<std::uintptr_t>(uninitialized("amped::LinearAlgebra::pointers"), count);
    factor_pointers =
        Vector<std::uintptr_t>(uninitialized("amped::LinearAlgebra::factor_pointers"), count);

    // The scratch queries take pointers but read only the sizes: one matrix of the
    // largest scalar type serves them all, also the query for a batch.
    const DenseMatrix<Complex<double>> matrix(uninitialized("probe"), n, n);
    const Vector<double> eigenvalues(uninitialized("probe"), n);
    std::size_t device_bytes = 0;
    std::size_t host_bytes = 0;
    const auto raise_for = [&]<Scalar S>(S /*type*/) {
        raise_scratch_sizes<S>(n, count, matrix.data(), eigenvalues.data(), device_bytes,
                               host_bytes);
    };
    raise_for(float());
    raise_for(double());
    raise_for(Complex<float>());
    raise_for(Complex<double>());

    device_scratch = Bytes(uninitialized("amped::LinearAlgebra::scratch"), device_bytes);
    host_scratch.resize(host_bytes);
}

/// Raises `device` and `host` to the scratch that the factorizations and the
/// eigensolvers need for `count` n x n matrices of scalar type S.
template <Scalar S>
void LinearAlgebra::Backend::raise_scratch_sizes(int n, int count, void* matrix,
                                                 const void* eigenvalues, std::size_t& device,
                                                 std::size_t& host) const {
    std::array<std::size_t, 4> on_device = {};
    std::array<std::size_t, 4> on_host = {};
    check(cusolverDnXpotrf_bufferSize(solver, parameters, CUBLAS_FILL_MODE_UPPER, n, data_type<S>(),
                                      matrix, n, data_type<S>(), &on_device[0], &on_host[0]),
          "Cholesky scratch query");
    check(cusolverDnXsyevd_bufferSize(solver, parameters, CUSOLVER_EIG_MODE_VECTOR,
                                      CUBLAS_FILL_MODE_UPPER, n, data_type<S>(), matrix, n,
                                      data_type<RealOf<S>>(), eigenvalues, data_type<S>(),
                                      &on_device[1], &on_host[1]),
          "eigensolver scratch query");
    check(cusolverDnXsyevBatched_bufferSize(solver, parameters, CUSOLVER_EIG_MODE_VECTOR,
                                            CUBLAS_FILL_MODE_UPPER, n, data_type<S>(), matrix, n,
                                            data_type<RealOf<S>>(), eigenvalues, data_type<S>(),
                                            &on_device[2], &on_host[2], count),
          "batched eigensolver scratch query");
    check(cusolverDnXtrtri_bufferSize(solver, CUBLAS_FILL_MODE_UPPER, CUBLAS_DIAG_NON_UNIT, n,
                                      data_type<S>(), matrix, n, &on_device[3], &on_host[3]),
          "triangular inverse scratch query");
    device = std::max(device, *std::ranges::max_element(on_device));
    host = std::max(host, *std::ranges::max_element(on_host));
}

/// Hands cuBLAS the memory for emulated products, and has it emulate whenever asked to.
void LinearAlgebra::Backend::reserve_emulation_workspace(std::size_t bytes) {
    if (bytes == 0 || !double_precision_is_slow()) return;
    emulation_workspace = Bytes(
        Kokkos::view_alloc(Kokkos::WithoutInitializing, "amped::LinearAlgebra::emulation"), bytes);
    check(cublasSetWorkspace(blas, emulation_workspace.data(), emulation_workspace.size()),
          "cublasSetWorkspace");
    check(cublasSetEmulationStrategy(blas, CUBLAS_EMULATION_STRATEGY_EAGER),
          "cublasSetEmulationStrategy");
    check(cublasSetFixedPointEmulationMantissaControl(blas, CUDA_EMULATION_MANTISSA_CONTROL_FIXED),
          "cublasSetFixedPointEmulationMantissaControl");
    check(cublasSetFixedPointEmulationMaxMantissaBitCount(blas, emulation_bits),
          "cublasSetFixedPointEmulationMaxMantissaBitCount");
}

template <Scalar S>
void LinearAlgebra::Backend::multiply(cublasOperation_t op_a, const ProductShape& shape,
                                      ColumnMajor<const S> a, ColumnMajor<const S> b,
                                      ColumnMajor<S> c, Keep keep, ProductPrecision precision) {
    const S one(1);
    const S kept(keep == Keep::result ? 1 : 0);
    const auto [rows, columns, inner, count] = shape;

    if constexpr (std::same_as<RealOf<S>, double>) {
        const int piece =
            precision == ProductPrecision::emulated
                ? coefficients_per_piece(emulation_workspace.size(), block_sizes(op_a, shape))
                : 0;
        if (piece > 0) {
            for (int i = 0; i < count; ++i) {
                multiply_emulated<S>(op_a, shape, a, b, c, kept, i, piece);
            }
            return;
        }
    }
    if (count == 1) {
        check(cublasGemmEx(blas, op_a, CUBLAS_OP_N, rows, columns, inner, &one, a.first,
                           data_type<S>(), a.leading_dimension, b.first, data_type<S>(),
                           b.leading_dimension, &kept, c.first, data_type<S>(), c.leading_dimension,
                           native_compute_type<S>(), CUBLAS_GEMM_DEFAULT),
              "a matrix product");
    } else {
        check(cublasGemmStridedBatchedEx(blas, op_a, CUBLAS_OP_N, rows, columns, inner, &one,
                                         a.first, data_type<S>(), a.leading_dimension,
                                         a.matrix_distance, b.first, data_type<S>(),
                                         b.leading_dimension, b.matrix_distance, &kept, c.first,
                                         data_type<S>(), c.leading_dimension, c.matrix_distance,
                                         count, native_compute_type<S>(), CUBLAS_GEMM_DEFAULT),
              "a batch of matrix products");
    }
}

template <Scalar S>
void LinearAlgebra::Backend::multiply_emulated(cublasOperation_t op_a, const ProductShape& shape,
                                               ColumnMajor<const S> a, ColumnMajor<const S> b,
                                               ColumnMajor<S> c, S kept, int index, int piece) {
    const S one(1);
    const bool is_overlap = op_a != CUBLAS_OP_N;
    const int coefficients = block_sizes(op_a, shape).coefficients;

    for (int first = 0; first < coefficients; first += piece) {
        const int count = std::min(piece, coefficients - first);
        // The pieces of an overlap add up. Those of a rotation are separate rows of c.
        const int rows = is_overlap ? shape.rows : count;
        const int inner = is_overlap ? count : shape.inner;
        const S* const b_piece = b.matrix(index) + (is_overlap ? first : 0);
        S* const c_piece = c.matrix(index) + (is_overlap ? 0 : first);
        const S c_factor = is_overlap && first > 0 ? one : kept;
        check(cublasGemmEx(blas, op_a, CUBLAS_OP_N, rows, shape.columns, inner, &one,
                           a.matrix(index) + first, data_type<S>(), a.leading_dimension, b_piece,
                           data_type<S>(), b.leading_dimension, &c_factor, c_piece, data_type<S>(),
                           c.leading_dimension, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT,
                           CUBLAS_GEMM_DEFAULT),
              "an emulated matrix product");
    }
}

LinearAlgebra::LinearAlgebra(const LinearAlgebraShape& shape)
    : backend_(std::make_unique<Backend>()) {
    detail::require(shape.max_dimension > 0, "LinearAlgebra", "max_dimension must be positive");
    detail::require(shape.max_matrices > 0, "LinearAlgebra", "max_matrices must be positive");
    backend_->open_libraries();
    backend_->reserve_solver_scratch(shape.max_dimension, shape.max_matrices);
    backend_->reserve_emulation_workspace(shape.emulation_workspace_bytes);
}

LinearAlgebra::~LinearAlgebra() = default;

int LinearAlgebra::max_dimension() const {
    return static_cast<int>(backend_->max_dimension);
}

bool LinearAlgebra::can_emulate() const {
    return backend_->emulation_workspace.size() > 0;
}

template <Scalar S>
void LinearAlgebra::overlap(Input<BandBlock<const S>> left, Input<BandBlock<const S>> right,
                            DenseMatrix<S> overlap, ProductPrecision precision) {
    detail::require_overlap_fits(left, right, overlap);
    backend_->multiply<S>(adjoint<S>(), detail::overlap_shape(left, right), column_major(left),
                          column_major(right), column_major(overlap), Keep::nothing, precision);
}

template <Scalar S>
void LinearAlgebra::overlap_each(Input<CoefficientBlock<const S>> left,
                                 Input<CoefficientBlock<const S>> right,
                                 DenseMatrixBatch<S> overlaps, ProductPrecision precision) {
    detail::require_overlaps_fit(left, right, overlaps);
    backend_->multiply<S>(adjoint<S>(), detail::overlap_shape(left, right), column_major(left),
                          column_major(right), column_major(overlaps), Keep::nothing, precision);
}

template <Scalar S>
void LinearAlgebra::rotate(Input<BandBlock<const S>> bands, Input<DenseMatrix<const S>> rotation,
                           BandBlock<S> rotated, ProductPrecision precision) {
    detail::require_rotation_fits("rotate", bands, rotation, rotated);
    backend_->multiply<S>(CUBLAS_OP_N, detail::rotation_shape(bands, rotated), column_major(bands),
                          column_major(rotation), column_major(rotated), Keep::nothing, precision);
}

template <Scalar S>
void LinearAlgebra::rotate_each(Input<CoefficientBlock<const S>> bands,
                                Input<DenseMatrixBatch<const S>> rotations,
                                CoefficientBlock<S> rotated, ProductPrecision precision) {
    detail::require_rotations_fit("rotate_each", bands, rotations, rotated);
    backend_->multiply<S>(CUBLAS_OP_N, detail::rotation_shape(bands, rotated), column_major(bands),
                          column_major(rotations), column_major(rotated), Keep::nothing, precision);
}

template <Scalar S>
void LinearAlgebra::rotate_add(Input<BandBlock<const S>> bands,
                               Input<DenseMatrix<const S>> rotation, BandBlock<S> result,
                               ProductPrecision precision) {
    detail::require_rotation_fits("rotate_add", bands, rotation, result);
    backend_->multiply<S>(CUBLAS_OP_N, detail::rotation_shape(bands, result), column_major(bands),
                          column_major(rotation), column_major(result), Keep::result, precision);
}

template <Scalar S>
void LinearAlgebra::rotate_add_each(Input<CoefficientBlock<const S>> bands,
                                    Input<DenseMatrixBatch<const S>> rotations,
                                    CoefficientBlock<S> result, ProductPrecision precision) {
    detail::require_rotations_fit("rotate_add_each", bands, rotations, result);
    backend_->multiply<S>(CUBLAS_OP_N, detail::rotation_shape(bands, result), column_major(bands),
                          column_major(rotations), column_major(result), Keep::result, precision);
}

template <Scalar S>
void LinearAlgebra::multiply_each(Input<DenseMatrixBatch<const S>> left,
                                  Input<DenseMatrixBatch<const S>> right,
                                  DenseMatrixBatch<S> product, int columns,
                                  ProductPrecision precision) {
    detail::require_products_fit(left, right, product, columns);
    backend_->multiply<S>(CUBLAS_OP_N, detail::product_shape(left, columns), column_major(left),
                          column_major(right), column_major(product), Keep::nothing, precision);
}

template <Scalar S>
void LinearAlgebra::cholesky(DenseMatrix<S> matrix) {
    Backend& backend = *backend_;
    detail::require_square("cholesky", matrix, backend.max_dimension);
    const int n = static_cast<int>(matrix.extent(0));

    check(cusolverDnXpotrf(backend.solver, backend.parameters, CUBLAS_FILL_MODE_UPPER, n,
                           data_type<S>(), matrix.data(), leading_dimension(matrix), data_type<S>(),
                           backend.device_scratch.data(), backend.device_scratch.size(),
                           backend.host_scratch.data(), backend.host_scratch.size(),
                           backend.status.data()),
          "cholesky");
    backend.check_status(1, "Cholesky factorization");
}

template <Scalar S>
void LinearAlgebra::cholesky_each(DenseMatrixBatch<S> matrices) {
    Backend& backend = *backend_;
    detail::require_square("cholesky_each", matrices, backend.max_dimension);
    detail::require_batch_fits("cholesky_each", matrices, backend.max_matrices);
    const int n = static_cast<int>(matrices.extent(0));
    const int count = static_cast<int>(matrices.extent(2));

    fill_matrix_pointers(backend.matrix_pointers, column_major(matrices), count);
    auto** const pointers = reinterpret_cast<S**>(backend.matrix_pointers.data());
    check(factorize_each(backend.solver, n, pointers, leading_dimension(matrices),
                         backend.status.data(), count),
          "cholesky_each");
    backend.check_status(count, "Cholesky factorization");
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
void LinearAlgebra::apply_inverse_each(Input<DenseMatrixBatch<const S>> factors, InverseSide side,
                                       DenseMatrixBatch<S> matrices, int columns) {
    Backend& backend = *backend_;
    detail::require_inverses_fit(factors, side == InverseSide::right, matrices, columns);
    detail::require_batch_fits("apply_inverse_each", matrices, backend.max_matrices);
    const int count = static_cast<int>(matrices.extent(2));

    fill_matrix_pointers(backend.factor_pointers, column_major(factors), count);
    fill_matrix_pointers(backend.matrix_pointers, column_major(matrices), count);
    check(solve_each(backend.blas, side, static_cast<int>(matrices.extent(0)), columns,
                     reinterpret_cast<const S* const*>(backend.factor_pointers.data()),
                     leading_dimension(factors),
                     reinterpret_cast<S* const*>(backend.matrix_pointers.data()),
                     leading_dimension(matrices), count),
          "apply_inverse_each");
}

template <Scalar S>
void LinearAlgebra::invert_upper_triangular(DenseMatrix<S> factor) {
    Backend& backend = *backend_;
    detail::require_square("invert_upper_triangular", factor, backend.max_dimension);
    const int n = static_cast<int>(factor.extent(0));

    check(cusolverDnXtrtri(backend.solver, CUBLAS_FILL_MODE_UPPER, CUBLAS_DIAG_NON_UNIT, n,
                           data_type<S>(), factor.data(), leading_dimension(factor),
                           backend.device_scratch.data(), backend.device_scratch.size(),
                           backend.host_scratch.data(), backend.host_scratch.size(),
                           backend.status.data()),
          "invert_upper_triangular");
    backend.check_status(1, "triangular inverse");
    clear_lower_triangle(factor);
}

template <Scalar S>
void LinearAlgebra::hermitian_eigensolve(DenseMatrix<S> matrix, Vector<RealOf<S>> eigenvalues) {
    Backend& backend = *backend_;
    detail::require_square("hermitian_eigensolve", matrix, backend.max_dimension);
    detail::require_eigenvalues_fit("hermitian_eigensolve", matrix, eigenvalues);
    const int n = static_cast<int>(matrix.extent(0));

    check(cusolverDnXsyevd(backend.solver, backend.parameters, CUSOLVER_EIG_MODE_VECTOR,
                           CUBLAS_FILL_MODE_UPPER, n, data_type<S>(), matrix.data(),
                           leading_dimension(matrix), data_type<RealOf<S>>(), eigenvalues.data(),
                           data_type<S>(), backend.device_scratch.data(),
                           backend.device_scratch.size(), backend.host_scratch.data(),
                           backend.host_scratch.size(), backend.status.data()),
          "hermitian_eigensolve");
    backend.check_status(1, "Hermitian eigensolver");
}

template <Scalar S>
void LinearAlgebra::hermitian_eigensolve_each(DenseMatrixBatch<S> matrices,
                                              VectorBatch<RealOf<S>> eigenvalues) {
    Backend& backend = *backend_;
    detail::require_square("hermitian_eigensolve_each", matrices, backend.max_dimension);
    detail::require_batch_fits("hermitian_eigensolve_each", matrices, backend.max_matrices);
    detail::require_contiguous("hermitian_eigensolve_each", matrices);
    detail::require_contiguous("hermitian_eigensolve_each", eigenvalues);
    detail::require_eigenvalues_fit("hermitian_eigensolve_each", matrices, eigenvalues);
    const int n = static_cast<int>(matrices.extent(0));
    const int count = static_cast<int>(matrices.extent(2));

    check(cusolverDnXsyevBatched(backend.solver, backend.parameters, CUSOLVER_EIG_MODE_VECTOR,
                                 CUBLAS_FILL_MODE_UPPER, n, data_type<S>(), matrices.data(),
                                 leading_dimension(matrices), data_type<RealOf<S>>(),
                                 eigenvalues.data(), data_type<S>(), backend.device_scratch.data(),
                                 backend.device_scratch.size(), backend.host_scratch.data(),
                                 backend.host_scratch.size(), backend.status.data(), count),
          "hermitian_eigensolve_each");
    backend.check_status(count, "Hermitian eigensolver");
}

}  // namespace amped

#include "amped/device/linear_algebra_instantiate.hpp"
