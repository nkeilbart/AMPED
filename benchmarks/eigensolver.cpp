// SPDX-License-Identifier: Apache-2.0
//
// Times the small dense factorizations of a subspace step, against matrix size:
//
//   - the Hermitian eigensolver and the Cholesky factorization of one matrix
//   - many matrices at once (one per k-point): one call per matrix against the
//     batched routines
//
// Run it with both the GPU and the CPU build to compare the two backends.
#include "amped/device/linear_algebra.hpp"
#include "timing.hpp"

#include <array>
#include <cstdint>
#include <cstdio>

using namespace amped;
using amped::benchmark::time_ms;

namespace {

constexpr int repetitions = 10;

/// A repeatable number in [-0.25, 0.25) for each integer.
double sample(std::uint64_t n) {
    n = (n ^ (n >> 31)) * 0x9E3779B97F4A7C15ULL;
    n ^= n >> 29;
    return static_cast<double>(n % 10000) / 20000.0 - 0.25;
}

/// A Hermitian matrix with entries of order 1/4 and `diagonal_shift` added to
/// the diagonal. A shift equal to the dimension makes it positive definite.
template <Scalar S>
void fill_hermitian(DenseMatrix<S> matrix, double diagonal_shift, std::uint64_t seed) {
    using Real = RealOf<S>;
    const int n = static_cast<int>(matrix.extent(0));
    auto host = Kokkos::create_mirror_view(matrix);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < j; ++i) {
            const std::uint64_t index = seed + 2 * (static_cast<std::uint64_t>(i) * n + j);
            host(i, j) = S(Real(sample(index)), Real(sample(index + 1)));
            host(j, i) = Kokkos::conj(host(i, j));
        }
        host(j, j) = S(Real(diagonal_shift + sample(seed + 7919 * static_cast<std::uint64_t>(j))));
    }
    Kokkos::deep_copy(matrix, host);
}

template <RealScalar Real>
void run_single(int n) {
    using S = Complex<Real>;
    const char* precision = std::same_as<Real, float> ? "single" : "double";

    DenseMatrix<S> original("original", n, n);
    DenseMatrix<S> matrix("matrix", n, n);
    Vector<Real> eigenvalues("eigenvalues", n);
    LinearAlgebra linear_algebra(n);

    // Both routines overwrite their input, so each repetition starts from a
    // copy. The copy is timed too, to show that it is negligible.
    const double copy_ms = time_ms([&] { Kokkos::deep_copy(matrix, original); }, repetitions);

    fill_hermitian(original, 0.0, 1);
    const double eigen_ms = time_ms(
        [&] {
            Kokkos::deep_copy(matrix, original);
            linear_algebra.hermitian_eigensolve(matrix, eigenvalues);
        },
        repetitions);

    fill_hermitian(original, n, 1);
    const double cholesky_ms = time_ms(
        [&] {
            Kokkos::deep_copy(matrix, original);
            linear_algebra.cholesky(matrix);
        },
        repetitions);

    std::printf("n %5d  %s  eigensolve %9.3f ms  cholesky %7.3f ms  (copy %5.3f ms)\n", n,
                precision, eigen_ms, cholesky_ms, copy_ms);
}

/// `count` matrices of dimension n, as for `count` k-points: one call per
/// matrix against one call for all of them.
template <RealScalar Real>
void run_batch(int n, int count) {
    using S = Complex<Real>;
    const char* precision = std::same_as<Real, float> ? "single" : "double";

    DenseMatrixBatch<S> original("original", n, n, count);
    DenseMatrixBatch<S> matrices("matrices", n, n, count);
    VectorBatch<Real> eigenvalues("eigenvalues", n, count);
    LinearAlgebra linear_algebra(LinearAlgebraShape{.max_dimension = n, .max_matrices = count});

    const auto time_both = [&](double diagonal_shift, auto&& one, auto&& all) {
        for (int k = 0; k < count; ++k) {
            fill_hermitian(matrix_at(original, k), diagonal_shift, 1 + k);
        }
        const double each_ms = time_ms(
            [&] {
                Kokkos::deep_copy(matrices, original);
                for (int k = 0; k < count; ++k) one(k);
            },
            repetitions);
        const double batched_ms = time_ms(
            [&] {
                Kokkos::deep_copy(matrices, original);
                all();
            },
            repetitions);
        return std::array{each_ms, batched_ms};
    };

    const auto eigen = time_both(
        0.0,
        [&](int k) {
            linear_algebra.hermitian_eigensolve<S>(matrix_at(matrices, k),
                                                   vector_at(eigenvalues, k));
        },
        [&] { linear_algebra.hermitian_eigensolve_each(matrices, eigenvalues); });
    const auto cholesky = time_both(
        n, [&](int k) { linear_algebra.cholesky<S>(matrix_at(matrices, k)); },
        [&] { linear_algebra.cholesky_each(matrices); });

    std::printf(
        "n %5d x %3d matrices  %s  eigensolve: one call each %9.3f ms  batched %9.3f ms   "
        "cholesky: one call each %8.3f ms  batched %8.3f ms\n",
        n, count, precision, eigen[0], eigen[1], cholesky[0], cholesky[1]);
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    std::printf("execution space: %s\n", ExecutionSpace::name());

    for (const int n : std::array{16, 32, 64, 128, 256, 512, 1024}) {
        run_single<float>(n);
        run_single<double>(n);
    }
    constexpr int kpoints = 32;
    for (const int n : std::array{16, 32, 64, 128, 256}) {
        run_batch<float>(n, kpoints);
        run_batch<double>(n, kpoints);
    }
    return 0;
}
