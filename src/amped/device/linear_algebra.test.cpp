// SPDX-License-Identifier: Apache-2.0
#include "amped/device/linear_algebra.hpp"

#include "amped/device/parallel.hpp"
#include "amped/testing/helpers.hpp"

#include <catch2/catch_template_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace amped::linear_algebra_test {

using namespace amped::testing;

namespace {

constexpr int bands = 5, coefficients = 40;

template <Scalar S>
RealOf<S> magnitude(const S& value) {
    return Kokkos::abs(value);
}

/// The largest deviation of a square matrix from the identity.
template <Scalar S>
RealOf<S> distance_from_identity(const DenseMatrix<S>& matrix) {
    auto host = host_copy(matrix);
    RealOf<S> largest = 0;
    for (std::size_t i = 0; i < host.extent(0); ++i) {
        for (std::size_t j = 0; j < host.extent(1); ++j) {
            const S expected = (i == j) ? S(1) : S(0);
            largest = std::max(largest, magnitude(S(host(i, j) - expected)));
        }
    }
    return largest;
}

}  // namespace

#define AMPED_SCALAR_TYPES float, double, Complex<float>, Complex<double>

TEMPLATE_TEST_CASE("overlap matches the direct sum", "[device][linear_algebra]",
                   AMPED_SCALAR_TYPES) {
    using S = TestType;
    BandBlock<S> left("left", bands, coefficients);
    BandBlock<S> right("right", bands - 2, coefficients);
    DenseMatrix<S> result("result", bands, bands - 2);
    fill_with_samples(left, 1);
    fill_with_samples(right, 2);

    LinearAlgebra linear_algebra(bands);
    linear_algebra.overlap(left, right, result);

    auto host = host_copy(result);
    RealOf<S> largest_error = 0;
    for (int i = 0; i < bands; ++i) {
        for (int j = 0; j < bands - 2; ++j) {
            S expected(0);
            for (int g = 0; g < coefficients; ++g) {
                expected += conjugate(sample<S>(i, g, 1)) * sample<S>(j, g, 2);
            }
            largest_error = std::max(largest_error, magnitude(S(host(i, j) - expected)));
        }
    }
    REQUIRE(largest_error < tolerance<S>());
}

TEMPLATE_TEST_CASE("rotate forms linear combinations of bands", "[device][linear_algebra]",
                   AMPED_SCALAR_TYPES) {
    using S = TestType;
    const int bands_out = 3;
    BandBlock<S> input("input", bands, coefficients);
    BandBlock<S> output("output", bands_out, coefficients);
    DenseMatrix<S> rotation("rotation", bands, bands_out);
    fill_with_samples(input, 3);

    auto rotation_host = Kokkos::create_mirror_view(rotation);
    for (int i = 0; i < bands; ++i) {
        for (int j = 0; j < bands_out; ++j) rotation_host(i, j) = sample<S>(i, j, 4);
    }
    Kokkos::deep_copy(rotation, rotation_host);

    LinearAlgebra linear_algebra(bands);
    linear_algebra.rotate(input, rotation, output);

    auto host = host_copy(output);
    RealOf<S> largest_error = 0;
    for (int j = 0; j < bands_out; ++j) {
        for (int g = 0; g < coefficients; ++g) {
            S expected(0);
            for (int i = 0; i < bands; ++i) expected += sample<S>(i, g, 3) * sample<S>(i, j, 4);
            largest_error = std::max(largest_error, magnitude(S(host(j, g) - expected)));
        }
    }
    REQUIRE(largest_error < tolerance<S>());
}

TEMPLATE_TEST_CASE("Cholesky and a triangular solve orthonormalize bands",
                   "[device][linear_algebra]", AMPED_SCALAR_TYPES) {
    using S = TestType;
    BandBlock<S> block("block", bands, coefficients);
    DenseMatrix<S> matrix("matrix", bands, bands);
    fill_with_samples(block, 5);

    LinearAlgebra linear_algebra(bands);
    linear_algebra.overlap(block, block, matrix);
    linear_algebra.cholesky(matrix);
    linear_algebra.solve_upper_triangular(matrix, block);

    linear_algebra.overlap(block, block, matrix);
    REQUIRE(distance_from_identity(matrix) < tolerance<S>());
}

TEMPLATE_TEST_CASE("the eigensolver reproduces a known spectrum", "[device][linear_algebra]",
                   AMPED_SCALAR_TYPES) {
    using S = TestType;
    using Real = RealOf<S>;
    const int n = 12;

    // The second-difference matrix (2 on the diagonal, -1 beside it) has
    // eigenvalues 2 - 2 cos(k pi / (n + 1)), k = 1..n.
    DenseMatrix<S> matrix("matrix", n, n);
    auto matrix_host = Kokkos::create_mirror_view(matrix);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            matrix_host(i, j) = S(0);
            if (i == j) matrix_host(i, j) = S(2);
            if (std::abs(i - j) == 1) matrix_host(i, j) = S(-1);
        }
    }
    Kokkos::deep_copy(matrix, matrix_host);
    Vector<Real> eigenvalues("eigenvalues", n);

    LinearAlgebra linear_algebra(n);
    linear_algebra.hermitian_eigensolve(matrix, eigenvalues);

    auto values = host_copy(eigenvalues);
    Real largest_error = 0;
    for (int k = 1; k <= n; ++k) {
        const Real expected =
            Real(2) - Real(2) * std::cos(k * Kokkos::numbers::pi_v<Real> / (n + 1));
        largest_error = std::max(largest_error, std::abs(values(k - 1) - expected));
    }
    REQUIRE(largest_error < tolerance<S>());

    // The eigenvectors, as columns, must be orthonormal. Treat them as bands to
    // reuse overlap(): band j, coefficient i  <-  eigenvector j, row i.
    auto vectors_host = host_copy(matrix);
    BandBlock<S> vectors("vectors", n, n);
    auto vectors_as_bands = Kokkos::create_mirror_view(vectors);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) vectors_as_bands(j, i) = vectors_host(i, j);
    }
    Kokkos::deep_copy(vectors, vectors_as_bands);
    DenseMatrix<S> gram("gram", n, n);
    linear_algebra.overlap(vectors, vectors, gram);
    REQUIRE(distance_from_identity(gram) < tolerance<S>());
}

TEMPLATE_TEST_CASE("a matrix that cannot be factorized or does not fit is refused",
                   "[device][linear_algebra]", AMPED_SCALAR_TYPES) {
    using S = TestType;
    using Real = RealOf<S>;
    LinearAlgebra linear_algebra(bands);

    SECTION("not positive definite") {
        DenseMatrix<S> matrix("matrix", bands, bands);
        fill("minus_one", matrix, S(-1));
        REQUIRE_THROWS_AS(linear_algebra.cholesky(matrix), std::runtime_error);
    }

    SECTION("larger than the reserved scratch") {
        DenseMatrix<S> matrix("matrix", bands + 1, bands + 1);
        Vector<Real> eigenvalues("eigenvalues", bands + 1);
        REQUIRE_THROWS_AS(linear_algebra.cholesky(matrix), std::invalid_argument);
        REQUIRE_THROWS_AS(linear_algebra.hermitian_eigensolve(matrix, eigenvalues),
                          std::invalid_argument);
    }

    SECTION("extents that do not match") {
        BandBlock<S> block("block", bands, coefficients);
        BandBlock<S> shorter("shorter", bands, coefficients - 1);
        DenseMatrix<S> result("result", bands, bands);
        REQUIRE_THROWS_AS(linear_algebra.overlap(block, shorter, result), std::invalid_argument);
        REQUIRE_THROWS_AS(linear_algebra.rotate(block, result, block), std::invalid_argument);
    }
}

}  // namespace amped::linear_algebra_test
