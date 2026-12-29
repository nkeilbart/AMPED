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

namespace {

/// The largest difference between the overlaps of `band_count` bands from native
/// and from emulated products, relative to the largest overlap.
template <Scalar S>
double emulation_error(int band_count, std::size_t workspace_bytes) {
    const int many_coefficients = 4096;
    BandBlock<S> block("block", band_count, many_coefficients);
    DenseMatrix<S> native("native", band_count, band_count);
    DenseMatrix<S> emulated("emulated", band_count, band_count);
    fill_with_samples(block, 6);

    LinearAlgebra linear_algebra(LinearAlgebraShape{.max_dimension = band_count,
                                                    .emulation_workspace_bytes = workspace_bytes});
    linear_algebra.overlap(block, block, native, ProductPrecision::native);
    linear_algebra.overlap(block, block, emulated, ProductPrecision::emulated);

    auto native_host = host_copy(native);
    auto emulated_host = host_copy(emulated);
    double largest_difference = 0;
    double largest_value = 0;
    for (int i = 0; i < band_count; ++i) {
        for (int j = 0; j < band_count; ++j) {
            largest_difference =
                std::max(largest_difference, magnitude(S(native_host(i, j) - emulated_host(i, j))));
            largest_value = std::max(largest_value, magnitude(native_host(i, j)));
        }
    }
    return largest_difference / largest_value;
}

}  // namespace

// cuBLAS decides by itself whether a product is worth emulating and computes
// small ones natively. This test covers the way there, not the emulation.
TEMPLATE_TEST_CASE("a small product asked for as emulated agrees with native",
                   "[device][linear_algebra]", double, Complex<double>) {
    REQUIRE(emulation_error<TestType>(64, std::size_t(64) << 20) < 1e-12);
}

// Large enough to be emulated. Hidden, because it needs 5 GB of device memory:
// run it with `amped_tests "[emulation]"`.
TEMPLATE_TEST_CASE("an emulated product agrees with native", "[.][emulation]", double,
                   Complex<double>) {
    REQUIRE(emulation_error<TestType>(1024, std::size_t(5) << 30) < 1e-12);
}

TEMPLATE_TEST_CASE("inverting the Cholesky factor and multiplying equals the triangular solve",
                   "[device][linear_algebra]", AMPED_SCALAR_TYPES) {
    using S = TestType;
    BandBlock<S> block("block", bands, coefficients);
    BandBlock<S> solved("solved", bands, coefficients);
    BandBlock<S> multiplied("multiplied", bands, coefficients);
    DenseMatrix<S> factor("factor", bands, bands);
    fill_with_samples(block, 7);
    Kokkos::deep_copy(solved, block);

    LinearAlgebra linear_algebra(bands);
    linear_algebra.overlap(block, block, factor);
    linear_algebra.cholesky(factor);
    linear_algebra.solve_upper_triangular(factor, solved);

    // The inverse must also be clean below the diagonal, where the Cholesky
    // factorization left the old overlap.
    linear_algebra.invert_upper_triangular(factor);
    linear_algebra.rotate(block, factor, multiplied);

    auto solved_host = host_copy(solved);
    auto multiplied_host = host_copy(multiplied);
    RealOf<S> largest_error = 0;
    for (int j = 0; j < bands; ++j) {
        for (int g = 0; g < coefficients; ++g) {
            largest_error =
                std::max(largest_error, magnitude(S(solved_host(j, g) - multiplied_host(j, g))));
        }
    }
    REQUIRE(largest_error < tolerance<S>());
}

TEMPLATE_TEST_CASE("the batched routines agree with one matrix at a time",
                   "[device][linear_algebra]", AMPED_SCALAR_TYPES) {
    using S = TestType;
    using Real = RealOf<S>;
    const int n = 6;
    const int matrices = 3;

    // Hermitian, positive-definite matrices: the overlaps of three sets of bands.
    DenseMatrixBatch<S> batch("batch", n, n, matrices);
    DenseMatrixBatch<S> original("original", n, n, matrices);
    VectorBatch<Real> batch_values("values", n, matrices);
    BandBlock<S> block("block", n, coefficients);
    DenseMatrix<S> matrix("matrix", n, n);
    Vector<Real> values("values", n);
    LinearAlgebra linear_algebra(LinearAlgebraShape{.max_dimension = n, .max_matrices = matrices});
    for (int k = 0; k < matrices; ++k) {
        fill_with_samples(block, 10 + k);
        linear_algebra.overlap(block, block, matrix);
        Kokkos::deep_copy(matrix_at(original, k), matrix);
    }

    SECTION("Cholesky factorization") {
        Kokkos::deep_copy(batch, original);
        linear_algebra.cholesky_each(batch);
        auto batch_host = host_copy(batch);
        for (int k = 0; k < matrices; ++k) {
            Kokkos::deep_copy(matrix, matrix_at(original, k));
            linear_algebra.cholesky(matrix);
            auto single = host_copy(matrix);
            Real largest_error = 0;
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i <= j; ++i) {
                    largest_error =
                        std::max(largest_error, magnitude(S(batch_host(i, j, k) - single(i, j))));
                }
            }
            REQUIRE(largest_error < tolerance<S>());
        }
    }

    SECTION("eigenvalues") {
        Kokkos::deep_copy(batch, original);
        linear_algebra.hermitian_eigensolve_each(batch, batch_values);
        auto batch_host = host_copy(batch_values);
        for (int k = 0; k < matrices; ++k) {
            Kokkos::deep_copy(matrix, matrix_at(original, k));
            linear_algebra.hermitian_eigensolve(matrix, values);
            auto single = host_copy(values);
            Real largest_error = 0;
            for (int i = 0; i < n; ++i) {
                largest_error = std::max(largest_error, std::abs(batch_host(i, k) - single(i)));
            }
            REQUIRE(largest_error < tolerance<S>());
        }
    }

    SECTION("a batch larger than the reserved size is refused") {
        LinearAlgebra small(LinearAlgebraShape{.max_dimension = n, .max_matrices = 1});
        REQUIRE_THROWS_AS(small.cholesky_each(batch), std::invalid_argument);
        REQUIRE_THROWS_AS(small.hermitian_eigensolve_each(batch, batch_values),
                          std::invalid_argument);
    }
}

TEMPLATE_TEST_CASE("the products of all k-points agree with one k-point at a time",
                   "[device][linear_algebra]", AMPED_SCALAR_TYPES) {
    using S = TestType;
    using Real = RealOf<S>;
    const int kpoints = 3;
    const int bands_out = 3;
    // One column more than the bands that are written: only the leading
    // columns of a batch are used.
    const int columns = bands_out + 1;

    CoefficientBlock<S> blocks("blocks", kpoints, bands, coefficients);
    CoefficientBlock<S> fewer("fewer", kpoints, bands_out, coefficients);
    DenseMatrixBatch<S> rotations("rotations", bands, columns, kpoints);
    for (int k = 0; k < kpoints; ++k) {
        fill_with_samples(bands_at(blocks, k), 20 + k);
        fill_with_samples(bands_at(fewer, k), 30 + k);
        fill_with_samples(transposed(matrix_at(rotations, k)), 40 + k);
    }
    LinearAlgebra linear_algebra(bands);

    // The largest difference between the first `count` columns of the
    // matrix of k-point `k` and a single matrix.
    const auto difference = [](const auto& batch_host, const auto& single, int k, int count) {
        Real largest = 0;
        for (std::size_t i = 0; i < single.extent(0); ++i) {
            for (int j = 0; j < count; ++j) {
                largest = std::max(largest, magnitude(S(batch_host(i, j, k) - single(i, j))));
            }
        }
        return largest;
    };
    // The same between the bands of k-point `k` of a block and a band block.
    const auto band_difference = [](const auto& block_host, const auto& single, int k) {
        Real largest = 0;
        for (std::size_t band = 0; band < single.extent(0); ++band) {
            for (std::size_t g = 0; g < single.extent(1); ++g) {
                largest = std::max(largest, magnitude(S(block_host(k, band, g) - single(band, g))));
            }
        }
        return largest;
    };

    SECTION("overlaps") {
        DenseMatrixBatch<S> overlaps("overlaps", bands, columns, kpoints);
        DenseMatrix<S> single("single", bands, bands_out);
        linear_algebra.overlap_each<S>(blocks, fewer, overlaps);
        const auto host = host_copy(overlaps);
        for (int k = 0; k < kpoints; ++k) {
            linear_algebra.overlap<S>(bands_at(blocks, k), bands_at(fewer, k), single);
            REQUIRE(difference(host, host_copy(single), k, bands_out) < tolerance<S>());
        }
    }

    SECTION("rotations, also added to what is there") {
        CoefficientBlock<S> rotated("rotated", kpoints, bands_out, coefficients);
        CoefficientBlock<S> added("added", kpoints, bands_out, coefficients);
        BandBlock<S> single("single", bands_out, coefficients);
        Kokkos::deep_copy(added, fewer);
        linear_algebra.rotate_each<S>(blocks, rotations, rotated);
        linear_algebra.rotate_add_each<S>(blocks, rotations, added);
        const auto rotated_host = host_copy(rotated);
        const auto added_host = host_copy(added);
        for (int k = 0; k < kpoints; ++k) {
            const DenseMatrix<S> rotation = leading_columns(matrix_at(rotations, k), bands_out);
            linear_algebra.rotate<S>(bands_at(blocks, k), rotation, single);
            REQUIRE(band_difference(rotated_host, host_copy(single), k) < tolerance<S>());
            Kokkos::deep_copy(single, bands_at(fewer, k));
            linear_algebra.rotate_add<S>(bands_at(blocks, k), rotation, single);
            REQUIRE(band_difference(added_host, host_copy(single), k) < tolerance<S>());
        }
    }

    SECTION("products of small matrices") {
        DenseMatrixBatch<S> left("left", bands - 1, bands, kpoints);
        DenseMatrixBatch<S> product("product", bands - 1, columns, kpoints);
        for (int k = 0; k < kpoints; ++k) {
            fill_with_samples(transposed(matrix_at(left, k)), 50 + k);
        }
        linear_algebra.multiply_each<S>(left, rotations, product, bands_out);
        const auto left_host = host_copy(left);
        const auto right_host = host_copy(rotations);
        const auto host = host_copy(product);
        Real largest = 0;
        for (int k = 0; k < kpoints; ++k) {
            for (int i = 0; i < bands - 1; ++i) {
                for (int j = 0; j < bands_out; ++j) {
                    S expected(0);
                    for (int l = 0; l < bands; ++l) {
                        expected += left_host(i, l, k) * right_host(l, j, k);
                    }
                    largest = std::max(largest, magnitude(S(host(i, j, k) - expected)));
                }
            }
        }
        REQUIRE(largest < tolerance<S>());
    }
}

}  // namespace amped::linear_algebra_test
