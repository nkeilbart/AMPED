// SPDX-License-Identifier: Apache-2.0
#include "amped/device/linear_algebra.hpp"

#include "amped/device/parallel.hpp"
#include "amped/testing/helpers.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>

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

using ScalarTypes = std::tuple<float, double, Complex<float>, Complex<double>>;

TEMPLATE_LIST_TEST_CASE("overlap matches the direct sum", "[device][linear_algebra]", ScalarTypes) {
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

TEMPLATE_LIST_TEST_CASE("rotate forms linear combinations of bands", "[device][linear_algebra]",
                        ScalarTypes) {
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

TEMPLATE_LIST_TEST_CASE("Cholesky and a triangular solve orthonormalize bands",
                        "[device][linear_algebra]", ScalarTypes) {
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

TEMPLATE_LIST_TEST_CASE("the eigensolver reproduces a known spectrum", "[device][linear_algebra]",
                        ScalarTypes) {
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

TEMPLATE_LIST_TEST_CASE("eigenvectors belong to their eigenvalues", "[device][linear_algebra]",
                        ScalarTypes) {
    using S = TestType;
    using Real = RealOf<S>;
    const int n = 9;

    // H is Hermitian, with imaginary parts off the diagonal if S is complex. Only
    // its upper triangle is handed over; the lower one holds values that would
    // spoil the result if they were read.
    const auto h = [](int row, int column) {
        return S(sample<S>(row, column, 7) + conjugate(sample<S>(column, row, 7)));
    };
    DenseMatrix<S> matrix("matrix", n, n);
    auto input = Kokkos::create_mirror_view(matrix);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) input(i, j) = (i <= j) ? h(i, j) : S(1000);
    }
    Kokkos::deep_copy(matrix, input);
    Vector<Real> eigenvalues("eigenvalues", n);

    // Scratch for a larger matrix than the one that is solved.
    LinearAlgebra linear_algebra(n + 4);
    linear_algebra.hermitian_eigensolve(matrix, eigenvalues);

    const auto vectors = host_copy(matrix);
    const auto values = host_copy(eigenvalues);
    Real largest_residual = 0;
    for (int k = 0; k < n; ++k) {
        for (int i = 0; i < n; ++i) {
            S residual = -values(k) * vectors(i, k);
            for (int j = 0; j < n; ++j) residual += h(i, j) * vectors(j, k);
            largest_residual = std::max(largest_residual, magnitude(residual));
        }
    }
    REQUIRE(largest_residual < tolerance<S>());
}

TEMPLATE_LIST_TEST_CASE("parts of larger arrays give the same results as whole arrays",
                        "[device][linear_algebra]", ScalarTypes) {
    using S = TestType;
    using Real = RealOf<S>;
    const auto first_bands = Kokkos::make_pair(0, bands);
    const auto first_coefficients = Kokkos::make_pair(0, coefficients);

    // The same bands, once on their own and once inside a larger block.
    BandBlock<S> whole("whole", bands, coefficients);
    BandBlock<S> larger("larger", bands + 2, coefficients + 3);
    fill_with_samples(whole, 5);
    fill_with_samples(larger, 5);
    const BandBlock<S> part = Kokkos::subview(larger, first_bands, first_coefficients);

    // The corner of a larger matrix, whose other entries must stay as they are.
    DenseMatrix<S> matrix("matrix", bands, bands);
    DenseMatrix<S> larger_matrix("larger_matrix", bands + 3, bands + 3);
    fill("mark", larger_matrix, S(99));
    const DenseMatrix<S> corner = Kokkos::subview(larger_matrix, first_bands, first_bands);

    BandBlock<S> rotated("rotated", bands, coefficients);
    BandBlock<S> rotated_from_part("rotated_from_part", bands, coefficients);
    Vector<Real> eigenvalues("eigenvalues", bands);
    Vector<Real> eigenvalues_of_corner("eigenvalues_of_corner", bands);

    LinearAlgebra linear_algebra(bands);
    const auto run = [&](const BandBlock<S>& block, const DenseMatrix<S>& square,
                         const BandBlock<S>& result, const Vector<Real>& values) {
        linear_algebra.overlap(block, block, square);
        linear_algebra.cholesky(square);
        linear_algebra.solve_upper_triangular(square, block);
        linear_algebra.overlap(block, block, square);
        linear_algebra.hermitian_eigensolve(square, values);
        linear_algebra.overlap(block, block, square);
        linear_algebra.rotate(block, square, result);
    };
    run(whole, matrix, rotated, eigenvalues);
    run(part, corner, rotated_from_part, eigenvalues_of_corner);

    const auto expected = host_copy(rotated);
    const auto actual = host_copy(rotated_from_part);
    Real largest_difference = 0;
    for (int band = 0; band < bands; ++band) {
        for (int g = 0; g < coefficients; ++g) {
            largest_difference =
                std::max(largest_difference, magnitude(S(actual(band, g) - expected(band, g))));
        }
    }
    REQUIRE(largest_difference < tolerance<S>());

    const auto surroundings = host_copy(larger_matrix);
    for (int i = 0; i < bands + 3; ++i) {
        for (int j = 0; j < bands + 3; ++j) {
            if (i >= bands || j >= bands) REQUIRE(surroundings(i, j) == S(99));
        }
    }
    REQUIRE_THROWS_AS(fill("corner", corner, S(0)), std::invalid_argument);
}

TEMPLATE_LIST_TEST_CASE("empty blocks are allowed in products", "[device][linear_algebra]",
                        ScalarTypes) {
    using S = TestType;
    LinearAlgebra linear_algebra(bands);

    // No coefficients: every overlap is an empty sum.
    BandBlock<S> no_coefficients("no_coefficients", bands, 0);
    DenseMatrix<S> overlap("overlap", bands, bands);
    fill("mark", overlap, S(99));
    linear_algebra.overlap(no_coefficients, no_coefficients, overlap);
    REQUIRE(magnitude(host_copy(overlap)(0, bands - 1)) == 0);

    // No bands on one side: there is nothing to compute.
    BandBlock<S> no_bands("no_bands", 0, coefficients);
    BandBlock<S> block("block", bands, coefficients);
    DenseMatrix<S> nothing("nothing", 0, bands);
    REQUIRE_NOTHROW(linear_algebra.overlap(no_bands, block, nothing));
}

TEMPLATE_LIST_TEST_CASE("a matrix that cannot be factorized or does not fit is refused",
                        "[device][linear_algebra]", ScalarTypes) {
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
    // More than fit into one piece of an emulated product.
    const int many_coefficients = 10000;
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

TEMPLATE_TEST_CASE("an emulated product agrees with native", "[device][linear_algebra]", double,
                   Complex<double>) {
    // Room for 4096 coefficients at a time.
    constexpr std::size_t workspace = emulation_workspace_for(144, 144);
    // Too small to be worth emulating.
    REQUIRE(emulation_error<TestType>(16, workspace) == 0);

    const double error = emulation_error<TestType>(144, workspace);
    REQUIRE(error < 1e-14);
    // Exactly zero would mean that both products were computed natively.
    if (LinearAlgebra(LinearAlgebraShape{.emulation_workspace_bytes = 1}).can_emulate()) {
        REQUIRE(error > 0);
    }
}

TEMPLATE_TEST_CASE("an emulated rotation agrees with native", "[device][linear_algebra]", double,
                   Complex<double>) {
    using S = TestType;
    const int bands_in = 100;
    const int bands_out = 90;
    const int many_coefficients = 10000;
    BandBlock<S> block("block", bands_in, many_coefficients);
    fill_with_samples(block, 6);
    DenseMatrix<S> rotation("rotation", bands_in, bands_out);
    for_each(
        "rotation", extents(bands_in, bands_out),
        AMPED_KERNEL(int i, int j) { rotation(i, j) = S(Kokkos::cos(1.0 + i * 0.7 + j * 1.3)); });
    BandBlock<S> native("native", bands_out, many_coefficients);
    BandBlock<S> emulated("emulated", bands_out, many_coefficients);
    LinearAlgebra linear_algebra(LinearAlgebraShape{
        .max_dimension = bands_in,
        .emulation_workspace_bytes = emulation_workspace_for(bands_in, bands_out)});
    // A rotation replaces what was there.
    fill_with_samples(native, 7);
    fill_with_samples(emulated, 8);

    // Twice, so that the second result is added to the first.
    linear_algebra.rotate(block, rotation, native, ProductPrecision::native);
    linear_algebra.rotate(block, rotation, emulated, ProductPrecision::emulated);
    linear_algebra.rotate_add(block, rotation, native, ProductPrecision::native);
    linear_algebra.rotate_add(block, rotation, emulated, ProductPrecision::emulated);

    const auto expected = host_copy(native);
    const auto found = host_copy(emulated);
    double largest_difference = 0;
    double largest_value = 0;
    for (int band = 0; band < bands_out; ++band) {
        for (int g = 0; g < many_coefficients; ++g) {
            largest_difference =
                std::max(largest_difference, magnitude(S(expected(band, g) - found(band, g))));
            largest_value = std::max(largest_value, magnitude(expected(band, g)));
        }
    }
    REQUIRE(largest_value > 0);
    REQUIRE(largest_difference < 1e-14 * largest_value);
}

TEMPLATE_LIST_TEST_CASE("inverting the Cholesky factor and multiplying equals the triangular solve",
                        "[device][linear_algebra]", ScalarTypes) {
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

TEMPLATE_LIST_TEST_CASE("the batched routines agree with one matrix at a time",
                        "[device][linear_algebra]", ScalarTypes) {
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

    SECTION("inverses of triangular factors") {
        Kokkos::deep_copy(batch, original);
        linear_algebra.cholesky_each(batch);
        // R^{-H} A R^{-1} = 1 for A = R^H R. What lies below the diagonal of R is not zero.
        DenseMatrixBatch<S> both("both", n, n, matrices);
        Kokkos::deep_copy(both, original);
        linear_algebra.apply_inverse_each<S>(batch, InverseSide::right, both, n);
        // R^{-1} R^{-H} A = 1, for some of the columns. The others stay as they are.
        const int columns = n - 2;
        DenseMatrixBatch<S> left("left", n, n, matrices);
        Kokkos::deep_copy(left, original);
        linear_algebra.apply_inverse_each<S>(batch, InverseSide::left_adjoint, both, n);
        linear_algebra.apply_inverse_each<S>(batch, InverseSide::left_adjoint, left, columns);
        linear_algebra.apply_inverse_each<S>(batch, InverseSide::left, left, columns);
        const auto both_host = host_copy(both);
        const auto left_host = host_copy(left);
        const auto original_host = host_copy(original);
        Real largest_error = 0;
        for (int k = 0; k < matrices; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const S one(i == j ? Real(1) : Real(0));
                    const S expected = j < columns ? one : original_host(i, j, k);
                    largest_error = std::max({largest_error, magnitude(S(both_host(i, j, k) - one)),
                                              magnitude(S(left_host(i, j, k) - expected))});
                }
            }
        }
        REQUIRE(largest_error < tolerance<S>());
        REQUIRE_THROWS_AS(linear_algebra.apply_inverse_each<S>(batch, InverseSide::right, both, 1),
                          std::invalid_argument);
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

    SECTION("eigenvectors") {
        // A V - V diag(w) for each matrix A.
        Kokkos::deep_copy(batch, original);
        linear_algebra.hermitian_eigensolve_each(batch, batch_values);
        DenseMatrixBatch<S> product("product", n, n, matrices);
        linear_algebra.multiply_each<S>(original, batch, product, n);
        const auto product_host = host_copy(product);
        const auto vectors = host_copy(batch);
        const auto lambda = host_copy(batch_values);
        Real largest_error = 0;
        for (int k = 0; k < matrices; ++k) {
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < n; ++i) {
                    const S residual = product_host(i, j, k) - lambda(j, k) * vectors(i, j, k);
                    largest_error = std::max(largest_error, magnitude(residual));
                }
            }
            const BandBlock<S> as_bands = transposed(matrix_at(batch, k));
            linear_algebra.overlap<S>(as_bands, as_bands, matrix);
            REQUIRE(distance_from_identity(matrix) < tolerance<S>());
        }
        // The matrices have entries of the order of the number of coefficients.
        REQUIRE(largest_error < coefficients * tolerance<S>());
    }

    SECTION("one matrix that is not positive definite is noticed") {
        Kokkos::deep_copy(batch, original);
        fill("minus_one", matrix_at(batch, 1), S(-1));
        REQUIRE_THROWS_AS(linear_algebra.cholesky_each(batch), std::runtime_error);
    }

    SECTION("a batch larger than the reserved size is refused") {
        LinearAlgebra small(LinearAlgebraShape{.max_dimension = n, .max_matrices = 1});
        REQUIRE_THROWS_AS(small.cholesky_each(batch), std::invalid_argument);
        REQUIRE_THROWS_AS(small.hermitian_eigensolve_each(batch, batch_values),
                          std::invalid_argument);
    }
}

TEMPLATE_TEST_CASE("emulated products of all k-points agree with native ones",
                   "[device][linear_algebra]", double, Complex<double>) {
    using S = TestType;
    const int kpoints = 2;
    const int many_bands = 90;
    const int many_coefficients = 5000;
    CoefficientBlock<S> blocks("blocks", kpoints, many_bands, many_coefficients);
    for (int k = 0; k < kpoints; ++k) fill_with_samples(bands_at(blocks, k), 20 + k);
    LinearAlgebra linear_algebra(LinearAlgebraShape{
        .max_dimension = many_bands,
        .max_matrices = kpoints,
        .emulation_workspace_bytes = emulation_workspace_for(many_bands, many_bands)});

    // Overlaps, and rotations by these overlaps.
    const auto products = [&](ProductPrecision precision) {
        DenseMatrixBatch<S> overlaps("overlaps", many_bands, many_bands, kpoints);
        CoefficientBlock<S> rotated("rotated", kpoints, many_bands, many_coefficients);
        linear_algebra.overlap_each<S>(blocks, blocks, overlaps, precision);
        linear_algebra.rotate_each<S>(blocks, overlaps, rotated, precision);
        return std::pair(host_copy(overlaps), host_copy(rotated));
    };
    const auto [native_overlaps, native_rotated] = products(ProductPrecision::native);
    const auto [overlaps, rotated] = products(ProductPrecision::emulated);

    const auto relative_difference = [](const auto& expected, const auto& found) {
        double difference = 0;
        double largest = 0;
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const S a = expected.data()[i];
            difference =
                std::max(difference, static_cast<double>(magnitude(S(a - found.data()[i]))));
            largest = std::max(largest, static_cast<double>(magnitude(a)));
        }
        return difference / largest;
    };
    REQUIRE(relative_difference(native_overlaps, overlaps) < 1e-13);
    REQUIRE(relative_difference(native_rotated, rotated) < 1e-13);
}

TEMPLATE_LIST_TEST_CASE("the products of all k-points agree with one k-point at a time",
                        "[device][linear_algebra]", ScalarTypes) {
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
