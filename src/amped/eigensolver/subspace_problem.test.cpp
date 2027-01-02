// SPDX-License-Identifier: Apache-2.0
#include "amped/eigensolver/subspace_problem.hpp"

#include "amped/testing/helpers.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <concepts>
#include <limits>
#include <stdexcept>
#include <vector>

namespace amped::subspace_problem_test {

namespace {

constexpr int vectors_per_block = 4;
constexpr int blocks = 3;
constexpr int kpoints = 2;
/// As many coefficients as vectors: the vectors span everything, and the eigenvalues within
/// their space are all those of H.
constexpr int coefficients = vectors_per_block * blocks;

/// In hartree, above every eigenvalue of H.
constexpr double highest_energy = 10;

/// H is diagonal in these tests, with the elements 0.5, 1.0, 1.5 ...
template <typename Real>
AMPED_DEVICE_FUNCTION Real energy_of(int g) {
    return Real(0.5) * Real(g + 1);
}

template <typename S>
using Blocks = std::vector<CoefficientBlock<S>>;

/// Gives all products of the blocks to the problem.
template <typename S>
void set_products(LinearAlgebra& linear_algebra, const Blocks<S>& space,
                  SubspaceProblem<RealOf<S>>& problem) {
    const DenseMatrixBatch<S> products("products", vectors_per_block, vectors_per_block, kpoints);
    problem.start();
    for (int column = 0; column < blocks; ++column) {
        if (column > 0) problem.add_block(vectors_per_block);
        const CoefficientBlock<S>& block = space[column];
        const CoefficientBlock<S> h_block("h_block", kpoints, vectors_per_block, coefficients);
        for_each(
            "apply_h", extents(kpoints, vectors_per_block, coefficients),
            AMPED_KERNEL(int k, int i, int g) {
                h_block(k, i, g) = block(k, i, g) * energy_of<RealOf<S>>(g);
            });
        for (int row = 0; row <= column; ++row) {
            linear_algebra.overlap_each<S>(space[row], block, products);
            problem.set_overlaps(row, column, products);
            linear_algebra.overlap_each<S>(space[row], h_block, products);
            problem.set_hamiltonian(row, column, products);
        }
    }
}

LinearAlgebra linear_algebra_for_test() {
    return LinearAlgebra(
        LinearAlgebraShape{.max_dimension = coefficients, .max_matrices = kpoints});
}

}  // namespace

TEMPLATE_TEST_CASE("vectors that span everything give the eigenvectors of H", "[eigensolver]",
                   float, double) {
    using Real = TestType;
    using S = Complex<Real>;
    LinearAlgebra linear_algebra = linear_algebra_for_test();
    Blocks<S> space;
    for (int block = 0; block < blocks; ++block) {
        space.emplace_back("block", kpoints, vectors_per_block, coefficients);
        for (int k = 0; k < kpoints; ++k) {
            testing::fill_with_samples(bands_at(space.back(), k), 10 * block + k);
        }
        // Corrections become smaller and smaller as the bands converge.
        const CoefficientBlock<S> vectors = space.back();
        const auto size = static_cast<Real>(std::pow(1e-4, block));
        for_each(
            "shrink", extents(kpoints, vectors_per_block, coefficients),
            AMPED_KERNEL(int k, int i, int g) {
                // The added diagonal keeps the vectors well apart.
                if (g == block * vectors_per_block + i) vectors(k, i, g) += Real(3);
                vectors(k, i, g) *= size;
            });
    }
    SubspaceProblem<Real> problem(kpoints, vectors_per_block, blocks);
    set_products<S>(linear_algebra, space, problem);
    problem.solve(linear_algebra, highest_energy);

    // The energy added to the corrections (see unpack_scaled) shifts eigenvalues by this much.
    const Real tolerance = std::same_as<Real, float> ? Real(3e-3) : Real(1e-10);
    const auto eigenvalues = host_copy(problem.eigenvalues());
    for (int k = 0; k < kpoints; ++k) {
        for (int i = 0; i < coefficients; ++i) {
            CAPTURE(k, i, eigenvalues(i, k));
            REQUIRE(std::abs(eigenvalues(i, k) - energy_of<Real>(i)) < tolerance);
        }
    }

    // Eigenvector i is plane wave i, times a phase. Its H psi - e psi vanishes.
    const DenseMatrixBatch<S> part("part", vectors_per_block, vectors_per_block, kpoints);
    const CoefficientBlock<S> found("found", kpoints, vectors_per_block, coefficients);
    const CoefficientBlock<S> minus_scaled("minus_scaled", kpoints, vectors_per_block,
                                           coefficients);
    BandSelection all(vectors_per_block, kpoints);
    all.select_all();
    for (int block = 0; block < blocks; ++block) {
        problem.coefficients_of(block, all.selected(), part);
        linear_algebra.rotate_add_each<S>(space[block], part, found);
        problem.minus_energy_times_coefficients(block, all.selected(), part);
        linear_algebra.rotate_add_each<S>(space[block], part, minus_scaled);
    }
    const auto vectors = host_copy(found);
    const auto minus = host_copy(minus_scaled);
    for (int k = 0; k < kpoints; ++k) {
        for (int i = 0; i < vectors_per_block; ++i) {
            for (int g = 0; g < coefficients; ++g) {
                const Real expected = i == g ? Real(1) : Real(0);
                CAPTURE(k, i, g);
                REQUIRE(std::abs(Kokkos::abs(vectors(k, i, g)) - expected) < tolerance);
                REQUIRE(Kokkos::abs(minus(k, i, g) + energy_of<Real>(i) * vectors(k, i, g)) <
                        tolerance);
            }
        }
    }
}

TEMPLATE_TEST_CASE("vectors that vanish or repeat others do no harm", "[eigensolver]", float,
                   double) {
    using Real = TestType;
    using S = Complex<Real>;
    LinearAlgebra linear_algebra = linear_algebra_for_test();
    // The first block holds plane waves 0 to 3, the second 4 to 7, except for a vector that
    // is zero, and the third is the second again.
    Blocks<S> space;
    for (int block = 0; block < blocks; ++block) {
        space.emplace_back("block", kpoints, vectors_per_block, coefficients);
        const CoefficientBlock<S> vectors = space.back();
        const int first = vectors_per_block * (block == 0 ? 0 : 1);
        for_each(
            "plane_waves", extents(kpoints, vectors_per_block), AMPED_KERNEL(int k, int i) {
                if (block == 0 || i != 1) vectors(k, i, first + i) = S(1);
            });
    }
    SubspaceProblem<Real> problem(kpoints, vectors_per_block, blocks);
    set_products<S>(linear_algebra, space, problem);
    problem.solve(linear_algebra, highest_energy);

    const Real tolerance = std::same_as<Real, float> ? Real(1e-2) : Real(1e-9);
    const auto eigenvalues = host_copy(problem.eigenvalues());
    for (int k = 0; k < kpoints; ++k) {
        for (int i = 0; i < vectors_per_block; ++i) {
            CAPTURE(k, i, eigenvalues(i, k));
            REQUIRE(std::abs(eigenvalues(i, k) - energy_of<Real>(i)) < tolerance);
        }
    }
}

TEST_CASE("eigenvectors and residuals in single precision give energies to double",
          "[eigensolver][precision]") {
    // Two blocks: nearly eigenvectors, v_i = cos(a) |i> + sin(a) |i + 4>, and as corrections
    // |i + 4>, which makes them exact. H is diagonal.
    using S = Complex<float>;
    const double a = 1e-5;
    LinearAlgebra linear_algebra = linear_algebra_for_test();
    const CoefficientBlock<S> bands("bands", kpoints, vectors_per_block, coefficients);
    const CoefficientBlock<S> residuals("residuals", kpoints, vectors_per_block, coefficients);
    const CoefficientBlock<S> corrections("corrections", kpoints, vectors_per_block, coefficients);
    const CoefficientBlock<S> h_corrections("h", kpoints, vectors_per_block, coefficients);
    const VectorBatch<double> energies("energies", vectors_per_block, kpoints);
    for_each(
        "fill", extents(kpoints, vectors_per_block), AMPED_KERNEL(int k, int i) {
            const int j = i + vectors_per_block;
            const double c = Kokkos::cos(a);
            const double s = Kokkos::sin(a);
            const auto low = energy_of<double>(i);
            const auto high = energy_of<double>(j);
            const double energy = c * c * low + s * s * high;
            energies(i, k) = energy;
            bands(k, i, i) = S(static_cast<float>(c));
            bands(k, i, j) = S(static_cast<float>(s));
            residuals(k, i, i) = S(static_cast<float>(c * (low - energy)));
            residuals(k, i, j) = S(static_cast<float>(s * (high - energy)));
            corrections(k, i, j) = S(static_cast<float>(a));
            h_corrections(k, i, j) = S(static_cast<float>(a * high));
        });

    SubspaceProblem<double> problem(kpoints, vectors_per_block, 2,
                                    std::numeric_limits<float>::epsilon());
    problem.start_from_eigenvectors(energies);
    problem.add_block(vectors_per_block);
    const DenseMatrixBatch<S> products("products", vectors_per_block, vectors_per_block, kpoints);
    linear_algebra.overlap_each<S>(bands, corrections, products);
    problem.set_overlaps(0, 1, products);
    linear_algebra.overlap_each<S>(residuals, corrections, products);
    problem.set_hamiltonian(0, 1, products);
    linear_algebra.overlap_each<S>(corrections, corrections, products);
    problem.set_overlaps(1, 1, products);
    linear_algebra.overlap_each<S>(h_corrections, corrections, products);
    problem.set_hamiltonian(1, 1, products);
    problem.solve(linear_algebra, highest_energy);

    // The energies were wrong by 2e-10. The coefficient of the correction is -tan(a) / a.
    const DenseMatrixBatch<Complex<double>> part("part", vectors_per_block, vectors_per_block,
                                                 kpoints);
    BandSelection all(vectors_per_block, kpoints);
    all.select_all();
    problem.coefficients_of(1, all.selected(), part);
    const auto found = host_copy(problem.eigenvalues());
    const auto coefficient = host_copy(part);
    for (int k = 0; k < kpoints; ++k) {
        for (int i = 0; i < vectors_per_block; ++i) {
            CAPTURE(k, i, found(i, k), coefficient(i, i, k));
            REQUIRE(std::abs(found(i, k) - energy_of<double>(i)) < 1e-12);
            REQUIRE(std::abs(Kokkos::abs(coefficient(i, i, k)) - 1) < 2e-3);
        }
    }
}

TEST_CASE("coefficients are given for the selected bands only", "[eigensolver]") {
    LinearAlgebra linear_algebra = linear_algebra_for_test();
    using S = Complex<double>;
    Blocks<S> space;
    for (int block = 0; block < blocks; ++block) {
        space.emplace_back("block", kpoints, vectors_per_block, coefficients);
        for (int k = 0; k < kpoints; ++k) {
            testing::fill_with_samples(bands_at(space.back(), k), 10 * block + k);
        }
    }
    SubspaceProblem<double> problem(kpoints, vectors_per_block, blocks);
    set_products<S>(linear_algebra, space, problem);
    problem.solve(linear_algebra, highest_energy);

    BandSelection all(vectors_per_block, kpoints);
    all.select_all();
    BandSelection some(vectors_per_block, kpoints);
    some.select_all();
    const VectorBatch<int> finished("finished", vectors_per_block, kpoints);
    copy_from_host(std::vector<int>{1, 0, 1, 1}, vector_at(finished, 0));
    copy_from_host(std::vector<int>{0, 1, 1, 0}, vector_at(finished, 1));
    some.drop(finished);
    REQUIRE(some.slots() == 2);
    // The bands in the slots. Negative for an empty one.
    const std::vector<std::vector<int>> bands{{1, -1}, {0, 3}};

    const DenseMatrixBatch<S> whole("whole", vectors_per_block, vectors_per_block, kpoints);
    const DenseMatrixBatch<S> part("part", vectors_per_block, 2, kpoints);
    const auto require_matching_columns = [&] {
        const auto whole_host = host_copy(whole);
        const auto part_host = host_copy(part);
        for (int k = 0; k < kpoints; ++k) {
            for (int slot = 0; slot < 2; ++slot) {
                for (int i = 0; i < vectors_per_block; ++i) {
                    const int band = bands[k][slot];
                    CAPTURE(k, slot, i);
                    REQUIRE(part_host(i, slot, k) == (band < 0 ? S(0) : whole_host(i, band, k)));
                }
            }
        }
    };
    for (int block = 0; block < blocks; ++block) {
        problem.coefficients_of(block, all.selected(), whole);
        problem.coefficients_of(block, some.selected(), part);
        require_matching_columns();
        problem.minus_energy_times_coefficients(block, all.selected(), whole);
        problem.minus_energy_times_coefficients(block, some.selected(), part);
        require_matching_columns();
    }
}

TEST_CASE("blocks without room are refused", "[eigensolver]") {
    SubspaceProblem<double> problem(kpoints, vectors_per_block, 2);
    problem.start();
    REQUIRE_THROWS_AS(problem.add_block(vectors_per_block + 1), std::invalid_argument);
    problem.add_block(vectors_per_block - 1);
    REQUIRE_THROWS_AS(problem.add_block(2), std::invalid_argument);
}

}  // namespace amped::subspace_problem_test
