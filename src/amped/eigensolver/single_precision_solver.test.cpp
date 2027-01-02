// SPDX-License-Identifier: Apache-2.0
#include "amped/eigensolver/single_precision_solver.hpp"

#include "amped/device/allocation_counter.hpp"
#include "amped/hamiltonian/testing.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace amped::single_precision_solver_test {

using Catch::Approx;

namespace {

using System = testing::ModelSystem;
using Block = CoefficientBlock<Complex<double>>;

constexpr int band_count = 12;
constexpr FilterInterval interval{.damped_from = 1.0, .damped_to = 15.0, .lowest = -1.0};

/// A Hamiltonian in double precision and the solver in single that shares its scratch.
struct Setup {
    System system;
    Vector<double> potential =
        testing::potential_by_plane(system, [](int x) { return -0.5 + 0.1 * (x % 3); });
    Workspace<double> workspace{testing::shape_for(system, band_count, 4)};
    LinearAlgebra linear_algebra{
        LinearAlgebraShape{.max_dimension = band_count, .max_matrices = system.kpoints.count()}};
    Hamiltonian<double> hamiltonian{system.basis, system.projectors, potential, workspace,
                                    linear_algebra};
    SinglePrecisionSolver single{system.basis,   system.projectors,   potential, workspace,
                                 linear_algebra, BandSolverOptions{}, band_count};
};

/// The largest difference between two blocks, and the largest value of the second.
std::pair<double, double> difference_and_size(const Block& a, const Block& b) {
    const auto left = host_copy(a);
    const auto right = host_copy(b);
    double difference = 0;
    double size = 0;
    for (std::size_t i = 0; i < left.size(); ++i) {
        difference = std::max(difference, Kokkos::abs(left.data()[i] - right.data()[i]));
        size = std::max(size, Kokkos::abs(right.data()[i]));
    }
    return {difference, size};
}

}  // namespace

TEST_CASE("the filter in single precision gives that in double", "[eigensolver][precision]") {
    Setup setup;
    // An even and an odd degree: the result ends in different memory.
    for (const int degree : {6, 5}) {
        auto expected = testing::sample_bands<double>(setup.system, band_count, 1);
        chebyshev_filter(setup.hamiltonian, interval, degree, setup.workspace, expected);

        const auto psi = testing::sample_bands<double>(setup.system, band_count, 1);
        const AllocationCounter counter;
        setup.single.filter(interval, degree, psi);
        REQUIRE(counter.allocations() == 0);
        REQUIRE(counter.deep_copies() == 0);

        const auto [difference, size] = difference_and_size(psi, expected);
        CAPTURE(degree, difference, size);
        REQUIRE(difference < 1e-5 * size);
        // It was single precision that did it.
        REQUIRE(difference > 1e-9 * size);
    }
}

TEST_CASE("the filter in single precision follows the potential", "[eigensolver][precision]") {
    Setup setup;
    auto before = testing::sample_bands<double>(setup.system, band_count, 1);
    setup.single.filter(interval, 4, before);
    Kokkos::deep_copy(setup.potential, 0.7);

    auto expected = testing::sample_bands<double>(setup.system, band_count, 1);
    chebyshev_filter(setup.hamiltonian, interval, 4, setup.workspace, expected);
    const auto psi = testing::sample_bands<double>(setup.system, band_count, 1);
    setup.single.filter(interval, 4, psi);
    const auto [difference, size] = difference_and_size(psi, expected);
    REQUIRE(difference < 1e-5 * size);
    REQUIRE(difference_and_size(before, expected).first > 1e-3 * size);
}

TEST_CASE("the residual counts each band with its weight", "[eigensolver]") {
    // One plane wave, H psi = 0 and psi = 1: the residual of a band is its eigenvalue.
    const Block psi("psi", 2, 2, 1);
    const Block h_psi("h_psi", 2, 2, 1);
    Kokkos::deep_copy(psi, Complex<double>(1));
    const VectorBatch<double> eigenvalues("eigenvalues", 2, 2);
    copy_from_host(std::vector<double>{1, 10}, vector_at(eigenvalues, 0));
    copy_from_host(std::vector<double>{2, 20}, vector_at(eigenvalues, 1));
    const VectorBatch<double> weights("weights", 2, 2);
    copy_from_host(std::vector<double>{3, 0}, vector_at(weights, 0));
    copy_from_host(std::vector<double>{1, 0}, vector_at(weights, 1));

    REQUIRE(weighted_residual(h_psi, psi, eigenvalues, weights) ==
            Approx(std::sqrt((3 * 1 + 1 * 4) / 4.0)));
    REQUIRE(weighted_residual(h_psi, psi, eigenvalues, {}) ==
            Approx(std::sqrt((1 + 100 + 4 + 400) / 4.0)));
}

TEST_CASE("blocks of different shape are not converted", "[eigensolver][precision]") {
    const Block psi("psi", 2, 3, 4);
    const CoefficientBlock<Complex<float>> fewer_bands("single", 2, 2, 4);
    REQUIRE_THROWS_AS(convert(psi, fewer_bands), std::invalid_argument);
    const VectorBatch<float> values("single", 3, 2);
    const VectorBatch<double> more_values("double", 3, 3);
    REQUIRE_THROWS_AS(convert(values, more_values), std::invalid_argument);
}

}  // namespace amped::single_precision_solver_test
