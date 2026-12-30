// SPDX-License-Identifier: Apache-2.0
#include "amped/eigensolver/chebyshev_solver.hpp"

#include "amped/device/allocation_counter.hpp"
#include "amped/hamiltonian/testing.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <numbers>
#include <vector>

namespace amped::chebyshev_solver_test {

namespace {

using System = testing::ModelSystem;

constexpr int band_count = 12;

/// The lowest bands are compared with the reference. The highest ones of the
/// block converge slowly by construction (see chebyshev_solver.hpp).
constexpr int compared_bands = 8;

/// A potential that varies along x, so that the eigenvectors are not plane waves.
Vector<double> model_potential(const System& system) {
    const int nx = system.basis.grid()[0];
    return testing::potential_by_plane(
        system, [&](int x) { return -0.5 + 0.3 * std::sin(2 * std::numbers::pi * x / nx); });
}

/// Sets block(k, i, i) = 1 in a block of zeros: band i is plane wave i.
void set_to_identity(const CoefficientBlock<Complex<double>>& block) {
    for_each(
        "set_to_identity", extents(block.extent(0), block.extent(1)),
        AMPED_KERNEL(int k, int i) { block(k, i, i) = Complex<double>(1); });
}

/// Moves the padding of a Hamiltonian matrix out of the way: plane waves from
/// `count` on do not exist, and get an energy far above every real eigenvalue.
void lift_padding(const DenseMatrix<Complex<double>>& matrix, int count) {
    for_each(
        "lift_padding", extents(matrix.extent(0)), AMPED_KERNEL(int g) {
            if (g >= count) matrix(g, g) = Complex<double>(1e4);
        });
}

/// Every eigenvalue of the Hamiltonian at each k-point, in ascending order,
/// from the full matrix: H is applied to every plane wave in turn and the
/// result diagonalized. Independent of the iterative solver.
std::vector<std::vector<double>> dense_eigenvalues(const System& system,
                                                   const Vector<double>& potential) {
    using S = Complex<double>;
    const int size = system.basis.size();
    const int kpoints = system.kpoints.count();
    Workspace<double> workspace(testing::shape_for(system, size, 8));
    LinearAlgebra linear_algebra(size);
    const Hamiltonian<double> hamiltonian(system.basis, system.projectors, potential, workspace,
                                          linear_algebra);

    CoefficientBlock<S> identity("identity", kpoints, size, size);
    CoefficientBlock<S> columns("columns", kpoints, size, size);
    set_to_identity(identity);
    hamiltonian.apply(identity, columns);

    DenseMatrix<S> matrix("matrix", size, size);
    Vector<double> values("values", size);
    std::vector<std::vector<double>> eigenvalues;
    for (int k = 0; k < kpoints; ++k) {
        const int count = system.basis.counts()[k];
        linear_algebra.overlap<S>(bands_at(identity, k), bands_at(columns, k), matrix);
        lift_padding(matrix, count);
        linear_algebra.hermitian_eigensolve<S>(matrix, values);
        const auto host = host_copy(values);
        eigenvalues.emplace_back(host.data(), host.data() + count);
    }
    return eigenvalues;
}

/// Everything a solver needs, for `band_count` bands of the model system.
template <typename Real>
struct Setup {
    const System& system;
    Vector<double> potential = model_potential(system);
    Workspace<Real> workspace{testing::shape_for(system, band_count, 4)};
    LinearAlgebra linear_algebra{
        LinearAlgebraShape{.max_dimension = band_count, .max_matrices = system.kpoints.count()}};
    Hamiltonian<Real> hamiltonian{system.basis, system.projectors, potential, workspace,
                                  linear_algebra};
    CoefficientBlock<Complex<Real>> psi = testing::sample_bands<Real>(system, band_count, 1);
    VectorBatch<Real> eigenvalues{"eigenvalues", band_count,
                                  static_cast<std::size_t>(system.kpoints.count())};
};

/// The largest deviation of the overlap matrix of the bands from the identity.
template <typename Real>
Real deviation_from_orthonormal(LinearAlgebra& linear_algebra,
                                const CoefficientBlock<Complex<Real>>& psi) {
    using S = Complex<Real>;
    DenseMatrix<S> overlap("overlap", psi.extent(1), psi.extent(1));
    Real largest = 0;
    for (int k = 0; k < static_cast<int>(psi.extent(0)); ++k) {
        linear_algebra.overlap<S>(bands_at(psi, k), bands_at(psi, k), overlap);
        const auto host = host_copy(overlap);
        for (std::size_t i = 0; i < host.extent(0); ++i) {
            for (std::size_t j = 0; j < host.extent(1); ++j) {
                const S expected(i == j ? Real(1) : Real(0));
                largest = std::max(largest, Kokkos::abs(host(i, j) - expected));
            }
        }
    }
    return largest;
}

}  // namespace

TEMPLATE_TEST_CASE("the spectrum bound lies above the largest eigenvalue", "[eigensolver]", float,
                   double) {
    using Real = TestType;
    const System system;
    Setup<Real> setup{system};
    double largest = 0;
    for (const auto& values : dense_eigenvalues(system, setup.potential)) {
        largest = std::max(largest, values.back());
    }

    SpectrumBound<Real> bound(system.kpoints.count(), system.basis.size());
    for (const int steps : {1, 4, 10}) {
        const double upper = bound.upper_bound(setup.hamiltonian, steps);
        CAPTURE(steps, upper, largest);
        REQUIRE(upper >= largest);
        // Safe, but not so loose that the filter would lose its strength.
        REQUIRE(upper < 3 * largest);
    }
}

TEMPLATE_TEST_CASE("both ways of orthonormalizing give orthonormal bands", "[eigensolver]", float,
                   double) {
    using Real = TestType;
    const System system;
    const Real tolerance = std::same_as<Real, float> ? Real(2e-3) : Real(1e-9);

    for (const auto method : {OrthonormalizeBy::triangular_solve, OrthonormalizeBy::product}) {
        Setup<Real> setup{system};
        orthonormalize(setup.linear_algebra, setup.workspace, method, ProductPrecision::native,
                       setup.psi);
        REQUIRE(deviation_from_orthonormal(setup.linear_algebra, setup.psi) < tolerance);
    }
}

TEMPLATE_TEST_CASE("the eigenvalues agree with diagonalizing the full matrix", "[eigensolver]",
                   float, double) {
    using Real = TestType;
    const System system;
    const double tolerance = std::same_as<Real, float> ? 5e-4 : 1e-8;

    // An even and an odd degree: the result ends in different memory.
    for (const int degree : {10, 7}) {
        Setup<Real> setup{system};
        const auto reference = dense_eigenvalues(system, setup.potential);
        ChebyshevSolver<Real> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra,
                                     ChebyshevOptions{.degree = degree});

        const double first_residual = solver.prepare(setup.psi, setup.eigenvalues);
        double residual = first_residual;
        for (int iteration = 0; iteration < 40; ++iteration) {
            residual = solver.iterate(setup.psi, setup.eigenvalues);
        }

        CAPTURE(degree, first_residual, residual);
        REQUIRE(residual < 1e-2 * first_residual);
        REQUIRE(deviation_from_orthonormal(setup.linear_algebra, setup.psi) < 1e-3);
        const auto eigenvalues = host_copy(setup.eigenvalues);
        for (int k = 0; k < system.kpoints.count(); ++k) {
            for (int band = 0; band < compared_bands; ++band) {
                CAPTURE(k, band, eigenvalues(band, k), reference[k][band]);
                REQUIRE(std::abs(eigenvalues(band, k) - reference[k][band]) < tolerance);
            }
        }
    }
}

TEMPLATE_TEST_CASE("the residual falls from one iteration to the next", "[eigensolver]", float,
                   double) {
    using Real = TestType;
    const System system;
    Setup<Real> setup{system};
    ChebyshevSolver<Real> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra);

    double residual = solver.prepare(setup.psi, setup.eigenvalues);
    for (int iteration = 0; iteration < 4; ++iteration) {
        const double next = solver.iterate(setup.psi, setup.eigenvalues);
        CAPTURE(iteration, residual, next);
        REQUIRE(next < residual);
        residual = next;
    }
}

TEMPLATE_TEST_CASE("an iteration does not allocate or copy", "[eigensolver]", float, double) {
    using Real = TestType;
    const System system;
    Setup<Real> setup{system};
    ChebyshevSolver<Real> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra);
    solver.prepare(setup.psi, setup.eigenvalues);

    AllocationCounter counter;
    for (int repetition = 0; repetition < 3; ++repetition) {
        solver.refresh_upper_bound();
        solver.iterate(setup.psi, setup.eigenvalues);
    }

    REQUIRE(counter.allocations() == 0);
    REQUIRE(counter.deep_copies() == 0);
}

}  // namespace amped::chebyshev_solver_test
