// SPDX-License-Identifier: Apache-2.0
#include "amped/eigensolver/chebyshev_solver.hpp"

#include "amped/device/allocation_counter.hpp"
#include "amped/hamiltonian/testing.hpp"

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cmath>
#include <numbers>
#include <stdexcept>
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

/// Fills a batch of vectors from host values, one list per k-point.
void copy_columns(const std::vector<std::vector<double>>& columns,
                  const VectorBatch<double>& batch) {
    for (std::size_t k = 0; k < columns.size(); ++k) {
        copy_from_host(columns[k], vector_at(batch, static_cast<int>(k)));
    }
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
    Setup<Real> setup{.system = system};
    double largest = 0;
    for (const auto& values : dense_eigenvalues(system, setup.potential)) {
        largest = std::max(largest, values.back());
    }

    for (const int steps : {2, 4, 6, 10, 20}) {
        const double upper = spectrum_upper_bound(setup.hamiltonian, steps, setup.workspace);
        CAPTURE(steps, upper, largest);
        REQUIRE(upper >= largest);
        // Safe, but not so loose that the filter would lose its strength.
        REQUIRE(upper < 1.12 * largest);
    }
}

TEST_CASE("the top of a tridiagonal matrix is found", "[eigensolver]") {
    // Zeros on the diagonal and ones beside it: the largest eigenvalue of the n x n matrix is
    // 2 cos(pi / (n + 1)), and the components of its eigenvector are proportional to
    // sin(j pi / (n + 1)).
    for (const int n : {1, 2, 3, 12, 40}) {
        CAPTURE(n);
        const detail::Tridiagonal matrix{.diagonal = std::vector<double>(n, 0.0),
                                         .off_diagonal = std::vector<double>(n, 1.0)};
        const double angle = std::numbers::pi / (n + 1);
        const double top = detail::largest_eigenvalue(matrix);
        REQUIRE(std::abs(top - 2 * std::cos(angle)) < 1e-13);
        const double last = std::sqrt(2.0 / (n + 1)) * std::sin(n * angle);
        REQUIRE(std::abs(detail::last_component(matrix, top) - last) < 1e-10);
    }
}

/// The Chebyshev polynomial of the first kind, T_n(x), for any x.
double chebyshev_polynomial(int n, double x) {
    if (std::abs(x) <= 1) return std::cos(n * std::acos(x));
    const double value = std::cosh(n * std::acosh(std::abs(x)));
    return x < 0 && n % 2 == 1 ? -value : value;
}

TEST_CASE("the degree is lowered until the filter is weak enough", "[eigensolver]") {
    // The lowest state lies at -3 on the scale where the damped interval is -1 to 1, and
    // T_1, T_2, T_3 and T_4 are 3, 17, 99 and 577 in size there.
    const FilterInterval interval{.damped_from = 2, .damped_to = 4, .lowest = 0};
    REQUIRE(degree_within(interval, 10, 100) == 3);
    REQUIRE(degree_within(interval, 10, 98) == 2);
    REQUIRE(degree_within(interval, 2, 100) == 2);
    REQUIRE(degree_within(interval, 10, 1) == 1);
}

TEST_CASE("the filter multiplies each eigenvector by the scaled Chebyshev polynomial",
          "[eigensolver]") {
    const System system;
    Setup<double> setup{.system = system};
    ChebyshevSolver<double> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra);
    solver.prepare(setup.psi, setup.eigenvalues);
    for (int iteration = 0; iteration < 40; ++iteration) {
        solver.iterate(setup.psi, setup.eigenvalues);
    }
    const auto energy = host_copy(setup.eigenvalues);
    const auto before = host_copy(setup.psi);

    // The damped interval covers some of the bands, so that both sides are seen. At an odd
    // degree the result ends in the memory of the scratch block.
    const int degree = GENERATE(1, 2, 3, 7, 10);
    const FilterInterval interval{.damped_from = (energy(3, 0) + energy(4, 0)) / 2,
                                  .damped_to = 12.0,
                                  .lowest = energy(0, 0) - 0.1};
    chebyshev_filter(setup.hamiltonian, interval, degree, setup.workspace, setup.psi);

    const auto after = host_copy(setup.psi);
    const double half_width = (interval.damped_to - interval.damped_from) / 2;
    const double centre = (interval.damped_to + interval.damped_from) / 2;
    const auto polynomial = [&](double e) {
        return chebyshev_polynomial(degree, (e - centre) / half_width) /
               chebyshev_polynomial(degree, (interval.lowest - centre) / half_width);
    };
    // At the edge of the interval the unscaled polynomial is one.
    REQUIRE(std::abs(filter_amplification(interval, degree) *
                         std::abs(polynomial(interval.damped_from)) -
                     1) < 1e-12);

    for (int k = 0; k < system.kpoints.count(); ++k) {
        for (int band = 0; band < compared_bands; ++band) {
            Complex<double> projection(0);
            for (int g = 0; g < system.basis.size(); ++g) {
                projection += Kokkos::conj(before(k, band, g)) * after(k, band, g);
            }
            CAPTURE(degree, k, band, energy(band, k));
            REQUIRE(std::abs(projection.real() - polynomial(energy(band, k))) < 1e-10);
            REQUIRE(std::abs(projection.imag()) < 1e-10);
        }
    }
}

TEST_CASE("the residual is the distance of the bands from eigenvectors", "[eigensolver]") {
    const System system;
    Setup<double> setup{.system = system};
    ChebyshevSolver<double> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra);
    const double residual = solver.prepare(setup.psi, setup.eigenvalues);

    const CoefficientBlock<Complex<double>> h_psi("h_psi", setup.psi.extent(0), setup.psi.extent(1),
                                                  setup.psi.extent(2));
    setup.hamiltonian.apply(setup.psi, h_psi);
    const auto psi = host_copy(setup.psi);
    const auto h = host_copy(h_psi);
    const auto energy = host_copy(setup.eigenvalues);
    double sum = 0;
    for (int k = 0; k < system.kpoints.count(); ++k) {
        for (int band = 0; band < band_count; ++band) {
            for (int g = 0; g < system.basis.size(); ++g) {
                const double r = Kokkos::abs(h(k, band, g) - energy(band, k) * psi(k, band, g));
                sum += r * r;
            }
        }
    }
    const double expected = std::sqrt(sum / (system.kpoints.count() * band_count));
    REQUIRE(std::abs(residual - expected) < 1e-10 * expected);
}

TEST_CASE("the range of eigenvalues covers all bands and k-points", "[eigensolver]") {
    const VectorBatch<double> eigenvalues("eigenvalues", 2, 3);
    copy_columns({{0.5, 0.7}, {-0.3, 0.1}, {0.2, 0.9}}, eigenvalues);
    const auto [smallest, largest] = detail::range_of(eigenvalues);
    REQUIRE(smallest == -0.3);
    REQUIRE(largest == 0.9);
}

TEMPLATE_TEST_CASE("bands can start from noise, padding included", "[eigensolver]", float, double) {
    using Real = TestType;
    // The two k-points have different numbers of plane waves. Noise left in the padding
    // would turn up as eigenvalues of zero.
    const System system;
    REQUIRE(system.basis.counts()[0] != system.basis.counts()[1]);
    Setup<Real> setup{.system = system};
    fill_with_noise(setup.psi);
    ChebyshevSolver<Real> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra);
    solver.prepare(setup.psi, setup.eigenvalues);
    for (int iteration = 0; iteration < 40; ++iteration) {
        solver.iterate(setup.psi, setup.eigenvalues);
    }

    const auto reference = dense_eigenvalues(system, setup.potential);
    const auto eigenvalues = host_copy(setup.eigenvalues);
    const double tolerance = std::same_as<Real, float> ? 5e-4 : 1e-8;
    for (int k = 0; k < system.kpoints.count(); ++k) {
        for (int band = 0; band < compared_bands; ++band) {
            CAPTURE(k, band, eigenvalues(band, k), reference[k][band]);
            REQUIRE(std::abs(eigenvalues(band, k) - reference[k][band]) < tolerance);
        }
    }
}

TEST_CASE("bands that the solver cannot work on are refused", "[eigensolver]") {
    const System system;
    Setup<double> setup{.system = system};
    ChebyshevSolver<double> solver(setup.hamiltonian, setup.workspace, setup.linear_algebra);
    {
        // The other handle would be left with scratch memory.
        const CoefficientBlock<Complex<double>> second_handle = setup.psi;
        REQUIRE_THROWS_AS(solver.prepare(setup.psi, setup.eigenvalues), std::invalid_argument);
        REQUIRE(second_handle.data() == setup.psi.data());
    }
    CoefficientBlock<Complex<double>> one_band("one_band", system.kpoints.count(), 1,
                                               system.basis.size());
    REQUIRE_THROWS_AS(solver.prepare(one_band, setup.eigenvalues), std::invalid_argument);
}

TEMPLATE_TEST_CASE("both ways of orthonormalizing give orthonormal bands", "[eigensolver]", float,
                   double) {
    using Real = TestType;
    const System system;
    const Real tolerance = std::same_as<Real, float> ? Real(2e-3) : Real(1e-9);

    for (const auto method : {OrthonormalizeBy::triangular_solve, OrthonormalizeBy::product}) {
        Setup<Real> setup{.system = system};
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
        Setup<Real> setup{.system = system};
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

TEST_CASE("emulated products give the bands of native ones", "[eigensolver]") {
    // Enough plane waves and bands for the products of bands to be emulated.
    const int many_bands = 100;
    const System system(25.0);
    REQUIRE(system.basis.size() >= 2000);
    const LinearAlgebraShape shape{
        .max_dimension = many_bands,
        .max_matrices = system.kpoints.count(),
        .emulation_workspace_bytes = emulation_workspace_for(many_bands, many_bands)};
    LinearAlgebra linear_algebra(shape);
    if (!linear_algebra.can_emulate()) SKIP("this hardware does not gain by emulated products");

    const Vector<double> potential = model_potential(system);
    Workspace<double> workspace(testing::shape_for(system, many_bands, 8));
    // Degree 4 takes the emulated product to orthonormalize, 20 the triangular solve.
    const int degree = GENERATE(4, 20);
    const auto eigenvalues_with = [&](ProductPrecision products) {
        const Hamiltonian<double> hamiltonian(system.basis, system.projectors, potential, workspace,
                                              linear_algebra, products);
        const ChebyshevOptions options{.degree = degree,
                                       .product_orthonormalization_from = many_bands};
        ChebyshevSolver<double> solver(hamiltonian, workspace, linear_algebra, options, products);
        auto psi = testing::sample_bands<double>(system, many_bands, 1);
        const VectorBatch<double> eigenvalues("eigenvalues", many_bands, system.kpoints.count());
        solver.prepare(psi, eigenvalues);
        for (int iteration = 0; iteration < 3; ++iteration) solver.iterate(psi, eigenvalues);
        REQUIRE(deviation_from_orthonormal(linear_algebra, psi) < 1e-12);
        return host_copy(eigenvalues);
    };
    const auto native = eigenvalues_with(ProductPrecision::native);
    const auto emulated = eigenvalues_with(ProductPrecision::emulated);
    for (int k = 0; k < system.kpoints.count(); ++k) {
        for (int band = 0; band < many_bands; ++band) {
            CAPTURE(degree, k, band);
            REQUIRE(std::abs(native(band, k) - emulated(band, k)) < 1e-9);
        }
    }
}

TEMPLATE_TEST_CASE("the residual falls from one iteration to the next", "[eigensolver]", float,
                   double) {
    using Real = TestType;
    const System system;
    Setup<Real> setup{.system = system};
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
    Setup<Real> setup{.system = system};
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
