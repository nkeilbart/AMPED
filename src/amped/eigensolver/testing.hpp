// SPDX-License-Identifier: Apache-2.0
//
// What the tests of the eigensolvers share: the model system in a potential, and its
// eigenvalues from the full matrix.
#pragma once

#include "amped/device/linear_algebra.hpp"
#include "amped/hamiltonian/hamiltonian.hpp"
#include "amped/hamiltonian/testing.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace amped::testing {

/// A potential that varies along x, so that the eigenvectors are not plane waves.
inline Vector<double> model_potential(const ModelSystem& system) {
    const int nx = system.basis.grid()[0];
    return potential_by_plane(
        system, [&](int x) { return -0.5 + 0.3 * std::sin(2 * std::numbers::pi * x / nx); });
}

/// Sets block(k, i, i) = 1 in a block of zeros: band i is plane wave i.
inline void set_to_identity(const CoefficientBlock<Complex<double>>& block) {
    for_each(
        "set_to_identity", extents(block.extent(0), block.extent(1)),
        AMPED_KERNEL(int k, int i) { block(k, i, i) = Complex<double>(1); });
}

/// Moves the padding of a Hamiltonian matrix out of the way: plane waves from
/// `count` on do not exist, and get an energy far above every real eigenvalue.
inline void lift_padding(const DenseMatrix<Complex<double>>& matrix, int count) {
    for_each(
        "lift_padding", extents(matrix.extent(0)), AMPED_KERNEL(int g) {
            if (g >= count) matrix(g, g) = Complex<double>(1e4);
        });
}

/// Fills a batch of vectors from host values, one list per k-point.
inline void copy_columns(const std::vector<std::vector<double>>& columns,
                         const VectorBatch<double>& batch) {
    for (std::size_t k = 0; k < columns.size(); ++k) {
        copy_from_host(columns[k], vector_at(batch, static_cast<int>(k)));
    }
}

/// Every eigenvalue of the Hamiltonian at each k-point, in ascending order,
/// from the full matrix: H is applied to every plane wave in turn and the
/// result diagonalized. Independent of the iterative solver.
inline std::vector<std::vector<double>> dense_eigenvalues(const ModelSystem& system,
                                                          const Vector<double>& potential) {
    using S = Complex<double>;
    const int size = system.basis.size();
    const int kpoints = system.kpoints.count();
    Workspace<double> workspace(shape_for(system, size, 8));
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
struct SolverSetup {
    const ModelSystem& system;
    int band_count;
    /// What the solver needs (see make_band_solver.hpp).
    int scratch_blocks = 2;
    int matrix_dimension = band_count;
    Vector<double> potential = model_potential(system);
    Workspace<Real> workspace{shape_with_blocks()};
    LinearAlgebra linear_algebra{LinearAlgebraShape{.max_dimension = matrix_dimension,
                                                    .max_matrices = system.kpoints.count()}};
    Hamiltonian<Real> hamiltonian{system.basis, system.projectors, potential, workspace,
                                  linear_algebra};
    CoefficientBlock<Complex<Real>> psi = sample_bands<Real>(system, band_count, 1);
    VectorBatch<Real> eigenvalues{"eigenvalues", static_cast<std::size_t>(band_count),
                                  static_cast<std::size_t>(system.kpoints.count())};

private:
    [[nodiscard]] WorkspaceShape shape_with_blocks() const {
        WorkspaceShape shape = shape_for(system, band_count, 4);
        shape.coefficient_blocks = scratch_blocks;
        return shape;
    }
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

}  // namespace amped::testing
