// SPDX-License-Identifier: Apache-2.0
//
// The two dense steps every block eigensolver shares: orthonormalizing the
// bands, and the Rayleigh-Ritz step that turns a block spanning the right
// space into the best eigenvectors and eigenvalues within it.
//
// Both work on all k-points: the small matrices of all k-points are factorized
// or diagonalized in one batched call.
#pragma once

#include "amped/eigensolver/block_operations.hpp"
#include "amped/hamiltonian/hamiltonian.hpp"

#include <cmath>

namespace amped {

/// How the bands are multiplied by the inverse Cholesky factor.
enum class OrthonormalizeBy {
    /// A triangular solve, in place. The faster way in single precision.
    triangular_solve,
    /// A matrix product with the inverted factor. The faster way in double
    /// precision with emulated products and a hundred bands or more, because
    /// the product can be emulated and the solve cannot (docs/performance.md).
    product,
};

/// Makes the bands of every k-point orthonormal without changing the space
/// they span: psi <- psi R^{-1}, with R the Cholesky factor of the overlap
/// matrix psi^H psi.
///
/// Borrows a batch of band matrices and, for OrthonormalizeBy::product, a
/// wavefunction-sized block with which the handle `psi` is then exchanged.
template <RealScalar Real>
void orthonormalize(LinearAlgebra& linear_algebra, Workspace<Real>& workspace,
                    OrthonormalizeBy method, ProductPrecision precision,
                    CoefficientBlock<Complex<Real>>& psi) {
    using S = Complex<Real>;
    const int kpoints = static_cast<int>(psi.extent(0));
    const auto overlaps = workspace.band_matrices.borrow();
    const auto& factors = overlaps.view();

    linear_algebra.overlap_each<S>(psi, psi, factors, precision);
    linear_algebra.cholesky_each<S>(factors);

    if (method == OrthonormalizeBy::triangular_solve) {
        for (int k = 0; k < kpoints; ++k) {
            linear_algebra.solve_upper_triangular<S>(matrix_at(factors, k), bands_at(psi, k));
        }
        return;
    }
    const auto rotated = workspace.coefficient_blocks.borrow();
    for (int k = 0; k < kpoints; ++k) {
        linear_algebra.invert_upper_triangular<S>(matrix_at(factors, k));
    }
    linear_algebra.rotate_each<S>(psi, factors, rotated.view(), precision);
    rotated.exchange(psi);
}

/// The Rayleigh-Ritz step, for orthonormal bands.
///
/// Diagonalizes the Hamiltonian within the space the bands span: with the
/// subspace matrix psi^H H psi = Q diag(eigenvalues) Q^H, the bands become
/// psi Q. On return the bands of each k-point are ordered by eigenvalue and
/// `eigenvalues`, indexed (band, k-point), holds the eigenvalues in hartree.
///
/// Returns the root-mean-square residual per band, the norm of
/// H psi - eigenvalue * psi averaged over all bands and k-points, in hartree.
/// It is zero when the bands are exact eigenvectors.
///
/// Borrows a batch of band matrices and two wavefunction-sized blocks. The
/// handle `psi` is exchanged with scratch.
template <RealScalar Real>
double rayleigh_ritz(const Hamiltonian<Real>& hamiltonian, LinearAlgebra& linear_algebra,
                     Workspace<Real>& workspace, ProductPrecision precision,
                     CoefficientBlock<Complex<Real>>& psi, const VectorBatch<Real>& eigenvalues) {
    using S = Complex<Real>;
    const auto h_psi_scratch = workspace.coefficient_blocks.borrow();
    const auto subspace = workspace.band_matrices.borrow();
    const auto& h_psi = h_psi_scratch.view();
    const auto& rotations = subspace.view();

    hamiltonian.apply(psi, h_psi);
    linear_algebra.overlap_each<S>(psi, h_psi, rotations, precision);
    linear_algebra.hermitian_eigensolve_each<S>(rotations, eigenvalues);

    // Rotate the bands into scratch and trade handles. The scratch block then
    // holds the old bands, which are no longer needed, and takes the rotated
    // H psi: that saves applying H again for the residual.
    const auto spare = workspace.coefficient_blocks.borrow();
    linear_algebra.rotate_each<S>(psi, rotations, spare.view(), precision);
    spare.exchange(psi);
    const auto& rotated_h_psi = spare.view();
    linear_algebra.rotate_each<S>(h_psi, rotations, rotated_h_psi, precision);
    const auto band_count = static_cast<double>(psi.extent(0) * psi.extent(1));
    return std::sqrt(squared_residual(rotated_h_psi, psi, eigenvalues) / band_count);
}

}  // namespace amped
