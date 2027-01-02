// SPDX-License-Identifier: Apache-2.0
//
// The eigenproblem of H within a space spanned by several blocks of vectors, which need not
// be orthonormal:
//     A c = e G c,   G = V^H V,   A = V^H H V,
// with V the vectors of all blocks side by side. The best approximations to the lowest
// eigenvectors of H within the space are V c.
//
// With G = R^H R (Cholesky) and X = R^{-1}, it becomes the ordinary eigenproblem of X^H A X.
// The vectors themselves need not be orthonormalized for that, which would take several
// products with whole blocks. Their norms may differ by many orders of magnitude: every
// vector is scaled to norm one in the small matrices.
//
// G and A share one array. Both are Hermitian, so the upper triangle holds G and the lower
// one A, with the diagonal of A apart. All matrices exist once per k-point.
#pragma once

#include "amped/device/linear_algebra.hpp"
#include "amped/device/parallel.hpp"

#include <array>
#include <limits>
#include <string>

namespace amped {

namespace detail {

/// Puts `overlaps`, the products of block `row` with block `column`, into G.
template <RealScalar Real>
void store_overlaps(const DenseMatrixBatch<Complex<Real>>& overlaps, int row, int column,
                    const DenseMatrixBatch<Complex<Real>>& products) {
    const int n = static_cast<int>(overlaps.extent(0));
    for_each(
        "store_overlaps", extents(n, n, overlaps.extent(2)), AMPED_KERNEL(int i, int j, int k) {
            if (row < column || i <= j) {
                products(row * n + i, column * n + j, k) = overlaps(i, j, k);
            }
        });
}

/// Puts `elements`, those of H between block `row` and block `column`, into A.
template <RealScalar Real>
void store_hamiltonian(const DenseMatrixBatch<Complex<Real>>& elements, int row, int column,
                       const DenseMatrixBatch<Complex<Real>>& products,
                       const VectorBatch<Real>& diagonal) {
    const int n = static_cast<int>(elements.extent(0));
    for_each(
        "store_hamiltonian", extents(n, n, elements.extent(2)), AMPED_KERNEL(int i, int j, int k) {
            if (row < column || i < j) {
                products(column * n + j, row * n + i, k) = Kokkos::conj(elements(i, j, k));
            } else if (i == j) {
                diagonal(row * n + i, k) = elements(i, i, k).real();
            }
        });
}

/// scale = 1 / norm of each vector. Zero for a vector that vanishes.
template <RealScalar Real>
void find_scales(const DenseMatrixBatch<Complex<Real>>& products, const VectorBatch<Real>& scale) {
    for_each(
        "find_scales", extents(scale.extent(0), scale.extent(1)), AMPED_KERNEL(int i, int k) {
            const Real square = products(i, i, k).real();
            scale(i, k) = square > 0 ? 1 / Kokkos::sqrt(square) : Real(0);
        });
}

/// Unpacks G and A of the scaled vectors, as far as the size of `gram` goes. Of G only the
/// upper triangle is written. `highest_energy` is an energy above every eigenvalue of H.
template <RealScalar Real>
void unpack_scaled(const DenseMatrixBatch<Complex<Real>>& products,
                   const VectorBatch<Real>& diagonal, const VectorBatch<Real>& scale, int bands,
                   Real highest_energy, const DenseMatrixBatch<Complex<Real>>& gram,
                   const DenseMatrixBatch<Complex<Real>>& hamiltonian) {
    // Corrections can be linearly dependent up to rounding. The factorization then still
    // succeeds if their norms are taken to be larger by more than the rounding error. What is
    // added to the norm gets the highest energy there is: a combination of vectors that cancels
    // consists of nothing else, and must not turn up among the lowest eigenvectors.
    const Real slack = 1000 * std::numeric_limits<Real>::epsilon();
    for_each(
        "unpack_scaled", extents(gram.extent(0), gram.extent(1), gram.extent(2)),
        AMPED_KERNEL(int i, int j, int k) {
            const Real factor = scale(i, k) * scale(j, k);
            if (i < j) {
                gram(i, j, k) = products(i, j, k) * factor;
                hamiltonian(i, j, k) = Kokkos::conj(products(j, i, k)) * factor;
            } else if (i > j) {
                hamiltonian(i, j, k) = products(i, j, k) * factor;
            } else {
                const Real added = i < bands ? Real(0) : slack;
                gram(i, i, k) = 1 + added;
                hamiltonian(i, i, k) =
                    factor > 0 ? diagonal(i, k) * factor + added * highest_energy : highest_energy;
            }
        });
}

/// rows(i, j) <- scale(i) * rows(i, j) for the first `columns` columns.
template <RealScalar Real>
void scale_rows(const DenseMatrixBatch<Complex<Real>>& rows, const VectorBatch<Real>& scale,
                int columns) {
    for_each(
        "scale_rows", extents(rows.extent(0), columns, rows.extent(2)),
        AMPED_KERNEL(int i, int j, int k) { rows(i, j, k) *= scale(i, k); });
}

/// part(i, j) = eigenvectors(first + i, j), times -eigenvalues(j) if there are any.
template <RealScalar Real>
void take_rows(const DenseMatrixBatch<Complex<Real>>& eigenvectors, int first,
               const VectorBatch<Real>& eigenvalues, const DenseMatrixBatch<Complex<Real>>& part) {
    const bool times_eigenvalues = !eigenvalues.empty();
    for_each(
        "take_rows", extents(part.extent(0), part.extent(1), part.extent(2)),
        AMPED_KERNEL(int i, int j, int k) {
            part(i, j, k) = eigenvectors(first + i, j, k);
            if (times_eigenvalues) part(i, j, k) *= -eigenvalues(j, k);
        });
}

}  // namespace detail

template <RealScalar Real>
class SubspaceProblem {
public:
    using S = Complex<Real>;
    using Matrices = DenseMatrixBatch<S>;

    /// Room for up to `blocks` blocks of `bands` vectors at each of `kpoints` k-points.
    SubspaceProblem(int kpoints, int bands, int blocks)
        : bands_(bands),
          products_(room("products"), blocks * bands, blocks * bands, kpoints),
          diagonal_(room("diagonal"), blocks * bands, kpoints),
          work_{Matrices(room("work0"), blocks * bands, blocks * bands, kpoints),
                Matrices(room("work1"), blocks * bands, blocks * bands, kpoints),
                Matrices(room("work2"), blocks * bands, blocks * bands, kpoints)},
          scales_(room("scales"), blocks * bands, kpoints),
          eigenvalues_(room("eigenvalues"), blocks * bands, kpoints) {}

    /// Takes the overlaps of the vectors of block `row` with those of block `column`, and the
    /// elements of H between them. Needed once for every row <= column.
    void set_overlaps(int row, int column, const Matrices& overlaps) {
        detail::store_overlaps(overlaps, row, column, products_);
    }
    void set_hamiltonian(int row, int column, const Matrices& elements) {
        detail::store_hamiltonian(elements, row, column, products_, diagonal_);
    }

    /// Finds the lowest eigenvectors, as many as a block has vectors, in the space of the
    /// first `blocks` blocks. The first block must be linearly independent. `highest_energy` is
    /// an energy in hartree above every eigenvalue of H.
    ///
    /// The eigenvalues are slightly too high where corrections contribute (see unpack_scaled).
    /// That vanishes as the corrections do.
    void solve(LinearAlgebra& linear_algebra, int blocks, double highest_energy) {
        const int size = blocks * bands_;
        const Matrices gram = resized(work_[0], size);
        const Matrices hamiltonian = resized(work_[1], size);
        const Matrices half_way = resized(work_[2], size);
        const VectorBatch<Real> scale = resized(scales_, size);

        detail::find_scales(products_, scale);
        detail::unpack_scaled(products_, diagonal_, scale, bands_,
                              static_cast<Real>(highest_energy), gram, hamiltonian);
        linear_algebra.cholesky_each<S>(gram);
        const Matrices& inverse = gram;  // X = R^{-1} takes the place of G
        for (int k = 0; k < static_cast<int>(gram.extent(2)); ++k) {
            linear_algebra.invert_upper_triangular<S>(matrix_at(inverse, k));
        }
        linear_algebra.multiply_each<S>(hamiltonian, inverse, half_way, size);
        const Matrices& reduced = hamiltonian;  // X^H A X takes the place of A
        linear_algebra.multiply_adjoint_each<S>(inverse, half_way, reduced, size);
        eigenvalues_of_all_ = resized(eigenvalues_, size);
        linear_algebra.hermitian_eigensolve_each<S>(reduced, eigenvalues_of_all_);
        // The eigenvectors c = X q of the problem as it was, for the vectors as they are.
        eigenvectors_ = half_way;
        linear_algebra.multiply_each<S>(inverse, reduced, eigenvectors_, bands_);
        detail::scale_rows(eigenvectors_, scale, bands_);
    }

    /// The eigenvalues that solve() found, in ascending order, indexed (number, k-point).
    /// The first ones, as many as a block has vectors, belong to the eigenvectors.
    [[nodiscard]] const VectorBatch<Real>& eigenvalues() const { return eigenvalues_of_all_; }

    /// part(i, j) = the coefficient of vector i of block `block` in eigenvector j.
    void coefficients_of(int block, const Matrices& part) const {
        detail::take_rows<Real>(eigenvectors_, block * bands_, {}, part);
    }

    /// The same times minus the eigenvalue of eigenvector j.
    void coefficients_times_minus_eigenvalues(int block, const Matrices& part) const {
        detail::take_rows<Real>(eigenvectors_, block * bands_, eigenvalues_of_all_, part);
    }

private:
    static auto room(const std::string& name) {
        return Kokkos::view_alloc(Kokkos::WithoutInitializing, "amped::SubspaceProblem::" + name);
    }

    /// Smaller matrices or vectors in the memory of larger ones, without gaps, as the
    /// eigensolver needs them.
    static Matrices resized(const Matrices& matrices, int size) {
        return Matrices(matrices.data(), size, size, matrices.extent(2));
    }
    static VectorBatch<Real> resized(const VectorBatch<Real>& vectors, int size) {
        return VectorBatch<Real>(vectors.data(), size, vectors.extent(1));
    }

    int bands_;
    Matrices products_;
    VectorBatch<Real> diagonal_;
    std::array<Matrices, 3> work_;
    VectorBatch<Real> scales_;
    VectorBatch<Real> eigenvalues_;

    // Parts of the arrays above, as the last solve() left them.
    Matrices eigenvectors_;
    VectorBatch<Real> eigenvalues_of_all_;
};

}  // namespace amped
