// SPDX-License-Identifier: Apache-2.0
//
// The eigenproblem of H within a space spanned by several blocks of vectors, which need not
// be orthonormal:
//     A c = e G c,   G = V^H V,   A = V^H H V,
// with V the vectors of all blocks side by side. The best approximations to the lowest
// eigenvectors of H within the space are V c.
//
// With G = R^H R (Cholesky), it becomes the ordinary eigenproblem of R^{-H} A R^{-1}.
// The vectors themselves need not be orthonormalized for that, which would take several
// products with whole blocks. Their norms may differ by many orders of magnitude: every
// vector is scaled to norm one in the small matrices.
//
// The blocks may be in a lower precision than the small matrices. If the first block holds
// orthonormal eigenvectors within its own space, with energies e_0, this costs no accuracy: the
// problem can then take the products of the corrections W with the residuals R = H V_0 - V_0 e_0
// in place of H V_0. What couples W to the bands is
//     V_0^H (H - e) W = R^H W + (e_0 - e) V_0^H W,
// which vanishes along with R, and so does the rounding error in it.
//
// G and A share one array. Both are Hermitian, so the upper triangle holds G and the lower
// one A, with the diagonal of A apart. All matrices exist once per k-point.
#pragma once

#include "amped/device/linear_algebra.hpp"
#include "amped/device/parallel.hpp"
#include "amped/eigensolver/band_selection.hpp"

#include <array>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace amped {

namespace detail {

/// Puts `overlaps`, the products of one block with another, into G. `row` and `column` are where
/// the vectors of the two blocks start.
template <RealScalar BlockReal, RealScalar Real>
void store_overlaps(const DenseMatrixBatch<Complex<BlockReal>>& overlaps, int row, int column,
                    const DenseMatrixBatch<Complex<Real>>& products) {
    for_each(
        "store_overlaps", extents(overlaps.extent(0), overlaps.extent(1), overlaps.extent(2)),
        AMPED_KERNEL(int i, int j, int k) {
            if (row < column || i <= j) {
                products(row + i, column + j, k) = Complex<Real>(overlaps(i, j, k));
            }
        });
}

/// Puts `elements`, those of H between two blocks, into A. `row` and `column` as above.
template <RealScalar BlockReal, RealScalar Real>
void store_hamiltonian(const DenseMatrixBatch<Complex<BlockReal>>& elements, int row, int column,
                       const DenseMatrixBatch<Complex<Real>>& products,
                       const VectorBatch<Real>& diagonal) {
    for_each(
        "store_hamiltonian", extents(elements.extent(0), elements.extent(1), elements.extent(2)),
        AMPED_KERNEL(int i, int j, int k) {
            if (row < column || i < j) {
                products(column + j, row + i, k) = Kokkos::conj(Complex<Real>(elements(i, j, k)));
            } else if (i == j) {
                diagonal(row + i, k) = elements(i, i, k).real();
            }
        });
}

/// G = 1 and A = diag(energies) for the first block.
template <RealScalar Real>
void store_eigenvectors(const VectorBatch<Real>& energies,
                        const DenseMatrixBatch<Complex<Real>>& products,
                        const VectorBatch<Real>& diagonal) {
    const int n = static_cast<int>(energies.extent(0));
    for_each(
        "store_eigenvectors", extents(n, n, energies.extent(1)), AMPED_KERNEL(int i, int j, int k) {
            products(i, j, k) = Complex<Real>(i == j ? 1 : 0);
            if (i == j) diagonal(i, k) = energies(i, k);
        });
}

/// A += energies * G between the first block and the one whose vectors start at `column`.
template <RealScalar Real>
void add_energies(const VectorBatch<Real>& energies, int column, int columns,
                  const DenseMatrixBatch<Complex<Real>>& products) {
    for_each(
        "add_energies", extents(energies.extent(0), columns, energies.extent(1)),
        AMPED_KERNEL(int i, int j, int k) {
            products(column + j, i, k) += energies(i, k) * Kokkos::conj(products(i, column + j, k));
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
/// upper triangle is written. `highest_energy` is an energy above every eigenvalue of H, and
/// `rounding` the machine epsilon of the precision the vectors are in.
template <RealScalar Real>
void unpack_scaled(const DenseMatrixBatch<Complex<Real>>& products,
                   const VectorBatch<Real>& diagonal, const VectorBatch<Real>& scale, int bands,
                   Real highest_energy, Real rounding, const DenseMatrixBatch<Complex<Real>>& gram,
                   const DenseMatrixBatch<Complex<Real>>& hamiltonian) {
    // Corrections can be linearly dependent up to rounding. The factorization then still
    // succeeds if their norms are taken to be larger by more than the rounding error. What is
    // added to the norm gets the highest energy there is: a combination of vectors that cancels
    // consists of nothing else, and must not turn up among the lowest eigenvectors.
    const Real slack = 1000 * rounding;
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

/// part(i, slot) = eigenvectors(first + i, j) for the eigenvector j that belongs to the band in
/// this slot. Zero for an empty slot.
template <RealScalar Real, RealScalar BlockReal>
void take_rows(const DenseMatrixBatch<Complex<Real>>& eigenvectors, int first,
               const SelectedBands& selected, const DenseMatrixBatch<Complex<BlockReal>>& part) {
    for_each(
        "take_rows", extents(part.extent(0), part.extent(1), part.extent(2)),
        AMPED_KERNEL(int i, int slot, int k) {
            const int j = selected.band(slot, k);
            part(i, slot, k) = Complex<BlockReal>(
                j == SelectedBands::none ? Complex<Real>(0) : eigenvectors(first + i, j, k));
        });
}

/// The same times energies(i) - eigenvalues(j), with energies of zero if the array is empty.
template <RealScalar Real, RealScalar BlockReal>
void take_rows_times_energies(const DenseMatrixBatch<Complex<Real>>& eigenvectors, int first,
                              const VectorBatch<Real>& energies,
                              const VectorBatch<Real>& eigenvalues, const SelectedBands& selected,
                              const DenseMatrixBatch<Complex<BlockReal>>& part) {
    const bool without_energies = energies.empty();
    for_each(
        "take_rows_times_energies", extents(part.extent(0), part.extent(1), part.extent(2)),
        AMPED_KERNEL(int i, int slot, int k) {
            const int j = selected.band(slot, k);
            if (j == SelectedBands::none) {
                part(i, slot, k) = Complex<BlockReal>(0);
                return;
            }
            const Real energy = without_energies ? Real(0) : energies(i, k);
            part(i, slot, k) =
                Complex<BlockReal>((energy - eigenvalues(j, k)) * eigenvectors(first + i, j, k));
        });
}

}  // namespace detail

template <RealScalar Real>
class SubspaceProblem {
public:
    using S = Complex<Real>;
    using Matrices = DenseMatrixBatch<S>;

    /// Room for up to `blocks` blocks of `bands` vectors at each of `kpoints` k-points.
    /// `rounding` is the machine epsilon of the lowest precision that any block is in.
    /// Each use begins with start() or start_from_eigenvectors().
    SubspaceProblem(int kpoints, int bands, int blocks,
                    double rounding = std::numeric_limits<Real>::epsilon())
        : bands_(bands),
          rounding_(static_cast<Real>(rounding)),
          products_(room("products"), blocks * bands, blocks * bands, kpoints),
          diagonal_(room("diagonal"), blocks * bands, kpoints),
          work_{Matrices(room("work0"), blocks * bands, blocks * bands, kpoints),
                Matrices(room("work1"), blocks * bands, blocks * bands, kpoints)},
          scales_(room("scales"), blocks * bands, kpoints),
          eigenvalues_(room("eigenvalues"), blocks * bands, kpoints) {
        starts_.reserve(blocks + 1);
    }

    /// Begins a new problem, whose first block has as many vectors as there are bands.
    void start() {
        starts_.assign({0, bands_});
        energies_ = {};
    }

    /// As start(), for a first block that holds orthonormal eigenvectors within the space they
    /// span, with these energies. R = H V_0 - V_0 e_0 stands for H times the first block, in what
    /// set_hamiltonian() takes and minus_energy_times_coefficients() gives. The array is not
    /// copied: it must keep its values while this problem is in use.
    void start_from_eigenvectors(const VectorBatch<Real>& energies) {
        start();
        energies_ = energies;
        detail::store_eigenvectors(energies, products_, diagonal_);
    }

    /// Adds a block of `vectors` vectors, at most as many as there are bands.
    void add_block(int vectors) {
        const int end = starts_.back() + vectors;
        if (vectors > bands_ || std::cmp_greater(end, products_.extent(0))) {
            throw std::invalid_argument("SubspaceProblem: no room for the block");
        }
        starts_.push_back(end);
    }

    /// Takes the overlaps of the vectors of block `row` with those of block `column`, and then
    /// the elements of H between them. Needed once for every row <= column, except within a
    /// first block of eigenvectors.
    template <RealScalar BlockReal>
    void set_overlaps(int row, int column, const DenseMatrixBatch<Complex<BlockReal>>& overlaps) {
        detail::store_overlaps(overlaps, starts_[row], starts_[column], products_);
    }
    template <RealScalar BlockReal>
    void set_hamiltonian(int row, int column,
                         const DenseMatrixBatch<Complex<BlockReal>>& elements) {
        detail::store_hamiltonian(elements, starts_[row], starts_[column], products_, diagonal_);
        if (row == 0 && !energies_.empty()) {
            detail::add_energies(energies_, starts_[column], static_cast<int>(elements.extent(1)),
                                 products_);
        }
    }

    /// Finds the lowest eigenvectors, one per band, in the space of all blocks. The first block
    /// must be linearly independent. `highest_energy` is an energy in hartree above every
    /// eigenvalue of H.
    ///
    /// The eigenvalues are slightly too high where corrections contribute (see unpack_scaled).
    /// That vanishes as the corrections do.
    void solve(LinearAlgebra& linear_algebra, double highest_energy) {
        const int size = starts_.back();
        const Matrices gram = resized(work_[0], size);
        const Matrices hamiltonian = resized(work_[1], size);
        const VectorBatch<Real> scale = resized(scales_, size);

        detail::find_scales(products_, scale);
        detail::unpack_scaled(products_, diagonal_, scale, bands_,
                              static_cast<Real>(highest_energy), rounding_, gram, hamiltonian);
        linear_algebra.cholesky_each<S>(gram);
        const Matrices& factors = gram;  // R takes the place of G
        linear_algebra.apply_inverse_each<S>(factors, InverseSide::right, hamiltonian, size);
        linear_algebra.apply_inverse_each<S>(factors, InverseSide::left_adjoint, hamiltonian, size);
        eigenvalues_of_all_ = resized(eigenvalues_, size);
        linear_algebra.hermitian_eigensolve_each<S>(hamiltonian, eigenvalues_of_all_);
        // The eigenvectors c = R^{-1} q of the problem as it was, for the vectors as they are.
        eigenvectors_ = hamiltonian;
        linear_algebra.apply_inverse_each<S>(factors, InverseSide::left, eigenvectors_, bands_);
        detail::scale_rows(eigenvectors_, scale, bands_);
    }

    /// The eigenvalues that solve() found, in ascending order, indexed (number, k-point).
    /// The first ones, one per band, belong to the eigenvectors.
    [[nodiscard]] const VectorBatch<Real>& eigenvalues() const { return eigenvalues_of_all_; }

    /// part(i, slot) = the coefficient of vector i of block `block` in the eigenvector that belongs
    /// to the selected band in this slot.
    template <RealScalar BlockReal>
    void coefficients_of(int block, const SelectedBands& selected,
                         const DenseMatrixBatch<Complex<BlockReal>>& part) const {
        detail::take_rows(eigenvectors_, starts_[block], selected, part);
    }

    /// What the vectors of block `block` contribute to H psi - psi e for these eigenvectors,
    /// besides H times them: their coefficients times -e, or times e_0 - e for a first block of
    /// eigenvectors.
    template <RealScalar BlockReal>
    void minus_energy_times_coefficients(int block, const SelectedBands& selected,
                                         const DenseMatrixBatch<Complex<BlockReal>>& part) const {
        detail::take_rows_times_energies(eigenvectors_, starts_[block],
                                         block == 0 ? energies_ : VectorBatch<Real>{},
                                         eigenvalues_of_all_, selected, part);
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
    Real rounding_;
    /// Where the vectors of each block start, and where the next block would.
    std::vector<int> starts_;
    Matrices products_;
    VectorBatch<Real> diagonal_;
    std::array<Matrices, 2> work_;
    VectorBatch<Real> scales_;
    VectorBatch<Real> eigenvalues_;
    /// Those of a first block of eigenvectors. Empty without.
    VectorBatch<Real> energies_;

    // Parts of the arrays above, as the last solve() left them.
    Matrices eigenvectors_;
    VectorBatch<Real> eigenvalues_of_all_;
};

}  // namespace amped
