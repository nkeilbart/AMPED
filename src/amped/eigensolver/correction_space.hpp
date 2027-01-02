// SPDX-License-Identifier: Apache-2.0
//
// The corrections of the block Davidson iteration (davidson_solver.hpp).
//
// The space starts with the bands and grows by one correction per band at a time. Given are the
// bands, which are eigenvectors within the space they span, and their residuals
//     R = H psi - psi e.
// The bands themselves enter only through products with the corrections, and those vanish along
// with R. So do their rounding errors, which is why all of this can be done in a lower precision
// than that of the bands: single precision loses seven digits of the correction, not of the
// band. The small eigenproblem is solved in the precision of the bands.
//
// K, which turns a residual into a correction, is the preconditioner of M. P. Teter, M. C. Payne
// and D. C. Allan, Phys. Rev. B 40, 12255 (1989). For a plane wave of kinetic energy T and a band
// of mean kinetic energy T_band,
//     K = p / (p + 16 x^4),   p = 27 + 18 x + 12 x^2 + 8 x^3,   x = T / (1.5 T_band).
// It is close to 1 for the plane waves that make up the band and falls as 1 / (2 x) far above.
// The factor 1.5 is the one VASP uses, there with the kinetic energy of the residual.
//
// Bands that have converged are left out of further corrections. That saves applications of H
// and, above all, makes the small eigenproblem smaller.
#pragma once

#include "amped/eigensolver/block_operations.hpp"
#include "amped/eigensolver/subspace_problem.hpp"
#include "amped/hamiltonian/hamiltonian.hpp"

#include <limits>
#include <utility>
#include <vector>

namespace amped {

namespace detail {

/// energy(band, k) = the kinetic energy of each band, in hartree.
template <RealScalar Real>
void kinetic_energy_of_bands(const PlaneWaveTable<double>& kinetic_energy,
                             const CoefficientBlock<Complex<Real>>& psi,
                             const VectorBatch<double>& energy) {
    sum_over_last<double>(
        "kinetic_energy_of_bands", extents(psi.extent(1), psi.extent(0), psi.extent(2)), energy,
        AMPED_KERNEL(int band, int k, int g, double& sum) {
            const Complex<Real> c = psi(k, band, g);
            sum += kinetic_energy(k, g) * (c.real() * c.real() + c.imag() * c.imag());
        });
}

/// correction = K residual (see the top of the file) for the selected bands, each taken from the
/// slot where it was before. Zero in empty slots. In an empty lattice a band can have no
/// kinetic energy at all. It is then taken to be small: K only needs to be finite.
template <RealScalar Real>
void precondition(const PlaneWaveTable<double>& kinetic_energy,
                  const VectorBatch<double>& band_energy, const SelectedBands& selected,
                  const CoefficientBlock<Complex<Real>>& residual,
                  const CoefficientBlock<Complex<Real>>& correction) {
    for_each(
        "precondition", extents(correction.extent(0), correction.extent(1), correction.extent(2)),
        AMPED_KERNEL(int k, int slot, int g) {
            const int band = selected.band(slot, k);
            if (band == SelectedBands::none) {
                correction(k, slot, g) = Complex<Real>(0);
                return;
            }
            const double x = kinetic_energy(k, g) / (1.5 * Kokkos::max(band_energy(band, k), 1e-3));
            const double p = 27 + x * (18 + x * (12 + x * 8));
            correction(k, slot, g) = static_cast<Real>(p / (p + 16 * x * x * x * x)) *
                                     residual(k, selected.previous_slot(slot, k), g);
        });
}

/// squares(slot, k) = the square of the norm of each band.
template <RealScalar Real>
void squares_of_norms(const CoefficientBlock<Complex<Real>>& bands,
                      const VectorBatch<double>& squares) {
    sum_over_last<double>(
        "squares_of_norms", extents(bands.extent(1), bands.extent(0), bands.extent(2)), squares,
        AMPED_KERNEL(int slot, int k, int g, double& sum) {
            const Complex<Real> c = bands(k, slot, g);
            sum += static_cast<double>(c.real() * c.real() + c.imag() * c.imag());
        });
}

/// from_slots(slot, k) goes to by_band(band, k) for the selected bands. Others keep their value.
inline void sort_by_band(const SelectedBands& selected, const VectorBatch<double>& from_slots,
                         const VectorBatch<double>& by_band) {
    for_each(
        "sort_by_band", extents(selected.slots, by_band.extent(1)), AMPED_KERNEL(int slot, int k) {
            const int band = selected.band(slot, k);
            if (band != SelectedBands::none) by_band(band, k) = from_slots(slot, k);
        });
}

/// finished(band, k) = 1 if the residual is below `limit`, or if the band is empty and
/// `drop_empty` is set. Otherwise 0. Without weights no band is empty.
inline void find_finished(const VectorBatch<double>& squared_residuals, double limit,
                          const VectorBatch<double>& weights, bool drop_empty,
                          const VectorBatch<int>& finished) {
    const bool drop = drop_empty && !weights.empty();
    for_each(
        "find_finished", extents(finished.extent(0), finished.extent(1)),
        AMPED_KERNEL(int band, int k) {
            const bool converged = squared_residuals(band, k) < limit * limit;
            finished(band, k) = converged || (drop && weights(band, k) == 0) ? 1 : 0;
        });
}

/// The root mean square of values given as squares, each counted with its weight, or all alike
/// without weights.
inline double weighted_root_mean(const VectorBatch<double>& squares,
                                 const VectorBatch<double>& weights) {
    const bool alike = weights.empty();
    const auto sum = sum_over<double>(
        "weighted_root_mean", extents(squares.extent(0), squares.extent(1)),
        AMPED_KERNEL(int band, int k, double& total) {
            total += (alike ? 1.0 : weights(band, k)) * squares(band, k);
        });
    return root_mean(sum, weights, squares.extent(0), squares.extent(1));
}

/// target(band, k) = the first values of `source` at each k-point.
template <RealScalar Real>
void copy_leading(const VectorBatch<Real>& source, const VectorBatch<Real>& target) {
    for_each(
        "copy_leading", extents(target.extent(0), target.extent(1)),
        AMPED_KERNEL(int band, int k) { target(band, k) = source(band, k); });
}

}  // namespace detail

/// What CorrectionSpace needs to know about the bands besides their coefficients, and where
/// it puts what it finds. `BandReal` is the precision of the bands.
template <RealScalar BandReal>
struct BandsToCorrect {
    /// The eigenvalues of the bands, indexed (band, k-point). Replaced by improved ones.
    VectorBatch<BandReal> eigenvalues;
    /// Receives the coefficients of the old bands in the new ones.
    DenseMatrixBatch<Complex<BandReal>> rotation;
    /// An energy in hartree above every eigenvalue of H.
    double highest_energy = 0;
    /// What each band counts in the residual (see weighted_norm), or an empty array.
    VectorBatch<double> weights;
    /// A band whose residual is below this, in hartree, gets no more corrections, and one
    /// of weight zero no more than the first. With zero every band gets all.
    double finished_below = 0;
};

/// Finds corrections in the precision `Real` to bands in the precision `BandReal`.
template <RealScalar Real, RealScalar BandReal = Real>
class CorrectionSpace {
public:
    using Block = CoefficientBlock<Complex<Real>>;

    /// For `corrections` corrections to each of `bands` bands. The references must outlive this
    /// object. The workspace needs 2 * corrections free blocks.
    CorrectionSpace(const Hamiltonian<Real>& hamiltonian, Workspace<Real>& workspace,
                    LinearAlgebra& linear_algebra, int bands, int corrections,
                    ProductPrecision precision)
        : hamiltonian_(hamiltonian),
          workspace_(workspace),
          linear_algebra_(linear_algebra),
          precision_(precision),
          corrections_(corrections),
          problem_(hamiltonian.basis().kpoints().count(), bands, corrections + 1,
                   std::numeric_limits<Real>::epsilon()),
          unfinished_(bands, hamiltonian.basis().kpoints().count()),
          all_(bands, hamiltonian.basis().kpoints().count()),
          band_energy_("amped::CorrectionSpace::band_energy", bands,
                       hamiltonian.basis().kpoints().count()),
          squares_in_slots_("amped::CorrectionSpace::squares_in_slots", bands,
                            hamiltonian.basis().kpoints().count()),
          squared_residuals_("amped::CorrectionSpace::squared_residuals", bands,
                             hamiltonian.basis().kpoints().count()),
          finished_("amped::CorrectionSpace::finished", bands,
                    hamiltonian.basis().kpoints().count()) {
        all_.select_all();
    }

    /// Improves `psi`, orthonormal eigenvectors within the space they span, which have the
    /// residuals `residuals`. The new bands are
    ///     psi * bands.rotation + (what `residuals` holds on return).
    /// `psi` itself is not changed, so that the caller can do this sum in a higher precision.
    ///
    /// The new bands are orthonormal to the rounding error of `Real` times the square of the norm
    /// of the corrections, and some more for the slack in unpack_scaled. In double precision this
    /// is always small. In single it is about 1e-4 in the first iterations from random bands, and
    /// vanishes as the bands converge.
    ///
    /// Returns the residual in hartree (see weighted_norm), of each band as it was before its last
    /// correction, or when it was found to be finished.
    double improve(const Block& psi, const Block& residuals,
                   const BandsToCorrect<BandReal>& bands) {
        const PlaneWaveTable<double>& kinetic_energy = hamiltonian_.basis().kinetic_energy();
        detail::kinetic_energy_of_bands(kinetic_energy, psi, band_energy_);
        problem_.start_from_eigenvectors(bands.eigenvalues);

        std::vector<Block> space{psi};
        std::vector<Block> h_space{residuals};
        std::vector<Scratch> scratch;
        std::vector<Scratch> h_scratch;
        unfinished_.select_all();
        for (int i = 0; i < corrections_; ++i) {
            scratch.push_back(workspace_.coefficient_blocks.borrow());
            h_scratch.push_back(workspace_.coefficient_blocks.borrow());
            // H times the corrections will take the place of the residuals they are made from.
            Block current = residuals;
            if (i > 0) {
                current = with_slots(h_scratch.back().view(), unfinished_.slots());
                find_residuals(space, h_space, current);
            }
            drop_finished_bands(current, bands, i > 0);
            if (unfinished_.slots() == 0) break;

            space.push_back(with_slots(scratch.back().view(), unfinished_.slots()));
            h_space.push_back(with_slots(h_scratch.back().view(), unfinished_.slots()));
            detail::precondition(kinetic_energy, band_energy_, unfinished_.selected(), current,
                                 space.back());
            hamiltonian_.apply(space.back(), h_space.back());
            add_products_of_last(space, h_space);
            problem_.solve(linear_algebra_, bands.highest_energy);
        }
        // Without any corrections the problem still has to say so.
        if (space.size() == 1) problem_.solve(linear_algebra_, bands.highest_energy);

        sum_of_corrections(space, residuals);
        problem_.coefficients_of(0, all_.selected(), bands.rotation);
        // The problem has been using the old eigenvalues up to here.
        detail::copy_leading(problem_.eigenvalues(), bands.eigenvalues);
        return detail::weighted_root_mean(squared_residuals_, bands.weights);
    }

private:
    using S = Complex<Real>;
    using Scratch = typename ScratchPool<Block>::Lease;

    /// The first slots of a block, in its memory without gaps.
    static Block with_slots(const Block& block, int slots) {
        return Block(block.data(), block.extent(0), slots, block.extent(2));
    }

    /// Small matrices for the products of `left` with `right`, in the memory of larger ones.
    static DenseMatrixBatch<S> between(const Block& left, const Block& right,
                                       const DenseMatrixBatch<S>& matrices) {
        return DenseMatrixBatch<S>(matrices.data(), left.extent(1), right.extent(1),
                                   matrices.extent(2));
    }

    /// Takes the bands that need no more corrections out of the selection, given the residuals of
    /// those in it. Empty bands do not enter the density: one correction is enough to keep them
    /// from falling behind.
    void drop_finished_bands(const Block& residuals, const BandsToCorrect<BandReal>& bands,
                             bool have_correction) {
        detail::squares_of_norms(residuals, squares_in_slots_);
        detail::sort_by_band(unfinished_.selected(), squares_in_slots_, squared_residuals_);
        const bool drop_empty = have_correction && bands.finished_below > 0;
        detail::find_finished(squared_residuals_, bands.finished_below, bands.weights, drop_empty,
                              finished_);
        unfinished_.drop(finished_);
    }

    /// residuals = H psi - psi e, for the eigenvectors psi within the space that belong to the
    /// unfinished bands.
    void find_residuals(const std::vector<Block>& space, const std::vector<Block>& h_space,
                        const Block& residuals) {
        const auto lease = workspace_.band_matrices.borrow();
        for (int block = 0; std::cmp_less(block, space.size()); ++block) {
            const auto coefficients = between(space[block], residuals, lease.view());
            problem_.coefficients_of(block, unfinished_.selected(), coefficients);
            add_rotated(h_space[block], coefficients, block == 0, residuals);
            problem_.minus_energy_times_coefficients(block, unfinished_.selected(), coefficients);
            add_rotated(space[block], coefficients, false, residuals);
        }
    }

    /// Gives the products of the last block with the whole space to the subspace problem.
    void add_products_of_last(const std::vector<Block>& space, const std::vector<Block>& h_space) {
        const auto lease = workspace_.band_matrices.borrow();
        const int column = static_cast<int>(space.size()) - 1;
        problem_.add_block(static_cast<int>(space.back().extent(1)));
        for (int row = 0; row <= column; ++row) {
            const auto products = between(space[row], space.back(), lease.view());
            linear_algebra_.overlap_each<S>(space[row], space.back(), products, precision_);
            problem_.set_overlaps(row, column, products);
            linear_algebra_.overlap_each<S>(h_space[row], space.back(), products, precision_);
            problem_.set_hamiltonian(row, column, products);
        }
    }

    /// sum = the part of the lowest eigenvectors that the corrections make up.
    void sum_of_corrections(const std::vector<Block>& space, const Block& sum) {
        const auto lease = workspace_.band_matrices.borrow();
        if (space.size() == 1) fill("no_corrections", sum, S(0));
        for (int block = 1; std::cmp_less(block, space.size()); ++block) {
            const auto coefficients = between(space[block], sum, lease.view());
            problem_.coefficients_of(block, all_.selected(), coefficients);
            add_rotated(space[block], coefficients, block == 1, sum);
        }
    }

    /// result = block * coefficients for the first term of a sum, result += ... for the others.
    void add_rotated(const Block& block, const DenseMatrixBatch<S>& coefficients, bool first,
                     const Block& result) {
        if (first) {
            linear_algebra_.rotate_each<S>(block, coefficients, result, precision_);
        } else {
            linear_algebra_.rotate_add_each<S>(block, coefficients, result, precision_);
        }
    }

    const Hamiltonian<Real>& hamiltonian_;
    Workspace<Real>& workspace_;
    LinearAlgebra& linear_algebra_;
    ProductPrecision precision_;
    int corrections_;
    SubspaceProblem<BandReal> problem_;
    BandSelection unfinished_;
    BandSelection all_;
    VectorBatch<double> band_energy_;
    VectorBatch<double> squares_in_slots_;   ///< of the residuals, indexed (slot, k-point)
    VectorBatch<double> squared_residuals_;  ///< the last found for each band
    VectorBatch<int> finished_;
};

}  // namespace amped
