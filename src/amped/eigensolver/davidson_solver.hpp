// SPDX-License-Identifier: Apache-2.0
//
// Block Davidson iteration.
//
// E. R. Davidson, J. Comput. Phys. 17, 87 (1975). One iteration is
//     1. Rayleigh-Ritz: the best eigenvectors within the space of the present bands, and their
//        residuals R = H psi - psi e
//     2. a few corrections to each band, and the best eigenvectors within the space of the bands
//        and the corrections          (correction_space.hpp)
//
// A correction is a residual from which the large kinetic energies are divided out. That makes
// the gain of an iteration independent of the width of the spectrum, and so of the cutoff. A
// Chebyshev filter gains less the wider the spectrum is. An iteration needs a few applications
// of H where the filter needs ten or more, but more dense linear algebra and more memory: two
// blocks of scratch per correction.
//
// The second step may work in a lower precision than that of the bands (correct_with).
#pragma once

#include "amped/eigensolver/band_solver.hpp"
#include "amped/eigensolver/correction_space.hpp"

#include <algorithm>
#include <functional>
#include <optional>
#include <stdexcept>
#include <utility>

namespace amped {

struct DavidsonOptions {
    /// Corrections per band and iteration.
    int corrections = 3;
};

/// The scratch blocks, of the size of all bands, that DavidsonSolver borrows at once.
constexpr int davidson_scratch_blocks(const DavidsonOptions& options) {
    return 2 * options.corrections + 1;
}

/// The same for bands in double precision with corrections in single. Two blocks in single take
/// the memory of one in double. In single are the bands, their residuals, the corrections and H
/// times them, and in double one more block.
constexpr int davidson_scratch_blocks_mixed(const DavidsonOptions& options) {
    return options.corrections + 2;
}

/// The largest matrix DavidsonSolver diagonalizes, for the shape of the LinearAlgebra.
constexpr int davidson_matrix_dimension(const DavidsonOptions& options, int bands) {
    return (options.corrections + 1) * bands;
}

namespace detail {

/// h_psi <- h_psi - eigenvalue * psi for each band.
template <RealScalar Real>
void subtract_scaled_bands(const VectorBatch<Real>& eigenvalues,
                           const CoefficientBlock<Complex<Real>>& psi,
                           const CoefficientBlock<Complex<Real>>& h_psi) {
    for_each(
        "subtract_scaled_bands", extents(psi.extent(0), psi.extent(1), psi.extent(2)),
        AMPED_KERNEL(int k, int band, int g) {
            h_psi(k, band, g) -= eigenvalues(band, k) * psi(k, band, g);
        });
}

/// The corrections asked for, or as many as there are plane waves for.
inline int corrections_that_fit(const PlaneWaveBasis& basis, int bands,
                                const DavidsonOptions& options) {
    const int plane_waves = std::ranges::min(basis.counts());
    const int corrections = std::min(options.corrections, plane_waves / bands - 1);
    if (corrections < 1) {
        throw std::invalid_argument(
            "DavidsonSolver: needs a correction and two plane waves per band or more");
    }
    return corrections;
}

}  // namespace detail

template <RealScalar Real>
class DavidsonSolver final : public BandSolver<Real> {
public:
    using typename BandSolver<Real>::Block;
    using typename BandSolver<Real>::Eigenvalues;

    /// Finds corrections to bands from their residuals, as CorrectionSpace::improve does.
    using Corrector = std::function<double(const Block& psi, const Block& residuals,
                                           const BandsToCorrect<Real>&)>;

    /// For `bands` bands. As BandSolver; the workspace needs davidson_scratch_blocks() blocks,
    /// or davidson_scratch_blocks_mixed() with correct_with() in single precision, and the linear
    /// algebra must have been built for davidson_matrix_dimension().
    DavidsonSolver(const Hamiltonian<Real>& hamiltonian, Workspace<Real>& workspace,
                   LinearAlgebra& linear_algebra, int bands, const DavidsonOptions& options = {},
                   ProductPrecision precision = ProductPrecision::native)
        : BandSolver<Real>(hamiltonian, workspace, linear_algebra, precision),
          bands_(bands),
          start_(hamiltonian.basis().kpoints().count(), bands, 1),
          all_(bands, hamiltonian.basis().kpoints().count()),
          corrections_(std::in_place, hamiltonian, workspace, linear_algebra, bands,
                       detail::corrections_that_fit(hamiltonian.basis(), bands, options),
                       precision),
          rotation_("amped::DavidsonSolver::rotation", bands, bands,
                    hamiltonian.basis().kpoints().count()) {
        all_.select_all();
    }

    /// Uses `corrector` from now on in place of a CorrectionSpace in the precision of the bands,
    /// whose memory is freed.
    void correct_with(Corrector corrector) {
        corrector_ = std::move(corrector);
        corrections_.reset();
    }

    /// Improves the bands, those that are finished (see finish_bands_below) by fewer corrections.
    /// Returns the residual, of each band as it was before its last correction: that of the
    /// final bands is lower, but would take more products of whole blocks to find.
    double iterate(Block& psi, const Eigenvalues& eigenvalues) override {
        this->require_usable(psi);
        if (std::cmp_not_equal(psi.extent(1), bands_) ||
            std::cmp_not_equal(eigenvalues.extent(0), bands_)) {
            throw std::invalid_argument("DavidsonSolver: built for another number of bands");
        }
        if (this->upper_bound() == 0) this->refresh_upper_bound();

        const auto scratch = this->workspace().coefficient_blocks.borrow();
        rotate_to_eigenvectors(psi, eigenvalues, scratch);
        const Block& residuals = scratch.view();
        const BandsToCorrect<Real> bands{.eigenvalues = eigenvalues,
                                         .rotation = rotation_,
                                         .highest_energy = this->upper_bound(),
                                         .weights = this->residual_weights(),
                                         .finished_below = this->finished_below()};
        const double residual = corrections_ ? corrections_->improve(psi, residuals, bands)
                                             : corrector_(psi, residuals, bands);

        const Block& sum_of_corrections = residuals;  // what the corrector has left there
        this->linear_algebra().template rotate_add_each<S>(psi, rotation_, sum_of_corrections,
                                                           this->precision());
        scratch.exchange(psi);
        return residual;
    }

private:
    using S = Complex<Real>;
    using Scratch = typename ScratchPool<Block>::Lease;

    /// Makes the bands orthonormal eigenvectors within the space they span, and leaves their
    /// residuals in `scratch`. They need not be orthonormal before: bands that come from single
    /// precision are not.
    void rotate_to_eigenvectors(Block& psi, const Eigenvalues& eigenvalues,
                                const Scratch& scratch) {
        LinearAlgebra& linear_algebra = this->linear_algebra();
        const ProductPrecision precision = this->precision();
        const auto h_psi_scratch = this->workspace().coefficient_blocks.borrow();
        const Block& h_psi = h_psi_scratch.view();
        this->hamiltonian().apply(psi, h_psi);

        start_.start();
        linear_algebra.overlap_each<S>(psi, psi, rotation_, precision);
        start_.set_overlaps(0, 0, rotation_);
        linear_algebra.overlap_each<S>(psi, h_psi, rotation_, precision);
        start_.set_hamiltonian(0, 0, rotation_);
        start_.solve(linear_algebra, this->upper_bound());
        detail::copy_leading(start_.eigenvalues(), eigenvalues);
        start_.coefficients_of(0, all_.selected(), rotation_);

        linear_algebra.rotate_each<S>(psi, rotation_, scratch.view(), precision);
        scratch.exchange(psi);
        // The scratch block holds the old bands now, which are no longer needed.
        linear_algebra.rotate_each<S>(h_psi, rotation_, scratch.view(), precision);
        detail::subtract_scaled_bands(eigenvalues, psi, scratch.view());
    }

    int bands_;
    SubspaceProblem<Real> start_;
    BandSelection all_;
    std::optional<CorrectionSpace<Real>> corrections_;
    /// Used if there are no `corrections_`.
    Corrector corrector_;
    DenseMatrixBatch<S> rotation_;
};

}  // namespace amped
