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

/// correction = K residual (see the top of the file). In an empty lattice a band can have no
/// kinetic energy at all. It is then taken to be small: K only needs to be finite.
template <RealScalar Real>
void precondition(const PlaneWaveTable<double>& kinetic_energy,
                  const VectorBatch<double>& band_energy,
                  const CoefficientBlock<Complex<Real>>& residual,
                  const CoefficientBlock<Complex<Real>>& correction) {
    for_each(
        "precondition", extents(residual.extent(0), residual.extent(1), residual.extent(2)),
        AMPED_KERNEL(int k, int band, int g) {
            const double x = kinetic_energy(k, g) / (1.5 * Kokkos::max(band_energy(band, k), 1e-3));
            const double p = 27 + x * (18 + x * (12 + x * 8));
            correction(k, band, g) =
                static_cast<Real>(p / (p + 16 * x * x * x * x)) * residual(k, band, g);
        });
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
    /// What each band counts in the residual (see weighted_norm).
    VectorBatch<double> weights;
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
          band_energy_("amped::CorrectionSpace::band_energy", bands,
                       hamiltonian.basis().kpoints().count()) {}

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
    /// Returns the residual in hartree before the last correction (see weighted_norm).
    double improve(const Block& psi, const Block& residuals,
                   const BandsToCorrect<BandReal>& bands) {
        const PlaneWaveTable<double>& kinetic_energy = hamiltonian_.basis().kinetic_energy();
        detail::kinetic_energy_of_bands(kinetic_energy, psi, band_energy_);
        problem_.start_from_eigenvectors(bands.eigenvalues);

        std::vector<Block> space{psi};
        std::vector<Block> h_space{residuals};
        std::vector<Scratch> scratch;
        std::vector<Scratch> h_scratch;
        double residual = 0;
        for (int i = 0; i < corrections_; ++i) {
            scratch.push_back(workspace_.coefficient_blocks.borrow());
            const Block& correction = scratch.back().view();
            // Those of the bands themselves are given.
            const Block& current = i == 0 ? residuals : correction;
            if (i > 0) find_residuals(space, h_space, correction);
            if (i == corrections_ - 1) residual = weighted_norm(current, bands.weights);
            detail::precondition(kinetic_energy, band_energy_, current, correction);
            space.push_back(correction);
            h_scratch.push_back(workspace_.coefficient_blocks.borrow());
            h_space.push_back(h_scratch.back().view());
            hamiltonian_.apply(correction, h_space.back());
            add_products_of_last(space, h_space);
            problem_.solve(linear_algebra_, static_cast<int>(space.size()), bands.highest_energy);
        }

        sum_of_corrections(space, residuals);
        problem_.coefficients_of(0, bands.rotation);
        // The problem has been using the old eigenvalues up to here.
        detail::copy_leading(problem_.eigenvalues(), bands.eigenvalues);
        return residual;
    }

private:
    using S = Complex<Real>;
    using Scratch = typename ScratchPool<Block>::Lease;

    /// residuals = H psi - psi e, for the lowest eigenvectors psi within the space.
    void find_residuals(const std::vector<Block>& space, const std::vector<Block>& h_space,
                        const Block& residuals) {
        const auto lease = workspace_.band_matrices.borrow();
        const DenseMatrixBatch<S>& coefficients = lease.view();
        for (int block = 0; std::cmp_less(block, space.size()); ++block) {
            problem_.coefficients_of(block, coefficients);
            add_rotated(h_space[block], coefficients, block == 0, residuals);
            problem_.minus_energy_times_coefficients(block, coefficients);
            add_rotated(space[block], coefficients, false, residuals);
        }
    }

    /// Gives the products of the last block with the whole space to the subspace problem.
    void add_products_of_last(const std::vector<Block>& space, const std::vector<Block>& h_space) {
        const auto lease = workspace_.band_matrices.borrow();
        const DenseMatrixBatch<S>& products = lease.view();
        const int column = static_cast<int>(space.size()) - 1;
        for (int row = 0; row <= column; ++row) {
            linear_algebra_.overlap_each<S>(space[row], space.back(), products, precision_);
            problem_.set_overlaps(row, column, products);
            linear_algebra_.overlap_each<S>(h_space[row], space.back(), products, precision_);
            problem_.set_hamiltonian(row, column, products);
        }
    }

    /// sum = the part of the lowest eigenvectors that the corrections make up.
    void sum_of_corrections(const std::vector<Block>& space, const Block& sum) {
        const auto lease = workspace_.band_matrices.borrow();
        const DenseMatrixBatch<S>& coefficients = lease.view();
        for (int block = 1; std::cmp_less(block, space.size()); ++block) {
            problem_.coefficients_of(block, coefficients);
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
    VectorBatch<double> band_energy_;
};

}  // namespace amped
