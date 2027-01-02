// SPDX-License-Identifier: Apache-2.0
//
// Block Davidson iteration.
//
// E. R. Davidson, J. Comput. Phys. 17, 87 (1975). The bands are improved within a space that
// starts with the bands themselves and grows by one correction per band at a time:
//     1. the best eigenvectors within the space so far     (subspace_problem.hpp)
//     2. their residuals     R = H psi - psi e
//     3. corrections         W = K R, with K an approximate inverse of H - e
//     4. H W, and the products of W with everything in the space
// After a few rounds the best eigenvectors within the whole space become the bands.
//
// K takes out the large kinetic energies. That makes the gain of a round independent of the
// width of the spectrum, and so of the cutoff. A Chebyshev filter gains less the wider the
// spectrum is. An iteration needs a few applications of H where the filter needs ten or more,
// but more dense linear algebra and more memory: two blocks of scratch per correction.
//
// K is the preconditioner of M. P. Teter, M. C. Payne and D. C. Allan, Phys. Rev. B 40, 12255
// (1989). For a plane wave of kinetic energy T and a band of mean kinetic energy T_band,
//     K = p / (p + 16 x^4),   p = 27 + 18 x + 12 x^2 + 8 x^3,   x = T / (1.5 T_band).
// It is close to 1 for the plane waves that make up the band and falls as 1 / (2 x) far above.
// T_band is taken from the bands that the iteration starts with. The factor 1.5 is the one VASP
// uses, there with the kinetic energy of the residual.
#pragma once

#include "amped/eigensolver/band_solver.hpp"
#include "amped/eigensolver/subspace_problem.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace amped {

struct DavidsonOptions {
    /// Corrections per band and iteration.
    int corrections = 3;
};

/// The scratch blocks, of the size of all bands, that DavidsonSolver borrows at once.
constexpr int davidson_scratch_blocks(const DavidsonOptions& options) {
    return 2 * options.corrections + 1;
}

/// The largest matrix DavidsonSolver diagonalizes, for the shape of the LinearAlgebra.
constexpr int davidson_matrix_dimension(const DavidsonOptions& options, int bands) {
    return (options.corrections + 1) * bands;
}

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

/// residual <- K residual (see the top of the file). In an empty lattice a band can have no
/// kinetic energy at all. It is then taken to be small: K only needs to be finite.
template <RealScalar Real>
void precondition(const PlaneWaveTable<double>& kinetic_energy,
                  const VectorBatch<double>& band_energy,
                  const CoefficientBlock<Complex<Real>>& residual) {
    for_each(
        "precondition", extents(residual.extent(0), residual.extent(1), residual.extent(2)),
        AMPED_KERNEL(int k, int band, int g) {
            const double x = kinetic_energy(k, g) / (1.5 * Kokkos::max(band_energy(band, k), 1e-3));
            const double p = 27 + x * (18 + x * (12 + x * 8));
            residual(k, band, g) *= static_cast<Real>(p / (p + 16 * x * x * x * x));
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

template <RealScalar Real>
class DavidsonSolver final : public BandSolver<Real> {
public:
    using typename BandSolver<Real>::Block;
    using typename BandSolver<Real>::Eigenvalues;

    /// For `bands` bands. As BandSolver; the workspace needs davidson_scratch_blocks() blocks,
    /// and the linear algebra must have been built for davidson_matrix_dimension().
    DavidsonSolver(const Hamiltonian<Real>& hamiltonian, Workspace<Real>& workspace,
                   LinearAlgebra& linear_algebra, int bands, const DavidsonOptions& options = {},
                   ProductPrecision precision = ProductPrecision::native)
        : BandSolver<Real>(hamiltonian, workspace, linear_algebra, precision),
          corrections_(corrections_that_fit(hamiltonian.basis(), bands, options)),
          problem_(hamiltonian.basis().kpoints().count(), bands, corrections_ + 1),
          band_energy_("amped::DavidsonSolver::band_energy", bands,
                       hamiltonian.basis().kpoints().count()) {}

    /// Improves the bands by all corrections. Returns the residual before the last one: that of
    /// the final bands is lower, but would take more products of whole blocks to find.
    double iterate(Block& psi, const Eigenvalues& eigenvalues) override {
        this->require_usable(psi);
        if (psi.extent(1) != band_energy_.extent(0) ||
            eigenvalues.extent(0) != band_energy_.extent(0)) {
            throw std::invalid_argument("DavidsonSolver: built for another number of bands");
        }
        if (this->upper_bound() == 0) this->refresh_upper_bound();
        const PlaneWaveTable<double>& kinetic_energy = this->hamiltonian().basis().kinetic_energy();
        detail::kinetic_energy_of_bands(kinetic_energy, psi, band_energy_);

        std::vector<Block> space{psi};
        std::vector<Block> h_space;
        std::vector<Scratch> scratch;
        std::vector<Scratch> h_scratch;
        apply_to_last(space, h_space, h_scratch);
        problem_.solve(this->linear_algebra(), 1, this->upper_bound());

        double residual = 0;
        for (int i = 0; i < corrections_; ++i) {
            scratch.push_back(this->workspace().coefficient_blocks.borrow());
            const Block correction = scratch.back().view();
            find_residuals(space, h_space, correction);
            if (i == corrections_ - 1) {
                residual = weighted_norm(correction, this->residual_weights());
            }
            detail::precondition(kinetic_energy, band_energy_, correction);
            space.push_back(correction);
            apply_to_last(space, h_space, h_scratch);
            problem_.solve(this->linear_algebra(), static_cast<int>(space.size()),
                           this->upper_bound());
        }

        // What held H times the space is free for the new bands.
        h_space.clear();
        h_scratch.clear();
        const Scratch improved = this->workspace().coefficient_blocks.borrow();
        find_bands(space, improved.view());
        space.clear();
        improved.exchange(psi);
        detail::copy_leading(problem_.eigenvalues(), eigenvalues);
        return residual;
    }

private:
    using S = Complex<Real>;
    using Scratch = typename ScratchPool<Block>::Lease;

    /// The corrections asked for, or as many as there are plane waves for.
    static int corrections_that_fit(const PlaneWaveBasis& basis, int bands,
                                    const DavidsonOptions& options) {
        const int plane_waves = std::ranges::min(basis.counts());
        const int corrections = std::min(options.corrections, plane_waves / bands - 1);
        if (corrections < 1) {
            throw std::invalid_argument(
                "DavidsonSolver: needs a correction and two plane waves per band or more");
        }
        return corrections;
    }

    /// Applies H to the last block of the space and gives its products with the whole space
    /// to the subspace problem.
    void apply_to_last(const std::vector<Block>& space, std::vector<Block>& h_space,
                       std::vector<Scratch>& h_scratch) {
        const Block& added = space.back();
        h_scratch.push_back(this->workspace().coefficient_blocks.borrow());
        h_space.push_back(h_scratch.back().view());
        this->hamiltonian().apply(added, h_space.back());

        const auto lease = this->workspace().band_matrices.borrow();
        const DenseMatrixBatch<S>& products = lease.view();
        const int column = static_cast<int>(space.size()) - 1;
        for (int row = 0; row <= column; ++row) {
            this->linear_algebra().template overlap_each<S>(space[row], added, products,
                                                            this->precision());
            problem_.set_overlaps(row, column, products);
            this->linear_algebra().template overlap_each<S>(h_space[row], added, products,
                                                            this->precision());
            problem_.set_hamiltonian(row, column, products);
        }
    }

    /// bands = the lowest eigenvectors within the space.
    void find_bands(const std::vector<Block>& space, const Block& bands) {
        const auto lease = this->workspace().band_matrices.borrow();
        const DenseMatrixBatch<S>& coefficients = lease.view();
        for (int block = 0; std::cmp_less(block, space.size()); ++block) {
            problem_.coefficients_of(block, coefficients);
            add_rotated(space[block], coefficients, block == 0, bands);
        }
    }

    /// residuals = H psi - psi e, for the lowest eigenvectors psi within the space.
    void find_residuals(const std::vector<Block>& space, const std::vector<Block>& h_space,
                        const Block& residuals) {
        find_bands(h_space, residuals);
        const auto lease = this->workspace().band_matrices.borrow();
        const DenseMatrixBatch<S>& coefficients = lease.view();
        for (int block = 0; std::cmp_less(block, space.size()); ++block) {
            problem_.coefficients_times_minus_eigenvalues(block, coefficients);
            add_rotated(space[block], coefficients, false, residuals);
        }
    }

    /// result = block * coefficients for the first term of a sum, result += ... for the others.
    void add_rotated(const Block& block, const DenseMatrixBatch<S>& coefficients, bool first,
                     const Block& result) {
        LinearAlgebra& linear_algebra = this->linear_algebra();
        if (first) {
            linear_algebra.rotate_each<S>(block, coefficients, result, this->precision());
        } else {
            linear_algebra.rotate_add_each<S>(block, coefficients, result, this->precision());
        }
    }

    int corrections_;
    SubspaceProblem<Real> problem_;
    VectorBatch<double> band_energy_;
};

}  // namespace amped
