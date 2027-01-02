// SPDX-License-Identifier: Apache-2.0
//
// What the iterative eigensolvers have in common.
//
// A solver improves a block of bands toward the lowest eigenvectors of the Hamiltonian at
// every k-point. The self-consistent loop calls iterate() in each new potential and does not
// depend on which solver it has.
#pragma once

#include "amped/eigensolver/spectrum_bound.hpp"
#include "amped/eigensolver/subspace.hpp"

#include <stdexcept>

namespace amped {

template <RealScalar Real>
class BandSolver {
public:
    using Block = CoefficientBlock<Complex<Real>>;
    using Eigenvalues = VectorBatch<Real>;

    /// The Hamiltonian, workspace and linear algebra must outlive the solver. The linear
    /// algebra must have been built for as many matrices per call as there are k-points.
    /// `precision` is how matrix products are done.
    BandSolver(const Hamiltonian<Real>& hamiltonian, Workspace<Real>& workspace,
               LinearAlgebra& linear_algebra, ProductPrecision precision)
        : hamiltonian_(hamiltonian),
          workspace_(workspace),
          linear_algebra_(linear_algebra),
          precision_(precision) {}

    virtual ~BandSolver() = default;
    BandSolver(const BandSolver&) = delete;
    BandSolver& operator=(const BandSolver&) = delete;

    /// Makes the residuals that prepare() and iterate() return count each band with its weight,
    /// indexed (band, k-point), for example the electrons it holds. Until then all count alike.
    void weigh_residual(const VectorBatch<double>& weights) { residual_weights_ = weights; }

    /// Turns any linearly independent starting bands into orthonormal ones
    /// with eigenvalues, as iterate() needs them. Returns the residual, as
    /// iterate() does. Padding entries need not be zero; they are set to zero here.
    double prepare(Block& psi, const Eigenvalues& eigenvalues) {
        require_usable(psi);
        clear_padding(hamiltonian_.basis(), psi);
        // The solve, because nothing is known about the norms of the starting bands.
        orthonormalize(linear_algebra_, workspace_, OrthonormalizeBy::triangular_solve, precision_,
                       psi);
        return rayleigh_ritz(hamiltonian_, linear_algebra_, workspace_, precision_, psi,
                             eigenvalues, residual_weights_);
    }

    /// Improves the bands once and updates their eigenvalues, indexed (band, k-point).
    ///
    /// `psi` and `eigenvalues` must be as left by prepare() or the previous iterate(), though
    /// possibly in another potential. The handle `psi` may afterwards refer to different memory
    /// (see Lease::exchange).
    ///
    /// Returns a residual in hartree (see weighted_residual).
    virtual double iterate(Block& psi, const Eigenvalues& eigenvalues) = 0;

    /// Recomputes the upper bound of the spectrum. Call it whenever the
    /// potential of the Hamiltonian has changed.
    void refresh_upper_bound() {
        const int lanczos_steps = 6;  // a handful suffices: the bound has to be safe, not sharp
        upper_bound_ = spectrum_upper_bound(hamiltonian_, lanczos_steps, workspace_);
    }

    /// The upper bound of the spectrum, in hartree, or zero before it was first computed.
    [[nodiscard]] double upper_bound() const { return upper_bound_; }

protected:
    /// Throws if `psi` cannot be worked on. Its memory is traded with scratch, so another
    /// handle to it, or an array it is a part of, would be left with scratch.
    static void require_usable(const Block& psi) {
        if (psi.extent(1) < 2) {
            throw std::invalid_argument("BandSolver: needs at least two bands");
        }
        if (psi.use_count() > 1) {
            throw std::invalid_argument("BandSolver: psi must be the only handle to its bands");
        }
    }

    [[nodiscard]] const Hamiltonian<Real>& hamiltonian() const { return hamiltonian_; }
    [[nodiscard]] Workspace<Real>& workspace() const { return workspace_; }
    [[nodiscard]] LinearAlgebra& linear_algebra() const { return linear_algebra_; }
    [[nodiscard]] ProductPrecision precision() const { return precision_; }
    [[nodiscard]] const VectorBatch<double>& residual_weights() const { return residual_weights_; }

private:
    const Hamiltonian<Real>& hamiltonian_;
    Workspace<Real>& workspace_;
    LinearAlgebra& linear_algebra_;
    ProductPrecision precision_;
    VectorBatch<double> residual_weights_;
    double upper_bound_ = 0;
};

}  // namespace amped
