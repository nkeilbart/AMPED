// SPDX-License-Identifier: Apache-2.0
//
// The Hamiltonian and an eigensolver in single precision, as helpers of a
// calculation whose bands end up in double.
//
// On many GPUs single precision is several times faster. It can take over work in three ways:
//     - The Chebyshev filter alone. Bands in double precision are converted, filtered and converted
//       back. The filter only has to turn the bands toward the lowest eigenvectors. The
//       eigenvectors themselves come from the Rayleigh-Ritz step, which stays in double, so
//       the rounding enters the energy at second order. It does not build up either, because
//       every iteration starts again from bands in double precision.
//     - The corrections of the Davidson solver alone. They are small compared to the bands, and so
//     is
//       their rounding error (correction_space.hpp).
//     - Everything, while the bands are still far from converged.
//
// All work in the scratch memory of the double-precision calculation (WorkspaceLoan). The
// projectors in single precision are the only array of any size this adds.
#pragma once

#include "amped/device/workspace_loan.hpp"
#include "amped/eigensolver/chebyshev_filter.hpp"
#include "amped/eigensolver/make_band_solver.hpp"

#include <memory>
#include <optional>
#include <stdexcept>

namespace amped {

class SinglePrecisionSolver {
public:
    /// `local_potential` is the array of the double-precision Hamiltonian, so that both
    /// always see the same potential. `scratch` is lent out by each use. The basis, the
    /// scratch and the linear algebra must outlive this object. `options` and `bands` are for
    /// solver().
    SinglePrecisionSolver(const PlaneWaveBasis& basis, const NonlocalProjectors& projectors,
                          const Vector<double>& local_potential, Workspace<double>& scratch,
                          LinearAlgebra& linear_algebra, const BandSolverOptions& options,
                          int bands)
        : lender_(scratch),
          hamiltonian_(built_on_loan(basis, projectors, local_potential, scratch, workspace_,
                                     linear_algebra)),
          solver_(make_band_solver<float>(options, hamiltonian_, workspace_, linear_algebra, bands,
                                          ProductPrecision::native)) {
        if (options.method == BandSolverMethod::davidson) {
            corrections_.emplace(hamiltonian_, workspace_, linear_algebra, bands,
                                 detail::corrections_that_fit(basis, bands, options.davidson),
                                 ProductPrecision::native);
        }
    }

    // The Hamiltonian and the solver refer to the workspace in this object.
    SinglePrecisionSolver(const SinglePrecisionSolver&) = delete;
    SinglePrecisionSolver& operator=(const SinglePrecisionSolver&) = delete;

    /// Replaces psi by p(H) psi as chebyshev_filter does, working in single precision.
    void filter(const FilterInterval& interval, int degree,
                const CoefficientBlock<Complex<double>>& psi) {
        const WorkspaceLoan loan = borrow_scratch();
        const auto lease = workspace_.coefficient_blocks.borrow();
        CoefficientBlock<Complex<float>> single = lease.view();
        convert(psi, single);
        chebyshev_filter(hamiltonian_, interval, degree, workspace_, single);
        convert(single, psi);
    }

    /// Finds corrections as CorrectionSpace::improve does, working in single precision. Only for
    /// BandSolverMethod::davidson. `residuals` must be borrowed from the scratch given to the
    /// constructor, and be all that is in use there.
    double correct(const CoefficientBlock<Complex<double>>& psi,
                   const CoefficientBlock<Complex<double>>& residuals,
                   const BandsToCorrect<double>& bands) {
        if (!corrections_) throw std::logic_error("SinglePrecisionSolver: not built for Davidson");
        const WorkspaceLoan loan(lender_, workspace_, 1);
        const auto single_psi = workspace_.coefficient_blocks.borrow();
        const auto single_residuals = workspace_.coefficient_blocks.borrow();
        convert(psi, single_psi.view());
        convert(residuals, single_residuals.view());
        const double residual =
            corrections_->improve(single_psi.view(), single_residuals.view(), bands);
        convert(single_residuals.view(), residuals);
        return residual;
    }

    /// Gives workspace() its memory, for as long as the returned object lives. Needed to use
    /// any of the parts below. No double-precision scratch can be borrowed meanwhile. What is
    /// borrowed from workspace() must be returned before the loan ends.
    [[nodiscard]] WorkspaceLoan borrow_scratch() { return {lender_, workspace_}; }

    [[nodiscard]] Workspace<float>& workspace() { return workspace_; }
    [[nodiscard]] const Hamiltonian<float>& hamiltonian() const { return hamiltonian_; }
    [[nodiscard]] BandSolver<float>& solver() { return *solver_; }

private:
    /// Building a Hamiltonian plans its FFTs on scratch.
    static Hamiltonian<float> built_on_loan(const PlaneWaveBasis& basis,
                                            const NonlocalProjectors& projectors,
                                            const Vector<double>& local_potential,
                                            Workspace<double>& lender, Workspace<float>& workspace,
                                            LinearAlgebra& linear_algebra) {
        const WorkspaceLoan loan(lender, workspace);
        return {basis, projectors, local_potential, workspace, linear_algebra};
    }

    Workspace<double>& lender_;
    Workspace<float> workspace_;
    Hamiltonian<float> hamiltonian_;
    std::unique_ptr<BandSolver<float>> solver_;
    std::optional<CorrectionSpace<float, double>> corrections_;
};

}  // namespace amped
