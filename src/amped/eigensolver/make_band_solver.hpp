// SPDX-License-Identifier: Apache-2.0
//
// The choice of an eigensolver, and what each needs of the memory it is given.
#pragma once

#include "amped/eigensolver/chebyshev_solver.hpp"
#include "amped/eigensolver/davidson_solver.hpp"

#include <memory>

namespace amped {

enum class BandSolverMethod {
    /// eigensolver/chebyshev_solver.hpp
    chebyshev,
    /// eigensolver/davidson_solver.hpp
    davidson,
};

struct BandSolverOptions {
    BandSolverMethod method = BandSolverMethod::davidson;
    ChebyshevOptions chebyshev;
    DavidsonOptions davidson;
};

/// How many scratch blocks of the size of all bands the solver borrows at once: what
/// WorkspaceShape::coefficient_blocks has to be. `mixed_precision` is whether it leaves to single
/// precision what it can.
constexpr int scratch_blocks_for(const BandSolverOptions& options, bool mixed_precision) {
    if (options.method == BandSolverMethod::chebyshev) return 2;
    return mixed_precision ? davidson_scratch_blocks_mixed(options.davidson)
                           : davidson_scratch_blocks(options.davidson);
}

/// The largest matrix the solver works with: what LinearAlgebraShape::max_dimension has to be.
constexpr int matrix_dimension_for(const BandSolverOptions& options, int bands) {
    return options.method == BandSolverMethod::davidson
               ? davidson_matrix_dimension(options.davidson, bands)
               : bands;
}

/// The solver that `options` asks for, for `bands` bands. The arguments are those of BandSolver.
template <RealScalar Real>
std::unique_ptr<BandSolver<Real>> make_band_solver(const BandSolverOptions& options,
                                                   const Hamiltonian<Real>& hamiltonian,
                                                   Workspace<Real>& workspace,
                                                   LinearAlgebra& linear_algebra, int bands,
                                                   ProductPrecision precision) {
    if (options.method == BandSolverMethod::davidson) {
        return std::make_unique<DavidsonSolver<Real>>(hamiltonian, workspace, linear_algebra, bands,
                                                      options.davidson, precision);
    }
    return std::make_unique<ChebyshevSolver<Real>>(hamiltonian, workspace, linear_algebra,
                                                   options.chebyshev, precision);
}

}  // namespace amped
