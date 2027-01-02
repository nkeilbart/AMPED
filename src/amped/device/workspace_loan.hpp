// SPDX-License-Identifier: Apache-2.0
//
// Single-precision scratch in the memory of double-precision scratch.
//
// A calculation with bands in double precision does part of its work in single. The scratch
// of the two is never needed at the same time, so single precision needs no memory of its
// own: an array of doubles has room for two arrays of floats with the same extents.
//
// While a loan lasts, nothing can be borrowed from the double-precision workspace. When it
// ends, nothing can be borrowed from the single-precision one: either is an exception. Ending a
// loan while its arrays are still borrowed stops the program. A copy of an array that outlives
// its lease is not noticed, as with any scratch.
#pragma once

#include "amped/device/workspace.hpp"

#include <vector>

namespace amped {

namespace detail {

/// The loan of one pool: every array of `lender` becomes two of `borrower`.
template <typename DoubleView, typename SingleView>
class PoolLoan {
public:
    /// Lends all arrays but `kept`, which the caller has in use.
    PoolLoan(ScratchPool<DoubleView>& lender, ScratchPool<SingleView>& borrower, int kept = 0)
        : borrower_(borrower) {
        std::vector<SingleView> arrays;
        for (int i = kept; i < lender.size(); ++i) {
            leases_.push_back(lender.borrow());
            const DoubleView& array = leases_.back().view();
            auto* const memory = reinterpret_cast<typename SingleView::pointer_type>(array.data());
            arrays.emplace_back(memory, array.layout());
            arrays.emplace_back(memory + array.span(), array.layout());
        }
        borrower_.take_over(std::move(arrays));
    }
    ~PoolLoan() {
        if (borrower_.any_in_use()) Kokkos::abort("WorkspaceLoan: ended with arrays in use");
        borrower_.take_over({});
    }

    PoolLoan(const PoolLoan&) = delete;
    PoolLoan& operator=(const PoolLoan&) = delete;

private:
    ScratchPool<SingleView>& borrower_;
    std::vector<typename ScratchPool<DoubleView>::Lease> leases_;
};

}  // namespace detail

/// Gives `borrower` the memory of `lender` until this object goes out of scope. No array of
/// `lender` may be in use when the loan begins, and none of `borrower` when it ends.
///
/// The exception are `kept_blocks` coefficient blocks: as many must be in use when the loan
/// begins, and they remain with `lender`.
///
/// Allocates no array. What the arrays hold is lost, in both directions.
class WorkspaceLoan {
public:
    WorkspaceLoan(Workspace<double>& lender, Workspace<float>& borrower, int kept_blocks = 0)
        : coefficient_blocks_(lender.coefficient_blocks, borrower.coefficient_blocks, kept_blocks),
          one_band_blocks_(lender.one_band_blocks, borrower.one_band_blocks),
          grid_blocks_(lender.grid_blocks, borrower.grid_blocks),
          band_matrices_(lender.band_matrices, borrower.band_matrices),
          projection_batches_(lender.projection_batches, borrower.projection_batches) {}

private:
    using D = Complex<double>;
    using S = Complex<float>;

    detail::PoolLoan<CoefficientBlock<D>, CoefficientBlock<S>> coefficient_blocks_;
    detail::PoolLoan<CoefficientBlock<D>, CoefficientBlock<S>> one_band_blocks_;
    detail::PoolLoan<GridBlock<D>, GridBlock<S>> grid_blocks_;
    detail::PoolLoan<DenseMatrixBatch<D>, DenseMatrixBatch<S>> band_matrices_;
    detail::PoolLoan<DenseMatrixBatch<D>, DenseMatrixBatch<S>> projection_batches_;
};

}  // namespace amped
