// SPDX-License-Identifier: Apache-2.0
//
// Scratch memory, allocated once and lent out.
//
// Nothing in the SCF loop allocates. Instead, every temporary array comes from
// the Workspace, which is built at setup. A module borrows a block for as long
// as it needs one and the block returns to the pool automatically. Borrowing a
// block that is already in use is an error, so two modules can never write to
// the same scratch at once.
#pragma once

#include "amped/device/types.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace amped {

/// A fixed set of identically shaped arrays that are lent out one at a time.
template <typename ViewType>
class ScratchPool {
public:
    /// Exclusive use of one array, until this object goes out of scope.
    class Lease {
    public:
        ~Lease() {
            if (pool_ != nullptr) pool_->in_use_[slot_] = false;
        }

        Lease(Lease&& other) noexcept : pool_(other.pool_), slot_(other.slot_) {
            other.pool_ = nullptr;
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease& operator=(Lease&&) = delete;

        [[nodiscard]] const ViewType& view() const { return pool_->views_[slot_]; }

        /// Trades arrays with the caller: afterwards `other` refers to the memory this
        /// lease held, and the lease to the memory `other` held.
        ///
        /// A routine that computes its result into scratch uses this to hand the result
        /// over without copying it. Only the two handles change, so any other handle to
        /// the caller's old array now refers to scratch.
        void exchange(ViewType& other) const {
            ViewType& mine = pool_->views_[slot_];
            if (mine.layout() != other.layout()) {
                throw std::invalid_argument("Lease::exchange: the arrays differ in shape");
            }
            std::swap(mine, other);
        }

    private:
        friend class ScratchPool;
        Lease(ScratchPool& pool, std::size_t slot) : pool_(&pool), slot_(slot) {}

        ScratchPool* pool_;
        std::size_t slot_;
    };

    /// A pool without arrays, to be filled by take_over().
    ScratchPool() = default;

    /// Allocates `count` arrays with the given extents. Contents are not initialized.
    template <typename... Counts>
    ScratchPool(const std::string& label, int count, Counts... extents) {
        for (int i = 0; i < count; ++i) {
            views_.emplace_back(
                Kokkos::view_alloc(Kokkos::WithoutInitializing, label + std::to_string(i)),
                extents...);
        }
        in_use_.assign(views_.size(), false);
    }

    // A copy would lend out the same memory a second time, and moving the pool
    // would leave its leases pointing at the old place.
    ScratchPool(const ScratchPool&) = delete;
    ScratchPool& operator=(const ScratchPool&) = delete;

    /// Lends out a free array. Throws if every array is already in use.
    Lease borrow() {
        for (std::size_t slot = 0; slot < views_.size(); ++slot) {
            if (!in_use_[slot]) {
                in_use_[slot] = true;
                return Lease(*this, slot);
            }
        }
        throw std::runtime_error("ScratchPool: every array is already in use");
    }

    /// Lends out `arrays` from now on instead of the present ones, none of which may be in
    /// use. An empty list leaves nothing to borrow.
    void take_over(std::vector<ViewType> arrays) {
        views_ = std::move(arrays);
        in_use_.assign(views_.size(), false);
    }

    [[nodiscard]] bool any_in_use() const {
        return std::ranges::find(in_use_, true) != in_use_.end();
    }

    [[nodiscard]] int size() const { return static_cast<int>(views_.size()); }

private:
    std::vector<ViewType> views_;
    std::vector<bool> in_use_;
};

/// The sizes that determine how much scratch a run needs.
struct WorkspaceShape {
    int kpoints = 1;                      ///< k-points handled in one batch
    int bands = 1;                        ///< bands per k-point
    int coefficients = 1;                 ///< plane-wave coefficients per band
    std::array<int, 3> grid = {1, 1, 1};  ///< FFT grid points along x, y, z
    int fft_bands = 1;                    ///< bands transformed to the grid at once
    int projectors = 0;                   ///< projectors of all atoms together

    int coefficient_blocks = 2;  ///< wavefunction-sized scratch blocks
    int one_band_blocks = 3;     ///< scratch blocks for one band per k-point
    int grid_blocks = 1;         ///< grid-sized scratch blocks
    int band_matrices = 1;       ///< bands x bands scratch matrices, one per k-point
    int projection_batches = 2;  ///< projectors x bands scratch matrices, one per k-point
};

/// All scratch memory of a run, for one precision.
template <RealScalar Real>
struct Workspace {
    /// Without memory of its own: it has scratch only during a WorkspaceLoan
    /// (device/workspace_loan.hpp).
    Workspace() = default;

    explicit Workspace(const WorkspaceShape& shape)
        : coefficient_blocks("amped::scratch::coefficients", shape.coefficient_blocks,
                             shape.kpoints, shape.bands, shape.coefficients),
          one_band_blocks("amped::scratch::one_band", shape.one_band_blocks, shape.kpoints, 1,
                          shape.coefficients),
          grid_blocks("amped::scratch::grid", shape.grid_blocks, shape.kpoints, shape.fft_bands,
                      shape.grid[0], shape.grid[1], shape.grid[2]),
          band_matrices("amped::scratch::band_matrix", shape.band_matrices, shape.bands,
                        shape.bands, shape.kpoints),
          projection_batches("amped::scratch::projections", shape.projection_batches,
                             shape.projectors, shape.bands, shape.kpoints) {}

    ScratchPool<CoefficientBlock<Complex<Real>>> coefficient_blocks;
    ScratchPool<CoefficientBlock<Complex<Real>>> one_band_blocks;
    ScratchPool<GridBlock<Complex<Real>>> grid_blocks;
    ScratchPool<DenseMatrixBatch<Complex<Real>>> band_matrices;
    ScratchPool<DenseMatrixBatch<Complex<Real>>> projection_batches;
};

}  // namespace amped
