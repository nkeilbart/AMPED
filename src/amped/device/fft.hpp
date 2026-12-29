// SPDX-License-Identifier: Apache-2.0
//
// Batched three-dimensional FFTs between real and reciprocal space.
//
// One call transforms every band at every k-point in a block. The transforms are
// planned once, when the object is built, and run in place.
//
// Convention, as usual for plane waves:
//   to_real:        psi(r) = sum_G c(G) exp(+i G.r)          (no scaling)
//   to_reciprocal:  c(G)   = (1/N) sum_r psi(r) exp(-i G.r)  (N = grid points)
// so that to_real followed by to_reciprocal returns the original data.
#pragma once

#include "amped/device/types.hpp"

#include <KokkosFFT.hpp>

namespace amped {

template <RealScalar Real>
class BatchedFft {
public:
    using Block = GridBlock<Complex<Real>>;

    /// Plans transforms for blocks with the same extents as `block`.
    explicit BatchedFft(const Block& block)
        : to_reciprocal_plan_(ExecutionSpace(), block, block, KokkosFFT::Direction::forward,
                              grid_axes),
          to_real_plan_(ExecutionSpace(), block, block, KokkosFFT::Direction::backward, grid_axes) {
    }

    /// Transforms every band in the block from real to reciprocal space, in place.
    void to_reciprocal(const Block& block) const {
        KokkosFFT::execute(to_reciprocal_plan_, block, block, KokkosFFT::Normalization::forward);
    }

    /// As to_reciprocal, but without the division by the number of grid points.
    ///
    /// The division is a separate pass over the data. A caller that follows the
    /// transform with its own pointwise kernel should use this and multiply by
    /// inverse_grid_size() there instead.
    void to_reciprocal_unscaled(const Block& block) const {
        KokkosFFT::execute(to_reciprocal_plan_, block, block, KokkosFFT::Normalization::none);
    }

    /// 1/N, the factor that to_reciprocal_unscaled leaves out.
    static Real inverse_grid_size(const Block& block) {
        return Real(1) / Real(block.extent(2) * block.extent(3) * block.extent(4));
    }

    /// Transforms every band in the block from reciprocal to real space, in place.
    void to_real(const Block& block) const {
        KokkosFFT::execute(to_real_plan_, block, block, KokkosFFT::Normalization::none);
    }

private:
    using Plan = KokkosFFT::Plan<ExecutionSpace, Block, Block, 3>;

    /// The last three axes of a GridBlock are the grid; the first two are the batch.
    static constexpr KokkosFFT::axis_type<3> grid_axes{-3, -2, -1};

    Plan to_reciprocal_plan_;
    Plan to_real_plan_;
};

}  // namespace amped
