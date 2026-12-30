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
//
// A block can be handed to the FFT library in pieces of a few transforms each
// instead of all at once. The result is the same; the speed is not. On a GPU the
// time per grid point rises once a piece no longer fits in the card's cache, and
// falls again for pieces so small that the fixed cost of a call shows. The best
// piece size belongs to the hardware, so it is measured, not assumed: see
// fastest_transforms_per_call.
#pragma once

#include "amped/device/types.hpp"

#include <KokkosFFT.hpp>

#include <optional>
#include <stdexcept>

namespace amped {

template <RealScalar Real>
class BatchedFft {
public:
    using Block = GridBlock<Complex<Real>>;

    /// For transforms_per_call: hand the whole block to the library in one call.
    static constexpr int whole_block = 0;

    /// Plans transforms for blocks with the same extents as `block`, taken
    /// `transforms_per_call` bands at a time. The contents of `block` are not
    /// touched.
    explicit BatchedFft(const Block& block, int transforms_per_call = whole_block)
        : shape_(block, transforms_per_call),
          whole_pieces_(shape_.piece(block, 0, shape_.per_call)) {
        if (shape_.remainder() > 0) {
            last_piece_.emplace(
                shape_.piece(block, shape_.total - shape_.remainder(), shape_.remainder()));
        }
    }

    /// The number of transforms handed to the library in one call.
    [[nodiscard]] int transforms_per_call() const { return shape_.per_call; }

    /// Transforms every band in the block from real to reciprocal space, in place.
    void to_reciprocal(const Block& block) const {
        run(block, KokkosFFT::Direction::forward, KokkosFFT::Normalization::forward);
    }

    /// As to_reciprocal, but without the division by the number of grid points.
    ///
    /// The division is a separate pass over the data. A caller that follows the
    /// transform with its own pointwise kernel should use this and multiply by
    /// inverse_grid_size() there instead.
    void to_reciprocal_unscaled(const Block& block) const {
        run(block, KokkosFFT::Direction::forward, KokkosFFT::Normalization::none);
    }

    /// 1/N, the factor that to_reciprocal_unscaled leaves out.
    static Real inverse_grid_size(const Block& block) {
        return Real(1) / Real(block.extent(2) * block.extent(3) * block.extent(4));
    }

    /// Transforms every band in the block from reciprocal to real space, in place.
    void to_real(const Block& block) const {
        run(block, KokkosFFT::Direction::backward, KokkosFFT::Normalization::none);
    }

    /// Measures which number of transforms per call is fastest on this machine
    /// for blocks like `scratch`, by timing a few round trips for the whole block
    /// and for pieces of a half, a quarter and so on.
    ///
    /// Call it once at setup and pass the result to the constructor. The
    /// contents of `scratch` are overwritten.
    static int fastest_transforms_per_call(const Block& scratch) {
        Kokkos::deep_copy(scratch, Complex<Real>(0));
        const int total = static_cast<int>(scratch.extent(0) * scratch.extent(1));
        const std::size_t transform_bytes = scratch.size() / total * sizeof(Complex<Real>);

        int fastest = total;
        double fastest_seconds = round_trip_seconds(scratch, total);
        for (int count = (total + 1) / 2; count < fastest; count = (count + 1) / 2) {
            if (count * transform_bytes < smallest_piece_bytes) break;
            const double seconds = round_trip_seconds(scratch, count);
            if (seconds < (1.0 - worthwhile_gain) * fastest_seconds) {
                fastest = count;
                fastest_seconds = seconds;
            }
            if (count == 1) break;
        }
        return fastest;
    }

private:
    using Plan = KokkosFFT::Plan<ExecutionSpace, Block, Block, 3>;

    /// The last three axes of a GridBlock are the grid; the first two are the batch.
    static constexpr KokkosFFT::axis_type<3> grid_axes{-3, -2, -1};

    /// Pieces smaller than this are not tried: the cost of a call dominates.
    static constexpr std::size_t smallest_piece_bytes = std::size_t(1) << 20;

    /// A smaller piece is chosen only if it is faster by more than this
    /// fraction, so that timing noise does not split a block for nothing.
    static constexpr double worthwhile_gain = 0.05;

    /// How a block is cut into pieces of whole transforms.
    struct Shape {
        std::size_t kpoints, bands;
        int total;     ///< transforms in a block: k-points times bands
        int per_call;  ///< transforms in each piece but the last
        std::size_t nx, ny, nz;

        Shape(const Block& block, int transforms_per_call)
            : kpoints(block.extent(0)),
              bands(block.extent(1)),
              total(static_cast<int>(kpoints * bands)),
              per_call(transforms_per_call == whole_block ? total : transforms_per_call),
              nx(block.extent(2)),
              ny(block.extent(3)),
              nz(block.extent(4)) {
            if (per_call < 1 || per_call > total) {
                throw std::invalid_argument(
                    "BatchedFft: transforms_per_call must be between 1 and the number of "
                    "transforms in the block");
            }
        }

        /// Throws unless `block` has the extents that the plans were made for.
        void require_same(const Block& block) const {
            const bool same = block.extent(0) == kpoints && block.extent(1) == bands &&
                              block.extent(2) == nx && block.extent(3) == ny &&
                              block.extent(4) == nz && block.span_is_contiguous();
            if (!same) {
                throw std::invalid_argument(
                    "BatchedFft: the block differs from the one the plans were made for");
            }
        }

        /// Transforms left over after the pieces of per_call.
        [[nodiscard]] int remainder() const { return total % per_call; }

        /// The part of `block` holding `count` transforms from number `first` on.
        [[nodiscard]] Block piece(const Block& block, int first, int count) const {
            return Block(block.data() + first * nx * ny * nz, 1, count, nx, ny, nz);
        }
    };

    /// The plans for one piece size, in both directions.
    struct Plans {
        explicit Plans(const Block& piece)
            : to_reciprocal(ExecutionSpace(), piece, piece, KokkosFFT::Direction::forward,
                            grid_axes),
              to_real(ExecutionSpace(), piece, piece, KokkosFFT::Direction::backward, grid_axes) {}

        [[nodiscard]] const Plan& plan(KokkosFFT::Direction direction) const {
            return direction == KokkosFFT::Direction::forward ? to_reciprocal : to_real;
        }

        Plan to_reciprocal;
        Plan to_real;
    };

    void run(const Block& block, KokkosFFT::Direction direction,
             KokkosFFT::Normalization normalization) const {
        shape_.require_same(block);
        const int last_whole_piece = shape_.total - shape_.remainder();
        for (int first = 0; first < last_whole_piece; first += shape_.per_call) {
            const Block piece = shape_.piece(block, first, shape_.per_call);
            KokkosFFT::execute(whole_pieces_.plan(direction), piece, piece, normalization);
        }
        if (last_piece_) {
            const Block piece = shape_.piece(block, last_whole_piece, shape_.remainder());
            KokkosFFT::execute(last_piece_->plan(direction), piece, piece, normalization);
        }
    }

    /// Wall time of one round trip over `scratch`, `count` transforms per call.
    static double round_trip_seconds(const Block& scratch, int count) {
        constexpr int repetitions = 3;
        const BatchedFft fft(scratch, count);
        const auto round_trip = [&] {
            fft.to_reciprocal_unscaled(scratch);
            fft.to_real(scratch);
        };
        round_trip();
        Kokkos::fence();
        const Kokkos::Timer timer;
        for (int r = 0; r < repetitions; ++r) round_trip();
        Kokkos::fence();
        return timer.seconds() / repetitions;
    }

    Shape shape_;
    Plans whole_pieces_;
    std::optional<Plans> last_piece_;
};

}  // namespace amped
