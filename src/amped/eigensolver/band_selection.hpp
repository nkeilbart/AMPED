// SPDX-License-Identifier: Apache-2.0
//
// Which bands an eigensolver still works on.
//
// Bands converge at different speeds, and work on those that have converged is wasted. The
// unfinished bands of every k-point are kept side by side, in slots 0, 1, 2 ... of a block that
// has as many slots as the k-point with the most unfinished bands needs. At the other k-points the
// last slots are empty.
#pragma once

#include "amped/device/parallel.hpp"

namespace amped {

/// The handles to the two tables of a BandSelection, for use in a kernel.
struct SelectedBands {
    static constexpr int none = -1;

    /// band(slot, k): the band in a slot, or none.
    VectorBatch<int> band;
    /// previous_slot(slot, k): where that band was before the last call of keep().
    VectorBatch<int> previous_slot;
    /// Slots in use at the k-point that needs most.
    int slots = 0;
};

namespace detail {

/// Moves the bands that stay to the front, in order, and counts them. `finished(band, k)` is
/// not zero for those that do not. Returns the most that stay at any k-point.
inline int keep_unfinished(const SelectedBands& selected, const VectorBatch<int>& finished) {
    return max_over<int>(
        "keep_unfinished", extents(selected.band.extent(1)), AMPED_KERNEL(int k, int& most) {
            int kept = 0;
            for (int slot = 0; slot < selected.slots; ++slot) {
                const int band = selected.band(slot, k);
                if (band == SelectedBands::none || finished(band, k) != 0) continue;
                selected.band(kept, k) = band;
                selected.previous_slot(kept, k) = slot;
                ++kept;
            }
            for (int slot = kept; slot < selected.slots; ++slot) {
                selected.band(slot, k) = SelectedBands::none;
                selected.previous_slot(slot, k) = SelectedBands::none;
            }
            most = Kokkos::max(most, kept);
        });
}

}  // namespace detail

class BandSelection {
public:
    BandSelection(int bands, int kpoints)
        : selected_{.band = VectorBatch<int>("amped::BandSelection::band", bands, kpoints),
                    .previous_slot =
                        VectorBatch<int>("amped::BandSelection::previous_slot", bands, kpoints)} {}

    /// Selects every band, each in the slot of its number.
    void select_all() {
        const SelectedBands selected = selected_;
        for_each(
            "select_all", extents(selected.band.extent(0), selected.band.extent(1)),
            AMPED_KERNEL(int band, int k) {
                selected.band(band, k) = band;
                selected.previous_slot(band, k) = band;
            });
        selected_.slots = static_cast<int>(selected.band.extent(0));
    }

    /// Drops the bands for which finished(band, k) is not zero.
    void drop(const VectorBatch<int>& finished) {
        selected_.slots = detail::keep_unfinished(selected_, finished);
    }

    [[nodiscard]] const SelectedBands& selected() const { return selected_; }
    [[nodiscard]] int slots() const { return selected_.slots; }

private:
    SelectedBands selected_;
};

}  // namespace amped
