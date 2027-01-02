// SPDX-License-Identifier: Apache-2.0
#include "amped/eigensolver/band_selection.hpp"

#include "amped/testing/helpers.hpp"

#include <catch2/catch_test_macros.hpp>

#include <vector>

namespace amped::band_selection_test {

namespace {

constexpr int bands = 4;
constexpr int none = SelectedBands::none;

std::vector<int> column(const VectorBatch<int>& values, int k) {
    const auto host = host_copy(values);
    std::vector<int> result(bands);
    for (int i = 0; i < bands; ++i) result[i] = host(i, k);
    return result;
}

/// The marks of finished bands at two k-points.
VectorBatch<int> marks(const std::vector<int>& first, const std::vector<int>& second) {
    VectorBatch<int> finished("finished", bands, 2);
    copy_from_host(first, vector_at(finished, 0));
    copy_from_host(second, vector_at(finished, 1));
    return finished;
}

}  // namespace

TEST_CASE("unfinished bands move up into the free slots", "[eigensolver]") {
    BandSelection selection(bands, 2);
    selection.select_all();
    REQUIRE(selection.slots() == bands);
    REQUIRE(column(selection.selected().band, 1) == std::vector<int>{0, 1, 2, 3});

    selection.drop(marks({1, 0, 1, 0}, {0, 0, 1, 0}));
    REQUIRE(selection.slots() == 3);  // as many as the second k-point needs
    REQUIRE(column(selection.selected().band, 0) == std::vector<int>{1, 3, none, none});
    REQUIRE(column(selection.selected().band, 1) == std::vector<int>{0, 1, 3, none});

    // The marks belong to bands, not to slots, and bands dropped before stay out.
    selection.drop(marks({0, 1, 0, 0}, {1, 0, 0, 0}));
    REQUIRE(selection.slots() == 2);
    REQUIRE(column(selection.selected().band, 0) == std::vector<int>{3, none, none, none});
    REQUIRE(column(selection.selected().previous_slot, 0) == std::vector<int>{1, none, none, none});
    REQUIRE(column(selection.selected().band, 1) == std::vector<int>{1, 3, none, none});
    REQUIRE(column(selection.selected().previous_slot, 1) == std::vector<int>{1, 2, none, none});

    selection.drop(marks({1, 1, 1, 1}, {1, 1, 1, 1}));
    REQUIRE(selection.slots() == 0);

    selection.select_all();
    REQUIRE(selection.slots() == bands);
}

}  // namespace amped::band_selection_test
