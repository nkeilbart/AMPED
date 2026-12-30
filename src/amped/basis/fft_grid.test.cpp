// SPDX-License-Identifier: Apache-2.0
#include "amped/basis/fft_grid.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <numbers>
#include <stdexcept>

namespace amped::fft_grid_test {

TEST_CASE("FFT-friendly sizes have only the factors 2, 3, 5 and 7", "[basis][fft_grid]") {
    for (const int size : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 36, 49, 105, 1024}) {
        REQUIRE(is_fft_friendly(size));
    }
    for (const int size : {0, -4, 11, 13, 22, 23, 26, 121, 1023}) {
        REQUIRE_FALSE(is_fft_friendly(size));
    }
}

TEST_CASE("next_fft_size rounds up to the nearest friendly size", "[basis][fft_grid]") {
    REQUIRE(next_fft_size(-3) == 1);
    REQUIRE(next_fft_size(1) == 1);
    REQUIRE(next_fft_size(11) == 12);
    REQUIRE(next_fft_size(19) == 20);
    REQUIRE(next_fft_size(22) == 24);
    REQUIRE(next_fft_size(37) == 40);
    REQUIRE(next_fft_size(64) == 64);
    REQUIRE(next_fft_size(121) == 125);
}

TEST_CASE("the grid of a cubic cell follows from the cutoff sphere", "[basis][fft_grid]") {
    // |G| <= sqrt(2 * 50.5) = 10.05 and |a| = 2 pi, so the Miller indices reach 10
    // and 21 points are needed.
    const double a = 6.283185307179586;
    const Cell cell({{{a, 0, 0}, {0, a, 0}, {0, 0, a}}});

    REQUIRE(fft_grid_for(cell, 50.5, GridChoice::smallest) == GridShape{21, 21, 21});
    REQUIRE(fft_grid_for(cell, 49.0, GridChoice::smallest) == GridShape{20, 20, 20});
}

TEST_CASE("each axis of the grid follows its own lattice vector", "[basis][fft_grid]") {
    const double a = 6.283185307179586;
    const Cell cell({{{a, 0, 0}, {0, 2 * a, 0}, {0, 0, 3.5 * a}}});

    // Largest indices 4, 8 and 14: sizes 9, 17 -> 18, 29 -> 30.
    REQUIRE(fft_grid_for(cell, 8.5, GridChoice::smallest) == GridShape{9, 18, 30});
}

TEST_CASE("the minimum grid holds the cutoff sphere and nothing more", "[basis][fft_grid]") {
    const double a = 6.283185307179586;
    const Cell cell({{{a, 0, 0}, {0, 2 * a, 0}, {0, 0, 3.5 * a}}});

    REQUIRE(minimum_grid_for(cell, 8.5) == GridShape{9, 17, 29});
}

TEST_CASE("the minimum grid of a skewed cell is that of a search over all G", "[basis][fft_grid]") {
    const double h = 10.2 / 2;
    const double hexagonal = 7.3;
    const std::array<Cell, 4> cells = {
        Cell({{{0, h, h}, {h, 0, h}, {h, h, 0}}}),
        Cell({{{hexagonal, 0, 0},
               {-hexagonal / 2, hexagonal * std::numbers::sqrt3 / 2, 0},
               {0, 0, 11.8}}}),
        Cell({{{6.1, 0.3, -0.2}, {0.9, 7.4, 0.5}, {-0.4, 1.1, 8.3}}}),
        Cell({{{8, 0, 0}, {7, 3, 0}, {6, 2, 4}}})};

    const int reach = 40;  // The largest index in these cases is 37.
    for (const Cell& cell : cells) {
        for (const double cutoff : {4.0, 27.0, 46.0, 156.0, 196.0}) {
            GridShape largest{};
            for (int m1 = -reach; m1 <= reach; ++m1) {
                for (int m2 = -reach; m2 <= reach; ++m2) {
                    for (int m3 = -reach; m3 <= reach; ++m3) {
                        const Vector3 g = cell.wave_vector({1.0 * m1, 1.0 * m2, 1.0 * m3});
                        if (0.5 * dot(g, g) > cutoff) continue;
                        largest[0] = std::max(largest[0], m1);
                        largest[1] = std::max(largest[1], m2);
                        largest[2] = std::max(largest[2], m3);
                    }
                }
            }
            const GridShape expected = {2 * largest[0] + 1, 2 * largest[1] + 1, 2 * largest[2] + 1};
            REQUIRE(minimum_grid_for(cell, cutoff) == expected);
        }
    }
}

TEST_CASE("a larger grid is chosen when its FFT is faster", "[basis][fft_grid]") {
    // Measured: 64 is much faster per point than 63, 80 than 75, 100 than 98.
    REQUIRE(cheapest_fft_grid({61, 61, 61}) == GridShape{64, 64, 64});
    REQUIRE(cheapest_fft_grid({73, 73, 73}) == GridShape{80, 80, 80});
    REQUIRE(cheapest_fft_grid({97, 97, 97}) == GridShape{100, 100, 100});
}

TEST_CASE("the smallest grid is kept when nothing larger is faster", "[basis][fft_grid]") {
    REQUIRE(cheapest_fft_grid({23, 23, 23}) == GridShape{24, 24, 24});
    REQUIRE(cheapest_fft_grid({79, 79, 79}) == GridShape{80, 80, 80});
}

TEST_CASE("each axis is chosen for its own minimum", "[basis][fft_grid]") {
    REQUIRE(cheapest_fft_grid({61, 23, 97}) == GridShape{64, 24, 100});
}

TEST_CASE("no other grid of friendly sizes is estimated to be faster", "[basis][fft_grid]") {
    // Tried are all larger sizes along one axis, and all larger cubes. Sizes below 8
    // are not in the table of measured costs.
    for (int minimum = 8; minimum <= 400; ++minimum) {
        const GridShape chosen = cheapest_fft_grid({minimum, minimum, minimum});
        REQUIRE(chosen[0] >= minimum);
        REQUIRE(is_fft_friendly(chosen[0]));
        for (int size = minimum; size <= 2 * minimum; ++size) {
            if (!is_fft_friendly(size)) continue;
            REQUIRE(estimated_fft_time(chosen) <= estimated_fft_time({size, chosen[1], chosen[2]}));
            REQUIRE(estimated_fft_time(chosen) <= estimated_fft_time({size, size, size}));
        }
    }
}

TEST_CASE("sizes beyond the measured table fall back to the smallest", "[basis][fft_grid]") {
    REQUIRE(cheapest_fft_grid({401, 401, 401}) == GridShape{405, 405, 405});
}

TEST_CASE("the cost-based choice can be turned off", "[basis][fft_grid]") {
    // |G| <= sqrt(2 * 470) = 30.7 with |a| = 2 pi: Miller indices reach 30, so
    // 61 points are needed. 63 is the smallest friendly size, 64 the fastest.
    const double a = 6.283185307179586;
    const Cell cell({{{a, 0, 0}, {0, a, 0}, {0, 0, a}}});

    REQUIRE(fft_grid_for(cell, 470.0, GridChoice::fastest) == GridShape{64, 64, 64});
    REQUIRE(fft_grid_for(cell, 470.0, GridChoice::smallest) == GridShape{63, 63, 63});

    // Without an argument the choice is the one the code was built with.
    REQUIRE(fft_grid_for(cell, 470.0) == fft_grid_for(cell, 470.0, default_grid_choice));
}

TEST_CASE("largest_miller_index leaves out the unpaired index", "[basis][fft_grid]") {
    REQUIRE(largest_miller_index({9, 18, 30}) == GridShape{4, 8, 14});
}

TEST_CASE("a cutoff that is not positive is rejected", "[basis][fft_grid]") {
    const Cell cell({{{5, 0, 0}, {0, 5, 0}, {0, 0, 5}}});
    REQUIRE_THROWS_AS(fft_grid_for(cell, 0.0), std::invalid_argument);
}

}  // namespace amped::fft_grid_test
