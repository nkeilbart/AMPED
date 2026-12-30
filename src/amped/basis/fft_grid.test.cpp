// SPDX-License-Identifier: Apache-2.0
#include "amped/basis/fft_grid.hpp"

#include <catch2/catch_test_macros.hpp>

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

    REQUIRE(fft_grid_for(cell, 50.5) == GridShape{21, 21, 21});
    REQUIRE(fft_grid_for(cell, 49.0) == GridShape{20, 20, 20});
}

TEST_CASE("each axis of the grid follows its own lattice vector", "[basis][fft_grid]") {
    const double a = 6.283185307179586;
    const Cell cell({{{a, 0, 0}, {0, 2 * a, 0}, {0, 0, 3.5 * a}}});

    // Largest indices 4, 8 and 14: sizes 9, 17 -> 18, 29 -> 30.
    REQUIRE(fft_grid_for(cell, 8.5) == GridShape{9, 18, 30});
}

TEST_CASE("the minimum grid holds the cutoff sphere and nothing more", "[basis][fft_grid]") {
    const double a = 6.283185307179586;
    const Cell cell({{{a, 0, 0}, {0, 2 * a, 0}, {0, 0, 3.5 * a}}});

    REQUIRE(minimum_grid_for(cell, 8.5) == GridShape{9, 17, 29});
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

TEST_CASE("the chosen grid is never slower than the smallest friendly grid", "[basis][fft_grid]") {
    for (int minimum = 1; minimum <= 450; ++minimum) {
        const GridShape smallest = smallest_fft_grid({minimum, minimum, minimum});
        const GridShape chosen = cheapest_fft_grid({minimum, minimum, minimum});

        REQUIRE(chosen[0] >= minimum);
        REQUIRE(is_fft_friendly(chosen[0]));
        REQUIRE(estimated_fft_time(chosen) <= estimated_fft_time(smallest));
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
