// SPDX-License-Identifier: Apache-2.0
#include "amped/basis/fft_grid.hpp"

#include "amped/basis/cutoff.hpp"
#include "amped/basis/fft_size_costs.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace amped {

namespace {

/// Cost assumed for a size outside the measured table, in nanoseconds per
/// point: a typical value for the largest measured sizes. Giving every
/// unmeasured size the same cost makes the smallest of them the cheapest.
constexpr double unmeasured_cost = 0.6;

double cost_per_point(int size) {
    for (const FftSizeCost& entry : fft_size_costs) {
        if (entry.size == size) return entry.nanoseconds_per_point;
    }
    return unmeasured_cost;
}

/// The sizes worth considering for an axis that needs `minimum` points: the
/// FFT-friendly sizes up to a quarter above the smallest one. A larger grid
/// has so many more points that no saving per point makes up for it.
std::vector<int> candidate_sizes(int minimum) {
    const int smallest = next_fft_size(minimum);
    const int largest = smallest + smallest / 4;

    std::vector<int> candidates;
    for (int size = smallest; size <= largest; ++size) {
        if (is_fft_friendly(size)) candidates.push_back(size);
    }
    return candidates;
}

/// A bound on the Miller index m_i of any G within the cutoff: m_i = G . a_i / (2 pi),
/// so |m_i| <= |G| |a_i| / (2 pi).
int index_bound(const Cell& cell, double cutoff, int axis) {
    const double largest_wave_vector = std::sqrt(2 * bounding_cutoff(cutoff));
    const double lattice_length = norm(cell.lattice_vectors()[axis]);
    return static_cast<int>(
        std::floor(largest_wave_vector * lattice_length / (2 * std::numbers::pi)));
}

/// The largest Miller index along `axis` that a G within the cutoff really has. In a
/// cell that is not orthogonal it can be below the bound: the bound is reached in the
/// direction of a_i, where there may be no G. The search goes down from the bound,
/// one plane of G vectors after another, until a plane holds one within the cutoff.
int largest_index_within(const Cell& cell, double cutoff, int axis) {
    const int second = (axis + 1) % 3;
    const int third = (axis + 2) % 3;
    const int second_bound = index_bound(cell, cutoff, second);
    const int third_bound = index_bound(cell, cutoff, third);

    const auto plane_reaches_cutoff = [&](int index) {
        Vector3 miller{};
        miller[axis] = index;
        for (int m = -second_bound; m <= second_bound; ++m) {
            for (int n = -third_bound; n <= third_bound; ++n) {
                miller[second] = m;
                miller[third] = n;
                const Vector3 g = cell.wave_vector(miller);
                if (within_cutoff(0.5 * dot(g, g), cutoff)) return true;
            }
        }
        return false;
    };

    int index = index_bound(cell, cutoff, axis);
    while (index > 0 && !plane_reaches_cutoff(index)) --index;
    return index;
}

}  // namespace

bool is_fft_friendly(int n) {
    if (n < 1) return false;
    for (const int prime : {2, 3, 5, 7}) {
        while (n % prime == 0) n /= prime;
    }
    return n == 1;
}

int next_fft_size(int minimum) {
    int size = (minimum < 1) ? 1 : minimum;
    while (!is_fft_friendly(size)) ++size;
    return size;
}

GridShape smallest_fft_grid(const GridShape& minimum) {
    return {next_fft_size(minimum[0]), next_fft_size(minimum[1]), next_fft_size(minimum[2])};
}

GridShape minimum_grid_for(const Cell& cell, double cutoff) {
    if (!(cutoff > 0)) throw std::invalid_argument("fft grid: the cutoff must be positive");

    GridShape grid{};
    for (int axis = 0; axis < 3; ++axis) {
        // Indices -largest ... +largest need this many points.
        grid[axis] = 2 * largest_index_within(cell, cutoff, axis) + 1;
    }
    return grid;
}

double estimated_fft_time(const GridShape& grid) {
    const double points = static_cast<double>(grid[0]) * grid[1] * grid[2];
    const double mean_cost_per_point =
        (cost_per_point(grid[0]) + cost_per_point(grid[1]) + cost_per_point(grid[2])) / 3;
    return points * mean_cost_per_point;
}

GridShape cheapest_fft_grid(const GridShape& minimum) {
    // The first candidate along each axis is the smallest, so the search starts
    // from the smallest grid and moves away from it only for a real saving.
    GridShape best = smallest_fft_grid(minimum);
    double best_time = estimated_fft_time(best);

    for (const int n1 : candidate_sizes(minimum[0])) {
        for (const int n2 : candidate_sizes(minimum[1])) {
            for (const int n3 : candidate_sizes(minimum[2])) {
                const GridShape grid = {n1, n2, n3};
                const double time = estimated_fft_time(grid);
                if (time < best_time) {
                    best = grid;
                    best_time = time;
                }
            }
        }
    }
    return best;
}

GridShape fft_grid_for(const Cell& cell, double cutoff, GridChoice choice) {
    const GridShape minimum = minimum_grid_for(cell, cutoff);
    return choice == GridChoice::smallest ? smallest_fft_grid(minimum) : cheapest_fft_grid(minimum);
}

}  // namespace amped
