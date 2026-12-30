// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/mixer.hpp"

#include "amped/device/parallel.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace amped {

namespace {

void require_valid(const MixingOptions& options) {
    if (options.history < 1) {
        throw std::invalid_argument("PulayMixer: the history must hold an iteration");
    }
    if (!(options.step > 0) || !(options.damping_wave_vector >= 0)) {
        throw std::invalid_argument(
            "PulayMixer: the step must be positive and the damping not negative");
    }
}

/// The history that valid options ask for.
MixingHistory empty_history(const PlaneWaveBasis& basis, const MixingOptions& options) {
    require_valid(options);
    return {basis, options.history};
}

/// The numbers of G = 0 and of one of every pair G, -G: the one whose first Miller index
/// that is not zero is positive.
Vector<int> half_of(const PlaneWaveBasis& basis) {
    const auto miller = host_copy(basis.miller_indices());
    std::vector<int> chosen;
    chosen.reserve(basis.size() / 2 + 1);
    for (int g = 0; g < basis.size(); ++g) {
        const std::array<int, 3> m = {miller(0, g, 0), miller(0, g, 1), miller(0, g, 2)};
        if (m >= std::array<int, 3>{0, 0, 0}) chosen.push_back(g);
    }
    Vector<int> half("amped::MixingHistory::half", chosen.size());
    copy_from_host(chosen, half);
    return half;
}

/// Solves the n x n system `matrix` * x = `right`, stored row after row, by
/// Gaussian elimination with row exchanges. The solution replaces `right`. The largest
/// elements of the matrix must be about 1. Returns false if it is singular to rounding.
bool solve_in_place(std::vector<double>& matrix, std::vector<double>& right, int n) {
    constexpr double smallest_pivot = 1e-14;
    const auto at = [&](int row, int column) -> double& { return matrix[row * n + column]; };
    for (int column = 0; column < n; ++column) {
        int pivot = column;
        for (int row = column + 1; row < n; ++row) {
            if (std::abs(at(row, column)) > std::abs(at(pivot, column))) pivot = row;
        }
        if (std::abs(at(pivot, column)) <= smallest_pivot) return false;
        for (int k = 0; k < n; ++k) std::swap(at(column, k), at(pivot, k));
        std::swap(right[column], right[pivot]);

        for (int row = column + 1; row < n; ++row) {
            const double factor = at(row, column) / at(column, column);
            for (int k = column; k < n; ++k) at(row, k) -= factor * at(column, k);
            right[row] -= factor * right[column];
        }
    }
    for (int row = n - 1; row >= 0; --row) {
        for (int k = row + 1; k < n; ++k) right[row] -= at(row, k) * right[k];
        right[row] /= at(row, row);
    }
    return true;
}

/// Keeps the input and its residual as iteration `slot`, from the coefficients of input
/// and output in the fields of the grid.
void store(const DensityGrid& grid, const MixingHistory& history, int slot) {
    const auto& half = history.half;
    const auto& inputs = history.inputs;
    const auto& residuals = history.residuals;
    const auto& coefficients = grid.coefficients();
    for_each(
        "store_iteration", extents(half.extent(0)), AMPED_KERNEL(int i) {
            const Complex<double> input = coefficients(0, 0, half(i));
            inputs(slot, i) = input;
            residuals(slot, i) = coefficients(0, 1, half(i)) - input;
        });
}

/// The electrostatic product <R_i | R_j> of two residuals, up to a constant factor.
double overlap(const DensityGrid& grid, const MixingHistory& history, int first, int second) {
    // kinetic_energy holds |G|^2 / 2.
    const auto& half_g_squared = grid.basis().kinetic_energy();
    const auto& half = history.half;
    const auto& residuals = history.residuals;
    return sum_over<double>(
        "residual_overlap", extents(half.extent(0)), AMPED_KERNEL(int i, double& sum) {
            const double g_squared = 2 * half_g_squared(0, half(i));
            // Input and output hold the same number of electrons: R(0) = 0.
            if (g_squared == 0) return;
            const Complex<double> a = residuals(first, i);
            const Complex<double> b = residuals(second, i);
            sum += (a.real() * b.real() + a.imag() * b.imag()) / g_squared;
        });
}

/// Replaces `density` by the sum of c_i (n_i + P R_i) over the first `count` iterations.
void combine(const DensityGrid& grid, const MixingHistory& history, const MixingOptions& options,
             const std::vector<double>& c, int count, const Vector<double>& density) {
    const auto& coefficients = grid.coefficients();
    const auto& half_g_squared = grid.basis().kinetic_energy();
    const auto& half = history.half;
    const auto& inputs = history.inputs;
    const auto& residuals = history.residuals;
    const double step = options.step;
    const double damped_below = options.damping_wave_vector * options.damping_wave_vector;

    for_each(
        "clear_coefficients", extents(coefficients.extent(2)),
        AMPED_KERNEL(int g) { coefficients(0, 0, g) = Complex<double>(0); });
    for (int slot = 0; slot < count; ++slot) {
        const double weight = c[slot];
        for_each(
            "add_iteration", extents(half.extent(0)), AMPED_KERNEL(int i) {
                const int g = half(i);
                const double g_squared = 2 * half_g_squared(0, g);
                // Twice every G but zero stands for G and -G: the real part of the sum over
                // half of the vectors is then the density.
                const double copies = g_squared == 0 ? 1 : 2;
                // None at G = 0, so that the number of electrons stays exactly the same.
                const double damped_step =
                    g_squared == 0 ? 0 : step * g_squared / (g_squared + damped_below);
                coefficients(0, 0, g) +=
                    copies * weight * (inputs(slot, i) + damped_step * residuals(slot, i));
            });
    }
    grid.to_real(1);
    fill("clear_density", density, 0.0);
    grid.add_real_part(0, 1.0, density);
}

}  // namespace

MixingHistory::MixingHistory(const PlaneWaveBasis& basis, int iterations)
    : half(half_of(basis)),
      inputs("amped::MixingHistory::inputs", iterations, half.extent(0)),
      residuals("amped::MixingHistory::residuals", iterations, half.extent(0)) {}

PulayMixer::PulayMixer(const DensityGrid& grid, const MixingOptions& options)
    : grid_(grid),
      options_(options),
      history_(empty_history(grid.basis(), options)),
      overlaps_(static_cast<std::size_t>(options.history) * options.history),
      matrix_(static_cast<std::size_t>(options.history + 1) * (options.history + 1)),
      coefficients_(options.history + 1) {}

void PulayMixer::mix(const Vector<double>& input, const Vector<double>& output) {
    grid_.load(input, 0);
    grid_.load(output, 1);
    grid_.to_reciprocal(2);

    // The newest iteration takes the place of the oldest once the history is full.
    newest_ = stored_ < options_.history ? stored_ : (newest_ + 1) % options_.history;
    if (stored_ < options_.history) ++stored_;
    store(grid_, history_, newest_);
    for (int j = 0; j < stored_; ++j) {
        const double value = overlap(grid_, history_, newest_, j);
        overlaps_[newest_ * options_.history + j] = value;
        overlaps_[j * options_.history + newest_] = value;
    }

    if (!solve_for_coefficients()) {
        // Start over from the newest iteration alone: a plain mixing step.
        overlaps_[0] = overlaps_[newest_ * options_.history + newest_];
        store(grid_, history_, 0);
        newest_ = 0;
        stored_ = 1;
        coefficients_[0] = 1;
    }
    combine(grid_, history_, options_, coefficients_, stored_, input);
}

bool PulayMixer::solve_for_coefficients() {
    // Minimizing |sum_i c_i R_i|^2 with sum_i c_i = 1 by a Lagrange multiplier:
    //     | <R_i|R_j>  1 | | c      |   | 0 |
    //     |     1      0 | | lambda | = | 1 |
    // The residuals shrink by orders of magnitude over the iterations. So the system is
    // solved for residuals of length one, whose coefficients are c_i / b_i with
    // b_i = |smallest residual| / |R_i|. The b_i then take the place of the ones.
    const auto length = [&](int i) { return std::sqrt(overlaps_[i * options_.history + i]); };
    double smallest = length(newest_);
    for (int i = 0; i < stored_; ++i) smallest = std::min(smallest, length(i));
    if (!(smallest > 0)) return false;

    const int n = stored_ + 1;
    for (int i = 0; i < stored_; ++i) {
        for (int j = 0; j < stored_; ++j) {
            matrix_[i * n + j] = overlaps_[i * options_.history + j] / (length(i) * length(j));
        }
        matrix_[i * n + stored_] = smallest / length(i);
        matrix_[stored_ * n + i] = smallest / length(i);
        coefficients_[i] = 0;
    }
    matrix_[stored_ * n + stored_] = 0;
    coefficients_[stored_] = 1;
    if (!solve_in_place(matrix_, coefficients_, n)) return false;
    for (int i = 0; i < stored_; ++i) coefficients_[i] *= smallest / length(i);
    return true;
}

}  // namespace amped
