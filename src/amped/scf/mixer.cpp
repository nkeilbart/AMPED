// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/mixer.hpp"

#include "amped/device/parallel.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace amped {

namespace {

/// Keeps the input and its residual, output - input, as iteration `slot`.
void store(const Vector<double>& input, const Vector<double>& output, int slot,
           const Table<double>& inputs, const Table<double>& residuals) {
    for_each(
        "store_iteration", extents(input.extent(0)), AMPED_KERNEL(int point) {
            inputs(slot, point) = input(point);
            residuals(slot, point) = output(point) - input(point);
        });
}

/// <R_i | R_j>: the sum over grid points of the product of two residuals.
double overlap(const Table<double>& residuals, int i, int j) {
    return sum_over<double>(
        "residual_overlap", extents(residuals.extent(1)),
        AMPED_KERNEL(int point, double& sum) { sum += residuals(i, point) * residuals(j, point); });
}

/// density += coefficient * (input + step * residual) of iteration `slot`.
void add_iteration(double coefficient, double step, int slot, const Table<double>& inputs,
                   const Table<double>& residuals, const Vector<double>& density) {
    for_each(
        "add_iteration", extents(density.extent(0)), AMPED_KERNEL(int point) {
            density(point) += coefficient * (inputs(slot, point) + step * residuals(slot, point));
        });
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

}  // namespace

PulayMixer::PulayMixer(std::size_t points, int history, double step)
    : history_(history),
      step_(step),
      inputs_("amped::PulayMixer::inputs", history, points),
      residuals_("amped::PulayMixer::residuals", history, points),
      overlaps_(static_cast<std::size_t>(history) * history),
      matrix_(static_cast<std::size_t>(history + 1) * (history + 1)),
      coefficients_(history + 1) {
    if (history < 1) throw std::invalid_argument("PulayMixer: the history must hold an iteration");
}

void PulayMixer::mix(const Vector<double>& input, const Vector<double>& output) {
    if (input.extent(0) != inputs_.extent(1) || output.extent(0) != inputs_.extent(1)) {
        throw std::invalid_argument("PulayMixer: the densities do not match the history");
    }
    // The newest iteration takes the place of the oldest once the history is full.
    newest_ = stored_ < history_ ? stored_ : (newest_ + 1) % history_;
    if (stored_ < history_) ++stored_;
    store(input, output, newest_, inputs_, residuals_);
    for (int j = 0; j < stored_; ++j) {
        const double value = overlap(residuals_, newest_, j);
        overlaps_[newest_ * history_ + j] = value;
        overlaps_[j * history_ + newest_] = value;
    }

    if (!solve_for_coefficients()) {
        // Start over from the newest iteration alone: a plain mixing step.
        overlaps_[0] = overlaps_[newest_ * history_ + newest_];
        store(input, output, 0, inputs_, residuals_);
        newest_ = 0;
        stored_ = 1;
        coefficients_[0] = 1;
    }
    fill("clear_density", input, 0.0);
    for (int i = 0; i < stored_; ++i) {
        add_iteration(coefficients_[i], step_, i, inputs_, residuals_, input);
    }
}

bool PulayMixer::solve_for_coefficients() {
    // Minimizing |sum_i c_i R_i|^2 with sum_i c_i = 1 by a Lagrange multiplier:
    //     | <R_i|R_j>  1 | | c      |   | 0 |
    //     |     1      0 | | lambda | = | 1 |
    // The residuals shrink by orders of magnitude over the iterations. So the system is
    // solved for residuals of length one, whose coefficients are c_i / b_i with
    // b_i = |smallest residual| / |R_i|. The b_i then take the place of the ones.
    const auto length = [&](int i) { return std::sqrt(overlaps_[i * history_ + i]); };
    double smallest = length(newest_);
    for (int i = 0; i < stored_; ++i) smallest = std::min(smallest, length(i));
    if (!(smallest > 0)) return false;

    const int n = stored_ + 1;
    for (int i = 0; i < stored_; ++i) {
        for (int j = 0; j < stored_; ++j) {
            matrix_[i * n + j] = overlaps_[i * history_ + j] / (length(i) * length(j));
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
