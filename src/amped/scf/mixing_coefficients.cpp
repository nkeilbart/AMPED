// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/mixing_coefficients.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace amped {

namespace {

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
        if (!(std::abs(at(pivot, column)) > smallest_pivot)) return false;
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

std::vector<double> pulay_weights(const ResidualOverlaps& overlaps) {
    // Minimizing |sum_i c_i R_i|^2 with sum_i c_i = 1 by a Lagrange multiplier:
    //     | <R_i|R_j>  1 | | c      |   | 0 |
    //     |     1      0 | | lambda | = | 1 |
    // The residuals shrink by orders of magnitude over the iterations. So the system is
    // solved for residuals of length one, whose coefficients are c_i / b_i with
    // b_i = |smallest residual| / |R_i|. The b_i then take the place of the ones.
    const int count = overlaps.count;
    const auto length = [&](int i) { return std::sqrt(overlaps(i, i)); };
    double smallest = length(0);
    for (int i = 0; i < count; ++i) smallest = std::min(smallest, length(i));
    if (!(smallest > 0)) return {};

    const int n = count + 1;
    std::vector<double> matrix(static_cast<std::size_t>(n) * n, 0.0);
    std::vector<double> weights(n, 0.0);
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < count; ++j) {
            matrix[i * n + j] = overlaps(i, j) / (length(i) * length(j));
        }
        matrix[i * n + count] = smallest / length(i);
        matrix[count * n + i] = smallest / length(i);
    }
    weights[count] = 1;
    if (!solve_in_place(matrix, weights, n)) return {};
    weights.resize(count);
    for (int i = 0; i < count; ++i) weights[i] *= smallest / length(i);
    return weights;
}

std::vector<double> broyden_weights(const ResidualOverlaps& overlaps) {
    // With the changes dR_i = (R_{i+1} - R_i) / s_i, s_i their length, and dn_i the same for
    // the densities, the next density is n + P R - sum_i g_i (dn_i + P dR_i), where n and R
    // are the newest and
    //     sum_j (<dR_i|dR_j> + w0^2 delta_ij) g_j = <dR_i|R>.
    constexpr double w0 = 0.01;  // the value that Johnson recommends
    const int newest = overlaps.count - 1;
    const int n = newest;
    // <R_{i+1} - R_i | R_j>
    const auto change_with = [&](int i, int j) { return overlaps(i + 1, j) - overlaps(i, j); };

    std::vector<double> lengths(n);
    for (int i = 0; i < n; ++i) {
        lengths[i] = std::sqrt(std::max(change_with(i, i + 1) - change_with(i, i), 0.0));
        if (!(lengths[i] > 0)) return {};
    }
    std::vector<double> matrix(static_cast<std::size_t>(n) * n);
    std::vector<double> g(n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            matrix[i * n + j] =
                (change_with(i, j + 1) - change_with(i, j)) / (lengths[i] * lengths[j]);
        }
        matrix[i * n + i] += w0 * w0;
        g[i] = change_with(i, newest) / lengths[i];
    }
    if (!solve_in_place(matrix, g, n)) return {};

    // Each change is a difference of two iterations.
    std::vector<double> weights(overlaps.count, 0.0);
    weights[newest] = 1;
    for (int i = 0; i < n; ++i) {
        weights[i + 1] -= g[i] / lengths[i];
        weights[i] += g[i] / lengths[i];
    }
    return weights;
}

}  // namespace amped
