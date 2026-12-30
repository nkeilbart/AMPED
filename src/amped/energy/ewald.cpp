// SPDX-License-Identifier: Apache-2.0
#include "amped/energy/ewald.hpp"

#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace amped {

namespace {

/// Terms smaller than exp(-reach^2) relative to the leading ones are dropped:
/// 1e-17, below the rounding of a double.
constexpr double reach = 6.3;

/// The largest |n_i| among all n1 r1 + n2 r2 + n3 r3 shorter than `radius`, where the r_i
/// are the rows of a matrix and each n_i is a whole number plus an offset of at most
/// `largest_offset`. `duals` are the vectors d_i with r_i . d_j = 2 pi delta_ij: the
/// planes spanned by the other two rows are 2 pi / |d_i| apart.
std::array<int, 3> multiples_within(double radius, const Matrix3& duals, double largest_offset) {
    std::array<int, 3> count{};
    for (int axis = 0; axis < 3; ++axis) {
        const double spacing = 2 * std::numbers::pi / norm(duals[axis]);
        count[axis] = static_cast<int>(std::floor(radius / spacing + largest_offset + 1e-9));
    }
    return count;
}

/// The fractional separation of `a` from the nearest periodic image of `b` along each
/// lattice vector: components between -1/2 and 1/2.
Vector3 nearest_image(const Vector3& a, const Vector3& b) {
    Vector3 separation{};
    for (int axis = 0; axis < 3; ++axis) {
        separation[axis] = a[axis] - b[axis];
        separation[axis] -= std::round(separation[axis]);
    }
    return separation;
}

/// Calls visit(n) for every integer triple n with |n_i| <= count_i.
template <typename Visit>
void for_each_triple(const std::array<int, 3>& count, const Visit& visit) {
    for (int n1 = -count[0]; n1 <= count[0]; ++n1) {
        for (int n2 = -count[1]; n2 <= count[1]; ++n2) {
            for (int n3 = -count[2]; n3 <= count[2]; ++n3) {
                visit(Vector3{static_cast<double>(n1), static_cast<double>(n2),
                              static_cast<double>(n3)});
            }
        }
    }
}

/// 1/2 sum_ij Z_i Z_j sum_R' erfc(eta d) / d with d = |tau_i - tau_j + R|. Each pair of
/// different ions is visited once and counted fully.
double real_space_sum(const Cell& cell, const Atoms& atoms, const std::vector<double>& charges,
                      double eta) {
    const Matrix3& lattice = cell.lattice_vectors();
    const double radius = reach / eta;
    const auto count = multiples_within(radius, cell.reciprocal_vectors(), 0.5);
    double sum = 0;
    for (int i = 0; i < atoms.count(); ++i) {
        for (int j = 0; j <= i; ++j) {
            const double weight = (i == j ? 0.5 : 1.0) * charges[i] * charges[j];
            const Vector3 f = nearest_image(atoms.fractional()[i], atoms.fractional()[j]);
            for_each_triple(count, [&](const Vector3& n) {
                const Vector3 separation =
                    combination({f[0] + n[0], f[1] + n[1], f[2] + n[2]}, lattice);
                const double distance = norm(separation);
                if (distance > radius) return;
                if (distance < 1e-8) {
                    if (i == j) return;  // the ion itself
                    throw std::invalid_argument("ewald_energy: two ions at the same place");
                }
                sum += weight * std::erfc(eta * distance) / distance;
            });
        }
    }
    return sum;
}

/// (2 pi / volume) sum_{G != 0} exp(-G^2 / (4 eta^2)) / G^2 |sum_i Z_i exp(i G . tau_i)|^2.
double reciprocal_space_sum(const Cell& cell, const Atoms& atoms,
                            const std::vector<double>& charges, double eta) {
    const double radius = 2 * eta * reach;
    const auto count = multiples_within(radius, cell.lattice_vectors(), 0);
    double sum = 0;
    for_each_triple(count, [&](const Vector3& m) {
        const Vector3 g = cell.wave_vector(m);
        const double g_squared = dot(g, g);
        if (g_squared == 0 || g_squared > radius * radius) return;

        // G . tau = 2 pi (m . f) for an atom at fractional coordinates f.
        double real = 0;
        double imaginary = 0;
        for (int i = 0; i < atoms.count(); ++i) {
            const double angle = 2 * std::numbers::pi * dot(m, atoms.fractional()[i]);
            real += charges[i] * std::cos(angle);
            imaginary += charges[i] * std::sin(angle);
        }
        sum += std::exp(-g_squared / (4 * eta * eta)) / g_squared *
               (real * real + imaginary * imaginary);
    });
    return 2 * std::numbers::pi / cell.volume() * sum;
}

}  // namespace

double ewald_energy(const Cell& cell, const Atoms& atoms, const std::vector<double>& charges,
                    double eta) {
    if (charges.size() != atoms.fractional().size()) {
        throw std::invalid_argument("ewald_energy: one charge per atom is needed");
    }
    // The real-space sum costs atoms^2 / eta^3 and the reciprocal one atoms * eta^3. With
    // eta^3 proportional to sqrt(atoms) both grow as atoms^1.5.
    if (eta <= 0) {
        eta = std::sqrt(std::numbers::pi) *
              std::cbrt(std::sqrt(static_cast<double>(atoms.count())) / cell.volume());
    }

    double total = 0;
    double squares = 0;
    for (const double charge : charges) {
        total += charge;
        squares += charge * charge;
    }
    const double self = -eta / std::sqrt(std::numbers::pi) * squares;
    const double background = -std::numbers::pi * total * total / (2 * cell.volume() * eta * eta);
    return real_space_sum(cell, atoms, charges, eta) +
           reciprocal_space_sum(cell, atoms, charges, eta) + self + background;
}

}  // namespace amped
