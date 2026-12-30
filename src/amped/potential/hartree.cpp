// SPDX-License-Identifier: Apache-2.0
#include "amped/potential/hartree.hpp"

#include "amped/device/parallel.hpp"

#include <numbers>

namespace amped {

namespace {

/// Replaces n(G) in field 0 by V_H(G) and returns sum_G 4 pi |n(G)|^2 / |G|^2.
double solve_poisson(const PlaneWaveBasis& basis, const DensityGrid::Coefficients& coefficients) {
    // kinetic_energy holds |G|^2 / 2.
    const auto& half_g_squared = basis.kinetic_energy();
    const double four_pi = 4 * std::numbers::pi;
    return sum_over<double>(
        "solve_poisson", extents(basis.size()), AMPED_KERNEL(int g, double& sum) {
            const double g_squared = 2 * half_g_squared(0, g);
            if (g_squared == 0) {
                coefficients(0, 0, g) = Complex<double>(0);
                return;
            }
            const Complex<double> n = coefficients(0, 0, g);
            const double kernel = four_pi / g_squared;
            sum += kernel * (n.real() * n.real() + n.imag() * n.imag());
            coefficients(0, 0, g) = kernel * n;
        });
}

}  // namespace

double add_hartree(const DensityGrid& grid, const Vector<double>& density,
                   const Vector<double>& potential) {
    grid.load(density, 0);
    grid.to_reciprocal(1);
    const double sum = solve_poisson(grid.basis(), grid.coefficients());
    grid.to_real(1);
    grid.add_real_part(0, 1.0, potential);
    return grid.basis().cell().volume() / 2 * sum;
}

}  // namespace amped
