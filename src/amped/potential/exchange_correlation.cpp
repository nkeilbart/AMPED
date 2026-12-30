// SPDX-License-Identifier: Apache-2.0
#include "amped/potential/exchange_correlation.hpp"

#include <stdexcept>

namespace amped {

namespace {

/// For a functional of the density alone: potential += df/dn at every point.
/// Returns the sum of f over the grid points.
double add_local_part(xc::Functional functional, const Vector<double>& density,
                      const Vector<double>& potential) {
    return sum_over<double>(
        "xc_local", extents(density.extent(0)), AMPED_KERNEL(int point, double& sum) {
            const xc::Point value = xc::evaluate(functional, density(point), 0);
            potential(point) += value.d_density;
            sum += value.energy;
        });
}

/// From n(G) in field 0 to the coefficients of its gradient: (d/dx + i d/dy) n in field 0
/// and dn/dz in field 1.
void gradient_coefficients(const DensityGrid& grid) {
    const auto& coefficients = grid.coefficients();
    const WaveVectors wave_vector = grid.wave_vectors();
    for_each(
        "gradient_coefficients", extents(coefficients.extent(2)), AMPED_KERNEL(int g) {
            const Complex<double> n = coefficients(0, 0, g);
            // i (Gx + i Gy) and i Gz.
            const Complex<double> along_xy(-wave_vector(g, 1), wave_vector(g, 0));
            const Complex<double> along_z(0, wave_vector(g, 2));
            coefficients(0, 0, g) = along_xy * n;
            coefficients(0, 1, g) = along_z * n;
        });
}

/// With the gradient of the density in the fields in real space:
/// potential += df/dn, and the fields become h = 2 df/dsigma grad n.
/// Returns the sum of f over the grid points.
double add_local_part_and_form_h(xc::Functional functional, const DensityGrid& grid,
                                 const Vector<double>& density, const Vector<double>& potential) {
    const auto points = flattened(grid.fields());
    return sum_over<double>(
        "xc_with_gradient", extents(density.extent(0)), AMPED_KERNEL(int point, double& sum) {
            const Complex<double> gradient_xy = points(0, 0, point);
            const double gradient_z = points(0, 1, point).real();
            const double sigma = gradient_xy.real() * gradient_xy.real() +
                                 gradient_xy.imag() * gradient_xy.imag() + gradient_z * gradient_z;

            const xc::Point value = xc::evaluate(functional, density(point), sigma);
            potential(point) += value.d_density;
            sum += value.energy;
            points(0, 0, point) = 2 * value.d_sigma * gradient_xy;
            points(0, 1, point) = Complex<double>(2 * value.d_sigma * gradient_z, 0);
        });
}

/// From the coefficients of h, stored as the gradient was, to those of a function in
/// field 0 whose real part is div h.
void divergence_coefficients(const DensityGrid& grid) {
    const auto& coefficients = grid.coefficients();
    const WaveVectors wave_vector = grid.wave_vectors();
    for_each(
        "divergence_coefficients", extents(coefficients.extent(2)), AMPED_KERNEL(int g) {
            // i (Gx - i Gy) and i Gz.
            const Complex<double> along_xy(wave_vector(g, 1), wave_vector(g, 0));
            const Complex<double> along_z(0, wave_vector(g, 2));
            coefficients(0, 0, g) =
                along_xy * coefficients(0, 0, g) + along_z * coefficients(0, 1, g);
        });
}

}  // namespace

double add_exchange_correlation(xc::Functional functional, const DensityGrid& grid,
                                const Vector<double>& density, const Vector<double>& potential) {
    if (density.extent(0) != grid.point_count() || potential.extent(0) != grid.point_count()) {
        throw std::invalid_argument("add_exchange_correlation: a function does not match the grid");
    }
    if (!xc::uses_gradient(functional)) {
        return grid.volume_per_point() * add_local_part(functional, density, potential);
    }
    // The gradient of the density, in real space.
    grid.load(density, 0);
    grid.to_reciprocal(1);
    gradient_coefficients(grid);
    grid.to_real(DensityGrid::field_count);

    const double sum = add_local_part_and_form_h(functional, grid, density, potential);

    // The gradient correction: potential -= div h.
    grid.to_reciprocal(DensityGrid::field_count);
    divergence_coefficients(grid);
    grid.to_real(1);
    grid.add_real_part(0, -1.0, potential);
    return grid.volume_per_point() * sum;
}

}  // namespace amped
