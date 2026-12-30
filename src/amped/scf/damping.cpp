// SPDX-License-Identifier: Apache-2.0
#include "amped/scf/damping.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace amped {

namespace {

using Coefficients = Vector<Complex<double>>;

/// k^2 of Thomas and Fermi in 1/bohr^2, for a density in electrons per bohr^3.
AMPED_DEVICE_FUNCTION double thomas_fermi_screening(double density) {
    constexpr auto pi = std::numbers::pi;
    return 4 / pi * Kokkos::cbrt(3 * pi * pi * Kokkos::max(density, 0.0));
}

double mean(const Vector<double>& values) {
    const auto sum = sum_over<double>(
        "mean", extents(values.extent(0)),
        AMPED_KERNEL(int point, double& total) { total += values(point); });
    return sum / static_cast<double>(values.extent(0));
}

/// residual(G) <- residual(G) G^2 / (G^2 + k^2)
void screen_uniformly(const Vector<double>& g_squared, double k_squared,
                      const Coefficients& residual) {
    for_each(
        "screen_uniformly", extents(residual.extent(0)), AMPED_KERNEL(int i) {
            const double g2 = g_squared(i);
            residual(i) *= g2 == 0 ? 0.0 : g2 / (g2 + k_squared);
        });
}

/// screening(r) = k^2 of the density at r.
void fill_screening(const Vector<double>& density, const Vector<double>& screening) {
    for_each(
        "fill_screening", extents(density.extent(0)),
        AMPED_KERNEL(int point) { screening(point) = thomas_fermi_screening(density(point)); });
}

/// result = (-nabla^2 + k(r)^2) x
void apply_screened_laplacian(const HalfBasis& half, const Vector<double>& screening,
                              const Coefficients& x, const Vector<double>& values,
                              const Coefficients& result) {
    half.to_real(x, values);
    for_each(
        "multiply_by_screening", extents(values.extent(0)),
        AMPED_KERNEL(int point) { values(point) *= screening(point); });
    half.to_reciprocal(values, result);
    const auto& g_squared = half.g_squared();
    for_each(
        "add_laplacian", extents(x.extent(0)),
        AMPED_KERNEL(int i) { result(i) += g_squared(i) * x(i); });
}

/// sum over all G of conj(x) y / (G^2 + shift), or of conj(x) y alone if shift is zero.
double product(const Vector<double>& g_squared, const Coefficients& x, const Coefficients& y,
               double shift) {
    return sum_over<double>(
        "product", extents(x.extent(0)), AMPED_KERNEL(int i, double& sum) {
            const double copies = g_squared(i) == 0 ? 1 : 2;
            const double weight = shift == 0 ? copies : copies / (g_squared(i) + shift);
            sum += weight * (x(i).real() * y(i).real() + x(i).imag() * y(i).imag());
        });
}

/// y <- y + factor * x
void add(double factor, const Coefficients& x, const Coefficients& y) {
    for_each("add", extents(x.extent(0)), AMPED_KERNEL(int i) { y(i) += factor * x(i); });
}

/// direction <- remainder / (G^2 + shift) + factor * direction
void turn(const Vector<double>& g_squared, double shift, const Coefficients& remainder,
          double factor, const Coefficients& direction) {
    for_each(
        "turn", extents(direction.extent(0)), AMPED_KERNEL(int i) {
            direction(i) = remainder(i) / (g_squared(i) + shift) + factor * direction(i);
        });
}

/// result = G^2 x
void multiply_by_g_squared(const Vector<double>& g_squared, const Coefficients& x,
                           const Coefficients& result) {
    for_each(
        "multiply_by_g_squared", extents(x.extent(0)),
        AMPED_KERNEL(int i) { result(i) = g_squared(i) * x(i); });
}

/// remainder = residual without its part at G = 0, and potential = direction = 0
void start(const Vector<double>& g_squared, const Coefficients& residual,
           const Coefficients& remainder, const Coefficients& potential,
           const Coefficients& direction) {
    for_each(
        "start_conjugate_gradients", extents(residual.extent(0)), AMPED_KERNEL(int i) {
            remainder(i) = g_squared(i) == 0 ? Complex<double>(0) : residual(i);
            potential(i) = Complex<double>(0);
            direction(i) = Complex<double>(0);
        });
}

}  // namespace

ResidualDamping::ResidualDamping(const HalfBasis& half, DampingMethod method,
                                 double kerker_wave_vector)
    : half_(half), method_(method), kerker_wave_vector_(kerker_wave_vector) {
    if (!(kerker_wave_vector >= 0)) {
        throw std::invalid_argument("ResidualDamping: the wave vector must not be negative");
    }
    if (method != DampingMethod::local_thomas_fermi) return;
    screening_ = Vector<double>("amped::ResidualDamping::screening", half.grid().point_count());
    for (auto* vector : {&potential_, &remainder_, &direction_, &applied_}) {
        *vector = Coefficients("amped::ResidualDamping::vector", half.size());
    }
}

void ResidualDamping::apply(const Vector<double>& density, const Coefficients& residual,
                            const Vector<double>& values) const {
    switch (method_) {
        case DampingMethod::none:
            screen_uniformly(half_.g_squared(), 0, residual);
            break;
        case DampingMethod::kerker:
            screen_uniformly(half_.g_squared(), kerker_wave_vector_ * kerker_wave_vector_,
                             residual);
            break;
        case DampingMethod::thomas_fermi:
            screen_uniformly(half_.g_squared(), thomas_fermi_screening(mean(density)), residual);
            break;
        case DampingMethod::local_thomas_fermi:
            apply_locally(density, residual, values);
            break;
    }
}

/// Solves the equation for v by conjugate gradients, with the solution for a uniform density
/// as preconditioner. The factor 4 pi is left out, as it cancels.
void ResidualDamping::apply_locally(const Vector<double>& density, const Coefficients& residual,
                                    const Vector<double>& values) const {
    constexpr int most_steps = 50;
    constexpr double tolerance = 1e-3;  // the damping need not be exact

    const auto& g_squared = half_.g_squared();
    fill_screening(density, screening_);
    const double shift = mean(screening_);
    start(g_squared, residual, remainder_, potential_, direction_);

    double error = product(g_squared, remainder_, remainder_, shift);
    const double target = tolerance * tolerance * error;
    double turning = 0;
    for (int step = 0; step < most_steps && error > target; ++step) {
        turn(g_squared, shift, remainder_, turning, direction_);
        apply_screened_laplacian(half_, screening_, direction_, values, applied_);
        const double length = error / product(g_squared, direction_, applied_, 0);
        add(length, direction_, potential_);
        add(-length, applied_, remainder_);
        const double next_error = product(g_squared, remainder_, remainder_, shift);
        turning = next_error / error;
        error = next_error;
    }
    multiply_by_g_squared(g_squared, potential_, residual);
}

}  // namespace amped
