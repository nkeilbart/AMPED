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

/// sum over all G of conj(x) y
double product(const Vector<double>& g_squared, const Coefficients& x, const Coefficients& y) {
    return sum_over<double>(
        "product", extents(x.extent(0)), AMPED_KERNEL(int i, double& sum) {
            const double copies = g_squared(i) == 0 ? 1 : 2;
            sum += copies * (x(i).real() * y(i).real() + x(i).imag() * y(i).imag());
        });
}

/// sum over all G of |x|^2 / (G^2 + k_squared)
double preconditioned_norm(const Vector<double>& g_squared, double k_squared,
                           const Coefficients& x) {
    return sum_over<double>(
        "preconditioned_norm", extents(x.extent(0)), AMPED_KERNEL(int i, double& sum) {
            const double copies = g_squared(i) == 0 ? 1 : 2;
            const double size = x(i).real() * x(i).real() + x(i).imag() * x(i).imag();
            sum += copies * size / (g_squared(i) + k_squared);
        });
}

/// y <- y + factor * x
void add(double factor, const Coefficients& x, const Coefficients& y) {
    for_each("add", extents(x.extent(0)), AMPED_KERNEL(int i) { y(i) += factor * x(i); });
}

/// direction <- remainder / (G^2 + k_squared) + beta * direction
void update_direction(const Vector<double>& g_squared, double k_squared,
                      const Coefficients& remainder, double beta, const Coefficients& direction) {
    for_each(
        "update_direction", extents(direction.extent(0)), AMPED_KERNEL(int i) {
            direction(i) = remainder(i) / (g_squared(i) + k_squared) + beta * direction(i);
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
void start_from_zero(const Vector<double>& g_squared, const Coefficients& residual,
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

int ResidualDamping::apply(const Vector<double>& density, const Coefficients& residual,
                           const Vector<double>& values) {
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
            return apply_locally(density, residual, values);
    }
    return 0;
}

/// Solves A v = R with A = -nabla^2 + k(r)^2 for the potential v, by conjugate gradients. The
/// factor 4 pi is left out, as it cancels. The preconditioner M = G^2 + (the mean of k^2) is A
/// for a uniform density. With the remainder r = R - A v and the direction p, a step is
///     alpha = <r|M^-1 r> / <p|A p>,   v <- v + alpha p,   r <- r - alpha A p,
///     beta = (the new <r|M^-1 r>) / (the old one),   p <- M^-1 r + beta p.
int ResidualDamping::apply_locally(const Vector<double>& density, const Coefficients& residual,
                                   const Vector<double>& values) {
    // The damping need not be exact. A long vacuum takes the most steps, since nothing screens
    // there: about 45 for a cell of 160 bohr. Stopping early would only damp less well.
    constexpr double tolerance = 1e-3;
    constexpr int most_steps = 200;

    const auto& g_squared = half_.g_squared();
    fill_screening(density, screening_);
    const double mean_screening = mean(screening_);
    if (!(mean_screening > 0)) {  // no electrons, no screening
        screen_uniformly(g_squared, 0, residual);
        return 0;
    }
    start_from_zero(g_squared, residual, remainder_, potential_, direction_);

    double norm = preconditioned_norm(g_squared, mean_screening, remainder_);
    const double target = tolerance * tolerance * norm;
    double beta = 0;
    int step = 0;
    for (; step < most_steps && norm > target; ++step) {
        update_direction(g_squared, mean_screening, remainder_, beta, direction_);
        apply_screened_laplacian(half_, screening_, direction_, values, applied_);
        const double alpha = norm / product(g_squared, direction_, applied_);
        add(alpha, direction_, potential_);
        add(-alpha, applied_, remainder_);
        const double next_norm = preconditioned_norm(g_squared, mean_screening, remainder_);
        beta = next_norm / norm;
        norm = next_norm;
    }
    multiply_by_g_squared(g_squared, potential_, residual);
    return step;
}

}  // namespace amped
