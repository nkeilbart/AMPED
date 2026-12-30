// SPDX-License-Identifier: Apache-2.0
#include "amped/pseudopotential/radial.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace amped {

namespace {

/// j_l(x) from its power series,
///     j_l(x) = x^l / (2l+1)!! * sum_k (-x^2/2)^k / (k! (2l+3)(2l+5)...(2l+2k+1)).
/// Used for small x, where the closed forms lose accuracy to cancellation.
double bessel_series(int l, double x) {
    double prefactor = 1;
    for (int i = 1; i <= l; ++i) prefactor *= x / (2 * i + 1);

    double term = 1;
    double sum = 1;
    for (int k = 1; std::abs(term) > std::numeric_limits<double>::epsilon() * std::abs(sum); ++k) {
        term *= -0.5 * x * x / (k * (2 * l + 2 * k + 1));
        sum += term;
    }
    return prefactor * sum;
}

/// j_l(x) from sines and cosines.
double bessel_closed_form(int l, double x) {
    const double s = std::sin(x);
    const double c = std::cos(x);
    const double x2 = x * x;
    switch (l) {
        case 0:
            return s / x;
        case 1:
            return (s / x - c) / x;
        case 2:
            return ((3 / x2 - 1) * s - 3 * c / x) / x;
        case 3:
            return ((15 / x2 - 6) * s / x - (15 / x2 - 1) * c) / x;
        default:
            throw std::invalid_argument("spherical_bessel: l must be 0, 1, 2 or 3");
    }
}

}  // namespace

double integrate(std::span<const double> integrand, std::span<const double> weight) {
    if (integrand.size() != weight.size()) {
        throw std::invalid_argument("integrate: integrand and weight differ in length");
    }
    const std::size_t points = integrand.size();
    if (points < 2) return 0;
    const auto f = [&](std::size_t i) { return integrand[i] * weight[i]; };
    if (points == 2) return (f(0) + f(1)) / 2;

    // Simpson's rule over pairs of intervals: (f0 + 4 f1 + f2) / 3 each.
    double sum = 0;
    for (std::size_t i = 1; i + 1 < points; i += 2) sum += (f(i - 1) + 4 * f(i) + f(i + 1)) / 3;

    const bool interval_is_left = points % 2 == 0;
    if (interval_is_left) {
        const std::size_t last = points - 1;
        sum += (5 * f(last) + 8 * f(last - 1) - f(last - 2)) / 12;
    }
    return sum;
}

double spherical_bessel(int l, double x) {
    if (l < 0 || l > 3) throw std::invalid_argument("spherical_bessel: l must be 0, 1, 2 or 3");
    if (x < 0) throw std::invalid_argument("spherical_bessel: x must not be negative");

    // Below this the closed form of j_3 has lost several digits; the series
    // still converges in a handful of terms.
    const double series_limit = l + 1.0;
    return (x < series_limit) ? bessel_series(l, x) : bessel_closed_form(l, x);
}

double bessel_transform(int l, double q, std::span<const double> radius,
                        std::span<const double> weight, std::span<const double> g) {
    if (radius.size() != g.size()) {
        throw std::invalid_argument("bessel_transform: radius and function differ in length");
    }
    std::vector<double> integrand(g.size());
    for (std::size_t i = 0; i < g.size(); ++i) {
        integrand[i] = g[i] * spherical_bessel(l, q * radius[i]);
    }
    return integrate(integrand, weight);
}

std::size_t far_integration_points(std::span<const double> radius) {
    const auto beyond = std::ranges::upper_bound(radius, far_integration_radius);
    const auto inside = static_cast<std::size_t>(beyond - radius.begin());
    const std::size_t points = std::min(inside + 1, radius.size());
    const bool even = points % 2 == 0;
    return (even && points > 0) ? points - 1 : points;
}

RadialTable::RadialTable(const std::function<double(double)>& function, double largest_q,
                         double spacing)
    : spacing_(spacing), largest_q_(largest_q) {
    if (!(spacing > 0) || !(largest_q >= 0)) {
        throw std::invalid_argument("RadialTable: spacing and range must be positive");
    }
    // Interpolation takes up to three points beyond the start of an interval.
    const auto intervals = static_cast<std::size_t>(std::ceil(largest_q / spacing));
    values_.resize(intervals + 4);
    for (std::size_t i = 0; i < values_.size(); ++i) {
        values_[i] = function(static_cast<double>(i) * spacing);
    }
}

double RadialTable::operator()(double q) const {
    // A q computed from a cutoff can lie above it by rounding and by the tolerance of the
    // cutoff (basis/cutoff.hpp).
    const double slack = 1e-9 * largest_q_;
    const bool in_range = q >= 0 && q <= largest_q_ + slack;  // false for a NaN
    if (!in_range) throw std::out_of_range("RadialTable: q out of range");
    const double position = std::min(q, largest_q_) / spacing_;

    // The two points on each side of q; in the first interval, the first four points.
    const auto below = static_cast<std::size_t>(position);
    const std::size_t first = below == 0 ? 0 : below - 1;
    const double x = position - static_cast<double>(first);

    double result = 0;
    for (int node = 0; node < 4; ++node) {
        // The cubic polynomial that is one at this node and zero at the other three.
        double polynomial = 1;
        for (int other = 0; other < 4; ++other) {
            if (other != node) polynomial *= (x - other) / (node - other);
        }
        result += values_[first + node] * polynomial;
    }
    return result;
}

}  // namespace amped
