// SPDX-License-Identifier: Apache-2.0
//
// Numbers that carry their own derivatives.
//
// The exchange-correlation potential needs the derivatives of the energy
// density f(n, sigma) with respect to the density n and to sigma = |grad n|^2.
// Deriving them by hand for every functional is long and a common source of
// errors. Instead, the functionals are written once, as their papers give
// them, in terms of the Dual number below. A Dual holds a value together with
// its derivatives with respect to n and sigma, and every arithmetic operation
// updates all three by the chain rule (forward-mode automatic differentiation).
// The derivatives that come out are exact, not finite differences.
//
// This module uses only the C++ standard library. To call it from loops that
// run on a GPU, define AMPED_XC_FUNCTION before including it to whatever marks
// a device function in the framework in use (KOKKOS_INLINE_FUNCTION, for one).
#pragma once

#include <cmath>

#ifndef AMPED_XC_FUNCTION
#define AMPED_XC_FUNCTION inline
#endif

namespace amped::xc {

struct Dual {
    double value = 0;
    double d_density = 0;  ///< derivative with respect to the density n
    double d_sigma = 0;    ///< derivative with respect to sigma = |grad n|^2

    AMPED_XC_FUNCTION Dual(double v, double dn, double ds) : value(v), d_density(dn), d_sigma(ds) {}

    /// A constant: its derivatives are zero. Lets plain numbers mix with Duals.
    // NOLINTNEXTLINE(google-explicit-constructor, hicpp-explicit-conversions)
    AMPED_XC_FUNCTION Dual(double constant) : value(constant) {}
};

/// f(x) for a Dual x, given the value f(x.value) and the slope f'(x.value).
AMPED_XC_FUNCTION Dual chain(const Dual& x, double value, double slope) {
    return {value, slope * x.d_density, slope * x.d_sigma};
}

AMPED_XC_FUNCTION Dual operator-(const Dual& a) {
    return {-a.value, -a.d_density, -a.d_sigma};
}

AMPED_XC_FUNCTION Dual operator+(const Dual& a, const Dual& b) {
    return {a.value + b.value, a.d_density + b.d_density, a.d_sigma + b.d_sigma};
}

AMPED_XC_FUNCTION Dual operator-(const Dual& a, const Dual& b) {
    return {a.value - b.value, a.d_density - b.d_density, a.d_sigma - b.d_sigma};
}

AMPED_XC_FUNCTION Dual operator*(const Dual& a, const Dual& b) {
    return {a.value * b.value, a.d_density * b.value + a.value * b.d_density,
            a.d_sigma * b.value + a.value * b.d_sigma};
}

AMPED_XC_FUNCTION Dual operator/(const Dual& a, const Dual& b) {
    const double quotient = a.value / b.value;
    return {quotient, (a.d_density - quotient * b.d_density) / b.value,
            (a.d_sigma - quotient * b.d_sigma) / b.value};
}

AMPED_XC_FUNCTION Dual sqrt(const Dual& x) {
    const double root = std::sqrt(x.value);
    return chain(x, root, 0.5 / root);
}

AMPED_XC_FUNCTION Dual cbrt(const Dual& x) {
    const double root = std::cbrt(x.value);
    return chain(x, root, root / (3 * x.value));
}

AMPED_XC_FUNCTION Dual log(const Dual& x) {
    return chain(x, std::log(x.value), 1 / x.value);
}

/// log(1 + x), accurate for small x.
AMPED_XC_FUNCTION Dual log1p(const Dual& x) {
    return chain(x, std::log1p(x.value), 1 / (1 + x.value));
}

/// exp(x) - 1, accurate for small x.
AMPED_XC_FUNCTION Dual expm1(const Dual& x) {
    const double value = std::expm1(x.value);
    return chain(x, value, value + 1);
}

}  // namespace amped::xc
