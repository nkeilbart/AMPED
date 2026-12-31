// SPDX-License-Identifier: Apache-2.0
//
// Tools for functions on a radial mesh: integration, spherical Bessel
// functions, and tables of a transform as a function of the wave number q.
//
// A function f(r) Y_lm(r/r) centred on an atom has the Fourier transform
//     4 pi (-i)^l Y_lm(q/q) * integral of r^2 f(r) j_l(q r) dr,
// so every atomic quantity reaches reciprocal space through a radial integral
// with a spherical Bessel function j_l. These integrals depend only on |q|.
// They are tabulated once on a fine uniform mesh in q and interpolated, which
// makes their cost independent of the number of plane waves.
#pragma once

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

namespace amped {

/// The integral of a function over the radial mesh by Simpson's rule.
///
/// `integrand` holds the function at the mesh points and `weight` holds dr/di
/// there (see Pseudopotential::radial_weight). With an even number of points
/// the last interval is integrated with the parabola through the last three points,
/// which keeps the order of the rule.
double integrate(std::span<const double> integrand, std::span<const double> weight);

/// The spherical Bessel function j_l(x) for l = 0 ... 3 and x >= 0.
double spherical_bessel(int l, double x);

/// The integral of g(r) j_l(q r) dr over the radial mesh.
///
/// For a projector stored as r * beta(r), g = r * (r * beta). For a density or
/// potential f(r), g = r^2 f.
double bessel_transform(int l, double q, std::span<const double> radius,
                        std::span<const double> weight, std::span<const double> g);

/// The radius in bohr where the integrals of functions that reach far from the atom
/// end, such as the local potential without its Coulomb tail.
///
/// Radial meshes go out to 100 bohr. These functions have long vanished there, but a
/// file holds only so many digits, and the factor r^2 makes a visible energy out of what
/// is left. Quantum ESPRESSO ends these integrals at the same radius.
inline constexpr double far_integration_radius = 10.0;

/// The number of mesh points of such an integral: up to and including the first point
/// beyond far_integration_radius, less one if that number is even.
std::size_t far_integration_points(std::span<const double> radius);

/// A function of q >= 0 tabulated on a uniform mesh and interpolated.
class RadialTable {
public:
    /// The spacing in q used unless another is given, in 1/bohr.
    ///
    /// The relative interpolation error is at most about (spacing * R)^4 / 24 for a
    /// function that extends to a distance R from the atom: 1e-9 for R = 5 bohr.
    /// (A spacing of 0.01, as in Quantum ESPRESSO, would give 3e-7.)
    static constexpr double default_spacing = 0.0025;

    /// Tabulates `function` for 0 <= q <= largest_q. The function is not kept.
    RadialTable(const std::function<double(double)>& function, double largest_q,
                double spacing = default_spacing);

    /// The interpolated value at q. Throws std::out_of_range beyond largest_q.
    ///
    /// Cubic Lagrange interpolation through the two mesh points on each side of q.
    [[nodiscard]] double operator()(double q) const;

    [[nodiscard]] double largest_q() const { return largest_q_; }

private:
    double spacing_;
    double largest_q_;
    std::vector<double> values_;
};

}  // namespace amped
