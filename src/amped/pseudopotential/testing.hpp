// SPDX-License-Identifier: Apache-2.0
//
// Model pseudopotentials with closed-form transforms, for the unit tests.
#pragma once

#include "amped/pseudopotential_reader/pseudopotential.hpp"

#include <cmath>
#include <cstddef>
#include <numbers>
#include <vector>

namespace amped::testing {

/// A pseudopotential with a uniform radial mesh and nothing else set.
inline Pseudopotential empty_pseudopotential(double largest_radius, int points) {
    Pseudopotential p;
    const double step = largest_radius / (points - 1);
    for (int i = 0; i < points; ++i) p.radius.push_back(i * step);
    p.radial_weight.assign(points, step);
    p.local_potential.assign(points, 0.0);
    return p;
}

/// Sets V_local(r) = amplitude * exp(-r^2 / (2 width^2)) with no ion charge.
/// Its form factor is amplitude * (2 pi)^(3/2) width^3 exp(-q^2 width^2 / 2).
inline void set_gaussian_potential(Pseudopotential& p, double amplitude, double width) {
    p.valence_charge = 0;
    for (std::size_t i = 0; i < p.radius.size(); ++i) {
        p.local_potential[i] =
            amplitude * std::exp(-p.radius[i] * p.radius[i] / (2 * width * width));
    }
}

/// Adds a projector with beta(r) = r^l exp(-r^2 / (2 width^2)), whose transform
/// is beta_l(q) = sqrt(pi/2) width^(2l+3) q^l exp(-q^2 width^2 / 2).
inline void add_gaussian_projector(Pseudopotential& p, int l, double width) {
    RadialProjector projector{.angular_momentum = l, .values = {}, .points = p.radius.size()};
    for (const double r : p.radius) {
        projector.values.push_back(std::pow(r, l + 1) * std::exp(-r * r / (2 * width * width)));
    }
    p.projectors.push_back(projector);
}

/// The transform of the projector added by add_gaussian_projector.
inline double gaussian_projector_transform(int l, double width, double q) {
    return std::sqrt(std::numbers::pi / 2) * std::pow(width, 2 * l + 3) * std::pow(q, l) *
           std::exp(-q * q * width * width / 2);
}

}  // namespace amped::testing
