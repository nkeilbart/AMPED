// SPDX-License-Identifier: Apache-2.0
#include "amped/pseudopotential/local_potential.hpp"

#include "amped/basis/transfer.hpp"
#include "amped/device/fft.hpp"
#include "amped/device/parallel.hpp"
#include "amped/pseudopotential/superposition.hpp"

#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace amped {

namespace {

/// r V_local(r) + Z erf(r) on the radial mesh: what is left of r V_local once
/// the Coulomb tail is taken out. It vanishes beyond a few bohr.
std::vector<double> without_coulomb_tail(const Pseudopotential& p) {
    std::vector<double> remainder(p.radius.size());
    for (std::size_t i = 0; i < remainder.size(); ++i) {
        const double r = p.radius[i];
        remainder[i] = r * p.local_potential[i] + p.valence_charge * std::erf(r);
    }
    return remainder;
}

/// The integral of (r V_local(r) + Z erf(r)) sin(q r) / q dr, tabulated in q.
RadialTable short_range_table(const Pseudopotential& p, double largest_q) {
    const std::size_t points = far_integration_points(p.radius);
    const std::span radius = std::span(p.radius).first(points);
    const std::span weight = std::span(p.radial_weight).first(points);

    // sin(q r) / q = r j_0(q r), which also covers q = 0.
    std::vector<double> remainder_times_r = without_coulomb_tail(p);
    remainder_times_r.resize(points);
    for (std::size_t i = 0; i < points; ++i) remainder_times_r[i] *= radius[i];

    return {[&](double q) { return bessel_transform(0, q, radius, weight, remainder_times_r); },
            largest_q};
}

}  // namespace

LocalFormFactor::LocalFormFactor(const Pseudopotential& pseudopotential, double largest_q)
    : valence_charge_(pseudopotential.valence_charge),
      short_range_(short_range_table(pseudopotential, largest_q)) {}

double LocalFormFactor::operator()(double q) const {
    const double four_pi = 4 * std::numbers::pi;
    // The finite part of -Z exp(-q^2/4) / q^2 at q = 0 is Z / 4.
    if (q == 0) return four_pi * (short_range_(0) + valence_charge_ / 4);
    return four_pi * (short_range_(q) - valence_charge_ * std::exp(-q * q / 4) / (q * q));
}

void local_pseudopotential(const PlaneWaveBasis& density_basis, const Atoms& atoms,
                           const std::vector<Pseudopotential>& pseudopotentials,
                           const Vector<double>& potential) {
    require_only_gamma(density_basis);
    atoms.require_pseudopotentials(pseudopotentials.size());
    const GridShape& shape = density_basis.grid();
    const std::size_t points = static_cast<std::size_t>(shape[0]) * shape[1] * shape[2];
    if (potential.extent(0) != points) {
        throw std::invalid_argument("local_pseudopotential: the potential does not match the grid");
    }

    const double largest_q = std::sqrt(2 * density_basis.cutoff());
    std::vector<LocalFormFactor> form_factors;
    form_factors.reserve(pseudopotentials.size());
    for (const Pseudopotential& p : pseudopotentials) form_factors.emplace_back(p, largest_q);
    const CoefficientBlock<Complex<double>> coefficients("local_potential_of_g", 1, 1,
                                                         density_basis.size());
    superpose_atoms(
        density_basis, atoms, static_cast<int>(pseudopotentials.size()),
        [&](int species, double q) { return form_factors[species](q); }, coefficients);

    const GridBlock<Complex<double>> grid("local_potential", 1, 1, shape[0], shape[1], shape[2]);
    coefficients_to_grid<double>(density_basis, coefficients, {.first = 0, .count = 1}, grid);
    BatchedFft<double>(grid).to_real(grid);

    // The potential is real: V(-G) is the complex conjugate of V(G).
    const auto on_grid = flattened(grid);
    for_each(
        "real_part", extents(points),
        AMPED_KERNEL(int point) { potential(point) = on_grid(0, 0, point).real(); });
}

}  // namespace amped
