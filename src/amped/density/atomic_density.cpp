// SPDX-License-Identifier: Apache-2.0
#include "amped/density/atomic_density.hpp"

#include "amped/device/parallel.hpp"
#include "amped/pseudopotential/radial.hpp"
#include "amped/pseudopotential/superposition.hpp"

#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace amped {

namespace {

/// rho_s(q) of one species. Without an atomic density in the file, all of
/// the charge is put at q = 0: a uniform density.
RadialTable density_transform(const Pseudopotential& p, double largest_q) {
    if (p.atomic_density.empty()) {
        const double charge = p.valence_charge;
        return {[charge](double q) { return q == 0 ? charge : 0.0; }, largest_q};
    }
    if (p.atomic_density.size() != p.radius.size()) {
        throw std::invalid_argument("atomic_starting_density: the density does not match its mesh");
    }
    // The file stores g(r) = 4 pi r^2 rho(r), and sin(q r) / (q r) = j_0(q r).
    const std::size_t points = far_integration_points(p.radius);
    const std::span radius = std::span(p.radius).first(points);
    const std::span weight = std::span(p.radial_weight).first(points);
    const std::span density = std::span(p.atomic_density).first(points);
    return {[&](double q) { return bessel_transform(0, q, radius, weight, density); }, largest_q};
}

/// Sets negative values to zero and returns the sum of what remains.
double clip_and_sum(const Vector<double>& density) {
    return sum_over<double>(
        "clip_and_sum", extents(density.extent(0)), AMPED_KERNEL(int point, double& sum) {
            density(point) = Kokkos::max(density(point), 0.0);
            sum += density(point);
        });
}

void scale(const Vector<double>& density, double factor) {
    for_each(
        "scale_density", extents(density.extent(0)),
        AMPED_KERNEL(int point) { density(point) *= factor; });
}

}  // namespace

double electron_count(const Atoms& atoms, const std::vector<Pseudopotential>& pseudopotentials) {
    double count = 0;
    for (const int species : atoms.species()) count += pseudopotentials.at(species).valence_charge;
    return count;
}

void atomic_starting_density(const DensityGrid& grid, const Atoms& atoms,
                             const std::vector<Pseudopotential>& pseudopotentials,
                             const Vector<double>& density) {
    if (density.extent(0) != grid.point_count()) {
        throw std::invalid_argument("atomic_starting_density: the density does not match the grid");
    }
    const double largest_q = std::sqrt(2 * grid.basis().cutoff());
    std::vector<RadialTable> transforms;
    transforms.reserve(pseudopotentials.size());
    for (const Pseudopotential& p : pseudopotentials) {
        transforms.push_back(density_transform(p, largest_q));
    }
    superpose_atoms(
        grid.basis(), atoms, static_cast<int>(pseudopotentials.size()),
        [&](int species, double q) { return transforms[species](q); }, grid.coefficients());
    grid.to_real(1);
    fill("clear_density", density, 0.0);
    grid.add_real_part(0, 1.0, density);

    // Cutting the density off in reciprocal space leaves small negative
    // ripples and a total that is slightly off. Both are repaired here.
    const double electrons = clip_and_sum(density) * grid.volume_per_point();
    if (!(electrons > 0)) throw std::runtime_error("atomic_starting_density: no electrons");
    scale(density, electron_count(atoms, pseudopotentials) / electrons);
}

}  // namespace amped
