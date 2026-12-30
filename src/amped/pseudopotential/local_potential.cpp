// SPDX-License-Identifier: Apache-2.0
#include "amped/pseudopotential/local_potential.hpp"

#include "amped/device/fft.hpp"
#include "amped/device/parallel.hpp"
#include "amped/pseudopotential/structure.hpp"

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

/// v_s(|G|) / volume for every species s and every reciprocal lattice vector.
/// Indexed (species, plane wave).
Table<double> form_factors(const PlaneWaveBasis& basis,
                           const std::vector<Pseudopotential>& pseudopotentials) {
    const double largest_q = std::sqrt(2 * basis.cutoff());
    const auto kinetic_energy = host_copy(basis.kinetic_energy());
    const std::size_t count = basis.size();

    std::vector<double> values(pseudopotentials.size() * count);
    for (std::size_t s = 0; s < pseudopotentials.size(); ++s) {
        const LocalFormFactor form_factor(pseudopotentials[s], largest_q);
        for (std::size_t g = 0; g < count; ++g) {
            const double q = std::sqrt(2 * kinetic_energy(0, g));
            values[s * count + g] = form_factor(q) / basis.cell().volume();
        }
    }

    Table<double> table("local_form_factors", pseudopotentials.size(), count);
    copy_from_host(values, table);
    return table;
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
    const GridShape& shape = density_basis.grid();
    const std::size_t points = static_cast<std::size_t>(shape[0]) * shape[1] * shape[2];
    const std::vector<Vector3>& kpoints = density_basis.kpoints().fractional;
    if (kpoints.size() != 1 || kpoints[0] != Vector3{0, 0, 0}) {
        throw std::invalid_argument("local_pseudopotential: the density basis has only Gamma");
    }
    if (potential.extent(0) != points) {
        throw std::invalid_argument("local_pseudopotential: the potential does not match the grid");
    }

    atoms.require_pseudopotentials(pseudopotentials.size());

    const Table<double> form_factor = form_factors(density_basis, pseudopotentials);
    const DeviceAtoms device_atoms(atoms);
    const auto species = device_atoms.species;
    const auto position = device_atoms.fractional;
    const auto& grid_index = density_basis.grid_index();
    const auto& miller = density_basis.miller_indices();
    const int atom_count = atoms.count();

    // V(G) on the reciprocal-space grid, zero outside the cutoff.
    GridBlock<Complex<double>> grid("local_potential", 1, 1, shape[0], shape[1], shape[2]);
    const auto on_grid = flattened(grid);
    for_each(
        "local_potential_of_g", extents(density_basis.size()), AMPED_KERNEL(int g) {
            const FractionalWaveVector wave = plane_wave({0, 0, 0}, miller, 0, g);
            Complex<double> sum(0, 0);
            for (int atom = 0; atom < atom_count; ++atom) {
                sum += form_factor(species(atom), g) * structure_phase(wave, position, atom);
            }
            on_grid(0, 0, grid_index(0, g)) = sum;
        });

    const BatchedFft<double> fft(grid);
    fft.to_real(grid);

    // The potential is real: V(-G) is the complex conjugate of V(G).
    for_each(
        "real_part", extents(points),
        AMPED_KERNEL(int point) { potential(point) = on_grid(0, 0, point).real(); });
}

}  // namespace amped
