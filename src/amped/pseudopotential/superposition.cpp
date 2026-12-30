// SPDX-License-Identifier: Apache-2.0
#include "amped/pseudopotential/superposition.hpp"

#include "amped/device/parallel.hpp"
#include "amped/pseudopotential/structure.hpp"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace amped {

namespace {

/// f_s(|G|) / volume for every species s and G vector. Indexed (species, G vector).
Table<double> form_factors(const PlaneWaveBasis& basis, int species_count,
                           const SpeciesTransform& transform) {
    const auto kinetic_energy = host_copy(basis.kinetic_energy());
    const std::size_t count = basis.size();

    std::vector<double> values;
    values.reserve(species_count * count);
    for (int species = 0; species < species_count; ++species) {
        for (std::size_t g = 0; g < count; ++g) {
            const double q = std::sqrt(2 * kinetic_energy(0, g));
            values.push_back(transform(species, q) / basis.cell().volume());
        }
    }
    Table<double> table("form_factors", species_count, count);
    copy_from_host(values, table);
    return table;
}

}  // namespace

void require_only_gamma(const PlaneWaveBasis& basis) {
    const std::vector<Vector3>& kpoints = basis.kpoints().fractional;
    if (kpoints.size() != 1 || kpoints[0] != Vector3{0, 0, 0}) {
        throw std::invalid_argument("the basis of a density or potential has only Gamma");
    }
}

void superpose_atoms(const PlaneWaveBasis& basis, const Atoms& atoms, int species_count,
                     const SpeciesTransform& transform,
                     const CoefficientBlock<Complex<double>>& coefficients) {
    require_only_gamma(basis);
    atoms.require_pseudopotentials(species_count);

    const Table<double> form_factor = form_factors(basis, species_count, transform);
    const DeviceAtoms device_atoms(atoms);
    const auto species = device_atoms.species;
    const auto position = device_atoms.fractional;
    const auto& miller = basis.miller_indices();
    const int atom_count = atoms.count();
    for_each(
        "superpose_atoms", extents(basis.size()), AMPED_KERNEL(int g) {
            const FractionalWaveVector wave = plane_wave({0, 0, 0}, miller, 0, g);
            Complex<double> sum(0, 0);
            for (int atom = 0; atom < atom_count; ++atom) {
                sum += form_factor(species(atom), g) * structure_phase(wave, position, atom);
            }
            coefficients(0, 0, g) = sum;
        });
}

}  // namespace amped
