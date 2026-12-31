// SPDX-License-Identifier: Apache-2.0
#include "amped/pseudopotential/projectors.hpp"

#include "amped/device/parallel.hpp"
#include "amped/pseudopotential/radial.hpp"
#include "amped/pseudopotential/spherical_harmonics.hpp"
#include "amped/pseudopotential/structure.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace amped {

namespace {

/// One projector of one species: a radial function and an m.
struct Channel {
    int radial;  // index into Pseudopotential::projectors
    int l;
    int m;

    [[nodiscard]] bool same_harmonic_as(const Channel& other) const {
        return l == other.l && m == other.m;
    }
};

/// How the projectors of all atoms are numbered.
struct Layout {
    /// The projectors of each species, in the order they are stored for an
    /// atom: radial function after radial function, m from -l to l in each.
    std::vector<std::vector<Channel>> channels;

    /// The number of the first channel of each species when those of all species are
    /// numbered through.
    std::vector<int> first_channel;

    /// The number of channels of all species together.
    int channel_count = 0;

    /// The number of the first projector of each atom.
    std::vector<int> first_projector;

    /// The number of projectors of all atoms together.
    int count = 0;
};

std::vector<Channel> channels_of(const Pseudopotential& p) {
    std::vector<Channel> channels;
    for (int radial = 0; radial < p.projector_count(); ++radial) {
        const int l = p.projectors[radial].angular_momentum;
        for (int m = -l; m <= l; ++m) channels.push_back({.radial = radial, .l = l, .m = m});
    }
    return channels;
}

Layout layout_of(const Atoms& atoms, const std::vector<Pseudopotential>& pseudopotentials) {
    Layout layout;
    for (const Pseudopotential& p : pseudopotentials) {
        layout.channels.push_back(channels_of(p));
        layout.first_channel.push_back(layout.channel_count);
        layout.channel_count += static_cast<int>(layout.channels.back().size());
    }
    for (const int species : atoms.species()) {
        layout.first_projector.push_back(layout.count);
        layout.count += static_cast<int>(layout.channels[species].size());
    }
    return layout;
}

/// The number of mesh points on which any projector of the species is not zero.
std::size_t projector_points(const Pseudopotential& p) {
    std::size_t points = 0;
    for (const RadialProjector& projector : p.projectors) {
        points = std::max(points, projector.points);
    }
    return points;
}

/// beta_l(q) for every radial projector of one species.
std::vector<RadialTable> radial_tables(const Pseudopotential& p, double largest_q) {
    std::vector<RadialTable> tables;
    const std::size_t points = projector_points(p);
    const std::span radius = std::span(p.radius).first(points);
    const std::span weight = std::span(p.radial_weight).first(points);
    for (const RadialProjector& projector : p.projectors) {
        // The file stores r * beta(r); the integrand r^2 beta j_l needs one more r.
        std::vector<double> r_squared_beta(points);
        for (std::size_t i = 0; i < points; ++i) {
            r_squared_beta[i] = p.radius[i] * projector.values[i];
        }

        const int l = projector.angular_momentum;
        tables.emplace_back(
            [&](double q) { return bessel_transform(l, q, radius, weight, r_squared_beta); },
            largest_q);
    }
    return tables;
}

/// (-i)^l.
Complex<double> minus_i_to_the(int l) {
    constexpr std::array<std::array<double, 2>, 4> powers = {{{1, 0}, {0, -1}, {-1, 0}, {0, 1}}};
    return {powers[l % 4][0], powers[l % 4][1]};
}

/// The wave vectors k + G of one k-point in 1/bohr.
template <typename MillerTable>
std::vector<Vector3> wave_vectors(const PlaneWaveBasis& basis, int k, const MillerTable& miller) {
    const Vector3& fractional_k = basis.kpoints().fractional[k];
    std::vector<Vector3> vectors(basis.counts()[k]);
    for (int g = 0; g < basis.counts()[k]; ++g) {
        vectors[g] = basis.cell().wave_vector({fractional_k[0] + miller(k, g, 0),
                                               fractional_k[1] + miller(k, g, 1),
                                               fractional_k[2] + miller(k, g, 2)});
    }
    return vectors;
}

/// Fills `at_origin` with the projectors of every species at one k-point, for an atom at
/// the origin:
///     (4 pi / sqrt(volume)) (-i)^l Y_lm(k+G) beta_l(|k+G|).
/// Indexed (channel of all species, plane wave).
void projectors_at_origin(const std::vector<Vector3>& wave_vectors, double volume,
                          const Layout& layout, const std::vector<std::vector<RadialTable>>& tables,
                          const BandBlock<Complex<double>>& at_origin) {
    const std::size_t row_length = at_origin.extent(1);
    const double prefactor = 4 * std::numbers::pi / std::sqrt(volume);
    std::vector<Complex<double>> values(at_origin.size(), Complex<double>(0));

    std::size_t row = 0;
    for (std::size_t s = 0; s < layout.channels.size(); ++s) {
        for (const auto& [radial, l, m] : layout.channels[s]) {
            const Complex<double> factor = prefactor * minus_i_to_the(l);
            const RadialTable& beta = tables[s][radial];
            for (std::size_t g = 0; g < wave_vectors.size(); ++g) {
                const Vector3& q = wave_vectors[g];
                values[row + g] = factor * (real_spherical_harmonic(l, m, q) * beta(norm(q)));
            }
            row += row_length;
        }
    }
    copy_from_host(values, at_origin);
}

/// The atom and the channel that each projector belongs to.
struct ProjectorOrigins {
    Vector<int> atom;
    Vector<int> channel;
};

ProjectorOrigins origins_of(const Atoms& atoms, const Layout& layout) {
    std::vector<int> atom_of;
    std::vector<int> channel_of;
    for (int atom = 0; atom < atoms.count(); ++atom) {
        const int species = atoms.species()[atom];
        for (std::size_t c = 0; c < layout.channels[species].size(); ++c) {
            atom_of.push_back(atom);
            channel_of.push_back(layout.first_channel[species] + static_cast<int>(c));
        }
    }
    ProjectorOrigins origins{.atom = Vector<int>("projector_atom", layout.count),
                             .channel = Vector<int>("projector_channel", layout.count)};
    copy_from_host(atom_of, origins.atom);
    copy_from_host(channel_of, origins.channel);
    return origins;
}

/// Fills `values` with <k+G | beta_p> for all k-points, projectors and plane waves.
///
/// The projectors at the origin depend only on the species, so there are few of them. They
/// are computed on the host, one k-point at a time, and the device moves them to each atom
/// with a phase. The full table exists on the device only.
void fill_projectors(const PlaneWaveBasis& basis, const Atoms& atoms,
                     const std::vector<Pseudopotential>& pseudopotentials, const Layout& layout,
                     const CoefficientBlock<Complex<double>>& values) {
    const double largest_q = std::sqrt(2 * basis.cutoff());
    std::vector<std::vector<RadialTable>> tables;
    tables.reserve(pseudopotentials.size());
    for (const Pseudopotential& p : pseudopotentials) {
        tables.push_back(radial_tables(p, largest_q));
    }

    const DeviceAtoms device_atoms(atoms);
    const Table<double> position = device_atoms.fractional;
    const ProjectorOrigins origins = origins_of(atoms, layout);
    const Vector<int> atom = origins.atom;
    const Vector<int> channel = origins.channel;
    const PlaneWaveVectorTable<int>& miller = basis.miller_indices();
    const auto host_miller = host_copy(miller);
    const BandBlock<Complex<double>> at_origin("projectors_at_origin", layout.channel_count,
                                               basis.size());

    for (int k = 0; k < basis.kpoints().count(); ++k) {
        projectors_at_origin(wave_vectors(basis, k, host_miller), basis.cell().volume(), layout,
                             tables, at_origin);

        const Vector3& kpoint = basis.kpoints().fractional[k];
        const FractionalWaveVector fractional_k = {kpoint[0], kpoint[1], kpoint[2]};
        for_each(
            "move_projectors_to_atoms", extents(layout.count, basis.counts()[k]),
            AMPED_KERNEL(int p, int g) {
                const FractionalWaveVector wave = plane_wave(fractional_k, miller, k, g);
                values(k, p, g) =
                    at_origin(channel(p), g) * structure_phase(wave, position, atom(p));
            });
    }
}

/// The largest number of channels of one species that share one (l, m).
int largest_partner_count(const Layout& layout) {
    int largest = 0;
    for (const std::vector<Channel>& channels : layout.channels) {
        for (const Channel& channel : channels) {
            const auto partners = std::ranges::count_if(
                channels, [&](const Channel& other) { return other.same_harmonic_as(channel); });
            largest = std::max(largest, static_cast<int>(partners));
        }
    }
    return largest;
}

/// The partner list and the couplings D_pq, each laid out (projector, slot).
struct Couplings {
    std::vector<int> partner;
    std::vector<double> coupling;
};

Couplings couplings_of(const Atoms& atoms, const std::vector<Pseudopotential>& pseudopotentials,
                       const Layout& layout, int slots) {
    Couplings result;
    result.partner.resize(static_cast<std::size_t>(layout.count) * slots);
    result.coupling.assign(result.partner.size(), 0.0);

    for (int atom = 0; atom < atoms.count(); ++atom) {
        const int species = atoms.species()[atom];
        const std::vector<Channel>& channels = layout.channels[species];
        const int first = layout.first_projector[atom];

        for (std::size_t c = 0; c < channels.size(); ++c) {
            const int p = first + static_cast<int>(c);
            const std::size_t row = static_cast<std::size_t>(p) * slots;

            // Unused slots point at the projector itself, with coupling zero.
            std::fill_n(result.partner.begin() + static_cast<std::ptrdiff_t>(row), slots, p);

            std::size_t slot = 0;
            for (std::size_t other = 0; other < channels.size(); ++other) {
                if (!channels[other].same_harmonic_as(channels[c])) continue;
                result.partner[row + slot] = first + static_cast<int>(other);
                result.coupling[row + slot] = pseudopotentials[species].coupling_between(
                    channels[c].radial, channels[other].radial);
                ++slot;
            }
        }
    }
    return result;
}

void require_valid(const Pseudopotential& p) {
    const auto require = [](bool condition, const char* message) {
        if (!condition) throw std::invalid_argument(std::string("NonlocalProjectors: ") + message);
    };
    const std::size_t mesh_size = p.radius.size();
    require(p.radial_weight.size() == mesh_size, "each mesh point needs an integration weight");
    require(p.coupling.size() == p.projectors.size() * p.projectors.size(),
            "each pair of projectors needs a coupling");
    for (const RadialProjector& projector : p.projectors) {
        require(projector.angular_momentum >= 0 && projector.angular_momentum <= 3,
                "the angular momentum must be 0, 1, 2 or 3");
        require(projector.values.size() == mesh_size, "a projector does not match the mesh");
        require(projector.points >= 2 && projector.points <= mesh_size,
                "a projector does not say where on the mesh it ends");
    }
}

}  // namespace

NonlocalProjectors::NonlocalProjectors(const PlaneWaveBasis& basis, const Atoms& atoms,
                                       const std::vector<Pseudopotential>& pseudopotentials) {
    atoms.require_pseudopotentials(pseudopotentials.size());
    std::ranges::for_each(pseudopotentials, require_valid);

    const Layout layout = layout_of(atoms, pseudopotentials);
    count_ = layout.count;
    partner_slots_ = largest_partner_count(layout);

    values_ = CoefficientBlock<Complex<double>>("projectors", basis.kpoints().count(), count_,
                                                basis.size());
    fill_projectors(basis, atoms, pseudopotentials, layout, values_);

    const Couplings couplings = couplings_of(atoms, pseudopotentials, layout, partner_slots_);
    partner_ = Table<int>("projector_partner", count_, partner_slots_);
    coupling_ = Table<double>("projector_coupling", count_, partner_slots_);
    copy_from_host(couplings.partner, partner_);
    copy_from_host(couplings.coupling, coupling_);
}

}  // namespace amped
