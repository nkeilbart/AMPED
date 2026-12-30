// SPDX-License-Identifier: Apache-2.0
//
// The system the Hamiltonian and eigensolver benchmarks share: 64 atoms of
// silicon in a cubic cell of edge 20.4 bohr, a cutoff of 25 Ry, a 72^3 grid and
// one k-point. This is the case of the Quantum ESPRESSO comparison in
// docs/performance.md.
//
// Needs the silicon pseudopotential of the SG15 set: set AMPED_PSEUDO_DIR to
// the directory that holds Si_ONCV_PBE-1.1.upf.
#pragma once

#include "amped/device/parallel.hpp"
#include "amped/pseudopotential/local_potential.hpp"
#include "amped/pseudopotential/projectors.hpp"
#include "amped/pseudopotential_reader/upf.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

namespace amped::benchmark {

inline constexpr double silicon_edge = 20.4;    // bohr
inline constexpr double silicon_cutoff = 12.5;  // hartree
inline constexpr GridShape silicon_grid = {72, 72, 72};

/// 2 x 2 x 2 conventional cells of the diamond structure: 64 atoms.
inline Atoms silicon_atoms() {
    const std::array<Vector3, 8> conventional = {{{0, 0, 0},
                                                  {0, 0.5, 0.5},
                                                  {0.5, 0, 0.5},
                                                  {0.5, 0.5, 0},
                                                  {0.25, 0.25, 0.25},
                                                  {0.25, 0.75, 0.75},
                                                  {0.75, 0.25, 0.75},
                                                  {0.75, 0.75, 0.25}}};
    std::vector<Vector3> fractional;
    for (int x = 0; x < 2; ++x) {
        for (int y = 0; y < 2; ++y) {
            for (int z = 0; z < 2; ++z) {
                for (const Vector3& site : conventional) {
                    fractional.push_back({(site[0] + x) / 2, (site[1] + y) / 2, (site[2] + z) / 2});
                }
            }
        }
    }
    return {std::vector<int>(fractional.size(), 0), fractional};
}

/// Everything about the system that does not depend on the precision. The
/// potential is the local pseudopotential alone: there is no density yet.
struct Silicon {
    Cell cell{{{{silicon_edge, 0, 0}, {0, silicon_edge, 0}, {0, 0, silicon_edge}}}};
    PlaneWaveBasis basis{cell, silicon_grid, gamma_point(), silicon_cutoff};
    Atoms atoms = silicon_atoms();
    std::vector<Pseudopotential> species;
    NonlocalProjectors projectors;
    Vector<double> potential{
        "potential", static_cast<std::size_t>(silicon_grid[0]) * silicon_grid[1] * silicon_grid[2]};

    explicit Silicon(const std::string& pseudopotential_file)
        : species{read_upf(pseudopotential_file)}, projectors(basis, atoms, species) {
        const PlaneWaveBasis density_basis(cell, silicon_grid, gamma_point(), 4 * silicon_cutoff);
        local_pseudopotential(density_basis, atoms, species, potential);
    }
};

/// The path of the silicon pseudopotential, or nothing, with a message, if
/// AMPED_PSEUDO_DIR is not set.
inline std::optional<std::string> silicon_pseudopotential_file() {
    const char* directory = std::getenv("AMPED_PSEUDO_DIR");
    if (directory == nullptr) {
        std::printf("set AMPED_PSEUDO_DIR to the directory holding Si_ONCV_PBE-1.1.upf\n");
        return std::nullopt;
    }
    return std::string(directory) + "/Si_ONCV_PBE-1.1.upf";
}

/// Bands with different values everywhere. They are not orthonormal.
template <RealScalar Real>
void fill_bands(const CoefficientBlock<Complex<Real>>& bands) {
    for_each(
        "fill_bands", extents(bands.extent(0), bands.extent(1), bands.extent(2)),
        AMPED_KERNEL(int k, int band, int g) {
            const Real phase = Real(0.37) * Real(band + 1) * Real(g % 1009) + Real(k);
            bands(k, band, g) = Complex<Real>(Kokkos::cos(phase), Kokkos::sin(phase));
        });
}

}  // namespace amped::benchmark
