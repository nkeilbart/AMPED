// SPDX-License-Identifier: Apache-2.0
//
// The local part of the pseudopotentials of all atoms, on the real-space grid.
//
// In reciprocal space the potential of all ions is
//     V(G) = (1/volume) sum_atoms v_s(|G|) exp(-i G . tau),
// with one form factor v_s per species s,
//     v_s(q) = 4 pi * integral of r^2 V_local(r) sin(q r) / (q r) dr.
//
// V_local(r) approaches -Z/r, which cannot be integrated numerically. The
// Coulomb tail of a Gaussian charge, -Z erf(r) / r, is therefore subtracted on
// the mesh and its transform, -4 pi Z exp(-q^2/4) / q^2, added back in closed
// form:
//     v_s(q) = 4 pi [ integral of (r V_local(r) + Z erf(r)) sin(q r) / q dr
//                     - Z exp(-q^2/4) / q^2 ].
//
// At q = 0 the term -4 pi Z / q^2 diverges. It cancels against the same
// divergence in the electron-electron and ion-ion energies of a neutral cell
// and is left out everywhere. What remains at q = 0 is finite:
//     v_s(0) = 4 pi * integral of r^2 (V_local(r) + Z/r) dr.
#pragma once

#include "amped/basis/atoms.hpp"
#include "amped/basis/plane_waves.hpp"
#include "amped/pseudopotential/radial.hpp"
#include "amped/pseudopotential_reader/pseudopotential.hpp"

#include <vector>

namespace amped {

/// The form factor v_s(q) of one species, in hartree bohr^3.
class LocalFormFactor {
public:
    /// Prepares the form factor for 0 <= q <= largest_q (in 1/bohr).
    LocalFormFactor(const Pseudopotential& pseudopotential, double largest_q);

    [[nodiscard]] double operator()(double q) const;

private:
    double valence_charge_;

    /// The integral of (r V_local(r) + Z erf(r)) sin(q r) / q dr.
    RadialTable short_range_;
};

/// Fills `potential` with the local pseudopotential of all atoms, in hartree,
/// one value per point of the FFT grid in the order (x * ny + y) * nz + z.
///
/// `density_basis` lists the reciprocal lattice vectors to include: a basis
/// with the single k-point Gamma and the cutoff of the density.
/// `pseudopotentials` holds one entry per species.
void local_pseudopotential(const PlaneWaveBasis& density_basis, const Atoms& atoms,
                           const std::vector<Pseudopotential>& pseudopotentials,
                           const Vector<double>& potential);

}  // namespace amped
