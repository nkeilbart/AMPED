// SPDX-License-Identifier: Apache-2.0
//
// The projectors of the nonlocal pseudopotential in the plane-wave basis.
//
// The nonlocal potential of all atoms is
//     V_nl = sum_pq |beta_p> D_pq <beta_q|,
// where p and q run over the projectors of all atoms. One projector belongs to
// one atom, one radial function of its species and one spherical harmonic
// (l, m). In the plane-wave basis of k-point k,
//     <k+G | beta_p> = (4 pi / sqrt(volume)) (-i)^l Y_lm(k+G)
//                      * beta_l(|k+G|) * exp(-i (k+G) . tau),
//     beta_l(q) = integral of r^2 beta(r) j_l(q r) dr,
// with tau the position of the atom.
//
// D_pq couples only projectors on the same atom with the same (l, m), so each
// projector has a few partners at most. They are stored as a short list per
// projector.
#pragma once

#include "amped/basis/atoms.hpp"
#include "amped/basis/plane_waves.hpp"
#include "amped/pseudopotential_reader/pseudopotential.hpp"

#include <vector>

namespace amped {

class NonlocalProjectors {
public:
    /// Tabulates the projectors of all atoms for the plane waves of `basis`.
    /// `pseudopotentials` holds one entry per species.
    NonlocalProjectors(const PlaneWaveBasis& basis, const Atoms& atoms,
                       const std::vector<Pseudopotential>& pseudopotentials);

    /// The number of projectors of all atoms together.
    [[nodiscard]] int count() const { return count_; }

    /// The largest number of partners any projector has.
    [[nodiscard]] int partner_slots() const { return partner_slots_; }

    /// <k+G | beta_p>, zero at padding entries of the basis. Stored like a
    /// block of bands, with the projector in place of the band:
    /// indexed (k-point, projector, plane wave). Its scale is that of the
    /// pseudopotential file; only together with coupling() is it an energy.
    [[nodiscard]] const CoefficientBlock<Complex<double>>& values() const { return values_; }

    /// The projectors that projector p is coupled to, itself included.
    /// Indexed (projector, slot). Unused slots hold p with coupling zero.
    [[nodiscard]] const Table<int>& partner() const { return partner_; }

    /// D_pq for q = partner(p, slot). Indexed (projector, slot).
    [[nodiscard]] const Table<double>& coupling() const { return coupling_; }

private:
    int count_ = 0;
    int partner_slots_ = 0;
    CoefficientBlock<Complex<double>> values_;
    Table<int> partner_;
    Table<double> coupling_;
};

}  // namespace amped
