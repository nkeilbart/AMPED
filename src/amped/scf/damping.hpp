// SPDX-License-Identifier: Apache-2.0
//
// Damping the residual of the density at long wavelengths.
//
// Adding a residual R to the density changes the potential by 4 pi R(G) / G^2: enormously, at
// long wavelengths. In a metal or a long cell the electrons then move back even further than
// they came, and the charge sloshes from end to end. What should be added is the part of R
// that remains once the electrons have screened it.
//
// In a uniform electron gas, in the approximation of Thomas and Fermi, that is
//     R(G) G^2 / (G^2 + k^2),   k^2 = (4 / pi) (3 pi^2 n)^(1/3).
// Kerker's method uses the same form with a k that is chosen: G. P. Kerker, Phys. Rev. B
// 23, 3082 (1981). Where the density varies much, as between a slab and the vacuum, k
// depends on the place. The screened potential v of the residual then follows from
//     (-nabla^2 + k(r)^2) v = 4 pi R,
// and what remains of the residual is -nabla^2 v / (4 pi). For a constant k this is the
// formula above. The idea is that of D. Raczkowski, A. Canning and L. W. Wang, Phys. Rev. B 64,
// 121101 (2001). Their equation also has the gradient term of von Weizsaecker, which is left out
// here.
#pragma once

#include "amped/scf/half_basis.hpp"

namespace amped {

enum class DampingMethod {
    none,
    kerker,              ///< one wave vector k for the whole cell, which is chosen
    thomas_fermi,        ///< one k, from the mean density
    local_thomas_fermi,  ///< k from the density at each point, for surfaces
};

class ResidualDamping {
public:
    /// `kerker_wave_vector` is k in 1/bohr, for Kerker's method. `half` must outlive this.
    ResidualDamping(const HalfBasis& half, DampingMethod method, double kerker_wave_vector);

    /// Replaces the residual by the part that remains when it is screened by electrons of the
    /// given density. The number of electrons in it becomes zero. Returns the steps of conjugate
    /// gradients this took, none but for local_thomas_fermi. Overwrites the scratch of
    /// the grid; `values` is scratch with one value per grid point, and may be `density`.
    int apply(const Vector<double>& density, const Vector<Complex<double>>& residual,
              const Vector<double>& values);

private:
    int apply_locally(const Vector<double>& density, const Vector<Complex<double>>& residual,
                      const Vector<double>& values);

    const HalfBasis& half_;
    DampingMethod method_;
    double kerker_wave_vector_;

    // For local_thomas_fermi: k(r)^2, and the vectors of the conjugate gradients.
    Vector<double> screening_;
    Vector<Complex<double>> potential_;
    Vector<Complex<double>> remainder_;
    Vector<Complex<double>> direction_;
    Vector<Complex<double>> applied_;  ///< (-nabla^2 + k(r)^2) direction_
};

}  // namespace amped
