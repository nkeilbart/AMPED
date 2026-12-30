// SPDX-License-Identifier: Apache-2.0
//
// A norm-conserving pseudopotential of one chemical species, as read from a
// file and converted to Hartree atomic units.
//
// The potential an electron feels from one ion is split into a local part and
// a short-ranged nonlocal part in separable form,
//     V = V_local(r) + sum_ij |beta_i> D_ij <beta_j|,
// after L. Kleinman and D. M. Bylander, Phys. Rev. Lett. 48, 1425 (1982), with
// more than one projector per angular momentum as in D. R. Hamann, Phys. Rev. B
// 88, 085117 (2013). Each projector is a radial function times a spherical
// harmonic: the projector beta_i at the point r is
// beta_i(|r|) Y_lm(r / |r|).
//
// All radial functions are tabulated on the same radial mesh.
//
// This struct is all that the rest of the code sees of a pseudopotential file.
// The reader module around it (this directory) depends on nothing but the C++
// standard library; a reader for another file format only has to fill it.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace amped {

/// The radial part of one projector.
struct RadialProjector {
    int angular_momentum;

    /// r * beta(r) on the radial mesh, as stored in the file. Its scale is a
    /// convention of the program that wrote it: ONCVPSP normalizes the projectors,
    /// ld1.x does not. Only together with the coupling do they have a meaning.
    std::vector<double> values;

    /// The number of mesh points after which this projector is zero; the size of the mesh
    /// if the file does not say. The projectors of a species are integrated up to the
    /// largest of these, since that is how the programs that make the files use them.
    std::size_t points = 0;
};

struct Pseudopotential {
    std::string element;

    /// The exchange-correlation functional the file was generated with.
    std::string functional;

    /// The number of valence electrons, which is also the charge of the ion.
    double valence_charge = 0;

    /// The radial mesh r_i, in bohr.
    std::vector<double> radius;

    /// The integration weight dr/di of each mesh point, in bohr, so that the
    /// integral of f(r) dr is a sum of f(r_i) * weight_i with Simpson factors.
    std::vector<double> radial_weight;

    /// V_local(r) in hartree. It approaches -valence_charge / r at large r.
    std::vector<double> local_potential;

    std::vector<RadialProjector> projectors;

    /// D_ij, stored row after row: coupling[i * n + j] for n projectors. Its scale is
    /// such that beta_i(r) D_ij beta_j(r') is in hartree / bohr^3. It is zero between
    /// projectors of different angular momentum.
    std::vector<double> coupling;

    /// The density of the frozen core electrons, in electrons per bohr^3, for
    /// the nonlinear core correction. Empty if the file has none.
    std::vector<double> core_density;

    /// 4 pi r^2 times the valence density of the free atom, in electrons per
    /// bohr. Used to build the starting density.
    std::vector<double> atomic_density;

    /// The number of radial projectors. Each stands for 2 l + 1 projectors in space.
    [[nodiscard]] int projector_count() const { return static_cast<int>(projectors.size()); }

    [[nodiscard]] double coupling_between(int i, int j) const {
        return coupling[static_cast<std::size_t>(i) * projectors.size() +
                        static_cast<std::size_t>(j)];
    }
};

}  // namespace amped
