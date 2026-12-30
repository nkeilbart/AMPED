// SPDX-License-Identifier: Apache-2.0
//
// A periodic function made of one spherical function around every atom.
//
// The local pseudopotential and the density that a calculation starts from are both of
// this kind. Their Fourier coefficients are
//     f(G) = (1/volume) sum_atoms f_s(|G|) exp(-i G . tau),
// with one transform f_s for each species s.
#pragma once

#include "amped/basis/atoms.hpp"
#include "amped/basis/plane_waves.hpp"

#include <functional>

namespace amped {

/// The transform f_s(q) of the function of species s, for q in 1/bohr.
using SpeciesTransform = std::function<double(int species, double q)>;

/// Throws unless `basis` lists reciprocal lattice vectors, that is, unless Gamma is its
/// only k-point.
void require_only_gamma(const PlaneWaveBasis& basis);

/// Writes f(G) for every reciprocal lattice vector of `basis` to band 0 of `coefficients`.
void superpose_atoms(const PlaneWaveBasis& basis, const Atoms& atoms, int species_count,
                     const SpeciesTransform& transform,
                     const CoefficientBlock<Complex<double>>& coefficients);

}  // namespace amped
