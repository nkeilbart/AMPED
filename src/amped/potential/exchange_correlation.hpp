// SPDX-License-Identifier: Apache-2.0
//
// The exchange-correlation energy and potential of a density on the grid.
//
// With the energy density f(n, sigma) of the functional, sigma = |grad n|^2,
//     E_xc = integral of f dr,
//     V_xc = df/dn - div( 2 df/dsigma grad n ).
// The second term is the gradient correction; it comes from varying sigma and
// integrating by parts (J. A. White and D. M. Bird, Phys. Rev. B 50, 4954
// (1994), discuss its evaluation on a grid). The gradient and the divergence
// are taken in reciprocal space, where they are multiplications by i G.
//
// All functions here are real and the fields of the grid are complex, so two components
// of a vector share one field: the pair (a_x, a_y) is stored as a_x + i a_y. Then
//     the gradient of f is the pair (d/dx + i d/dy) f,
//     the divergence of a is the real part of (d/dx - i d/dy)(a_x + i a_y);
// the imaginary part of the latter is da_y/dx - da_x/dy. One evaluation takes 6 FFTs instead
// of 8, and needs two fields instead of one for each component.
//
// The functionals themselves are in src/amped/xc.
#pragma once

#include "amped/density/density_grid.hpp"
#include "amped/potential/device_xc.hpp"

namespace amped {

/// Adds the exchange-correlation potential of `density` to `potential`, both
/// with one value per grid point, and returns E_xc in hartree.
///
/// Uses both fields of the grid's scratch.
double add_exchange_correlation(xc::Functional functional, const DensityGrid& grid,
                                const Vector<double>& density, const Vector<double>& potential);

}  // namespace amped
