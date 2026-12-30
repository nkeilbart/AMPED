// SPDX-License-Identifier: Apache-2.0
//
// How a density mixer weighs the iterations it remembers.
//
// Every method here ends in the same form. From the input densities n_i of the last
// iterations and their residuals R_i = (output of n_i) - n_i, the next input is
//     n = sum_i c_i n_i + step * D(sum_i c_i R_i)   with   sum_i c_i = 1,
// D being the damping. They differ in the weights c_i, which depend on the overlaps <R_i|R_j>
// alone. These are a few dozen numbers on the host, so the functions here return new vectors.
#pragma once

#include <vector>

namespace amped {

/// The overlaps <R_i|R_j> of the residuals, row after row, from the oldest iteration to the
/// newest.
struct ResidualOverlaps {
    int count = 0;
    std::vector<double> values;

    [[nodiscard]] double operator()(int i, int j) const { return values[i * count + j]; }
};

/// The weights that make sum_i c_i R_i as short as possible: P. Pulay, Chem. Phys. Lett. 73,
/// 393 (1980). Empty if the residuals are too nearly dependent to tell them apart.
std::vector<double> pulay_weights(const ResidualOverlaps& overlaps);

/// The weights of the modified Broyden method: D. D. Johnson, Phys. Rev. B 38, 12807
/// (1988), with all iterations weighted alike. It asks for the same as Pulay's method, plus
/// a term that keeps the changes from one iteration to the next from being combined with
/// large weights.
std::vector<double> broyden_weights(const ResidualOverlaps& overlaps);

}  // namespace amped
