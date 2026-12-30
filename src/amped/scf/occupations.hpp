// SPDX-License-Identifier: Apache-2.0
//
// How many electrons each band holds.
//
// For now only systems with a gap: the lowest bands are full, with two
// electrons each (one per spin), and the rest are empty. Metals need
// fractional occupations near the Fermi level, which come later.
#pragma once

#include "amped/basis/kpoints.hpp"
#include "amped/device/parallel.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace amped {

/// Fills `weights`, indexed (band, k-point), with the electrons in each band
/// times the weight of its k-point: 2 w_k for the lowest electrons / 2 bands
/// and zero above. Throws if the electrons do not fill whole bands or there
/// are too few bands.
inline void fill_lowest_bands(double electrons, const KPoints& kpoints,
                              const VectorBatch<double>& weights) {
    if (std::cmp_not_equal(kpoints.count(), weights.extent(1))) {
        throw std::invalid_argument("occupations: the weights do not match the k-points");
    }
    const int occupied = static_cast<int>(std::lround(electrons / 2));
    if (std::abs(electrons - 2 * occupied) > 1e-8) {
        throw std::invalid_argument("occupations: an odd number of electrons needs smearing");
    }
    if (std::cmp_greater(occupied, weights.extent(0))) {
        throw std::invalid_argument("occupations: fewer bands than occupied states");
    }
    const Vector<double> kpoint_weight("kpoint_weights", kpoints.weights.size());
    copy_from_host(kpoints.weights, kpoint_weight);
    for_each(
        "fill_lowest_bands", extents(weights.extent(0), weights.extent(1)),
        AMPED_KERNEL(int band, int k) {
            weights(band, k) = band < occupied ? 2 * kpoint_weight(k) : 0.0;
        });
}

/// sum over bands and k-points of weight * eigenvalue: the band energy.
template <RealScalar Real>
double band_energy(const VectorBatch<double>& weights, const VectorBatch<Real>& eigenvalues) {
    return sum_over<double>(
        "band_energy", extents(weights.extent(0), weights.extent(1)),
        AMPED_KERNEL(int band, int k, double& sum) {
            sum += weights(band, k) * static_cast<double>(eigenvalues(band, k));
        });
}

}  // namespace amped
