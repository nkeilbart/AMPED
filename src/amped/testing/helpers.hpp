// SPDX-License-Identifier: Apache-2.0
//
// Small helpers shared by the unit tests.
#pragma once

#include "amped/device/parallel.hpp"
#include "amped/device/types.hpp"

namespace amped::testing {

/// Agreement expected between two computations of the same number.
template <Scalar S>
constexpr RealOf<S> tolerance() {
    return std::same_as<RealOf<S>, float> ? RealOf<S>(2e-4) : RealOf<S>(1e-11);
}

/// A smooth, deterministic test value that differs for every (band, coefficient)
/// and has a nonzero imaginary part when S is complex. Usable on the device.
template <Scalar S>
AMPED_DEVICE_FUNCTION S sample(int band, int coefficient, int seed) {
    using Real = RealOf<S>;
    const Real phase =
        Real(0.37) * Real(band + 1) * Real(coefficient + seed) + Real(0.11) * Real(seed);
    const Real amplitude = Real(1) / Real(1 + (coefficient + 3 * band) % 7);
    if constexpr (is_complex<S>) {
        return S(amplitude * Kokkos::cos(phase), amplitude * Kokkos::sin(Real(1.7) * phase));
    } else {
        return amplitude * Kokkos::cos(phase);
    }
}

/// The complex conjugate, which for real scalars is the value itself.
template <Scalar S>
AMPED_DEVICE_FUNCTION S conjugate(const S& value) {
    if constexpr (is_complex<S>) {
        return Kokkos::conj(value);
    } else {
        return value;
    }
}

/// Fills a band block with sample values.
template <Scalar S>
void fill_with_samples(const BandBlock<S>& block, int seed) {
    for_each(
        "fill_with_samples", extents(block.extent(0), block.extent(1)),
        AMPED_KERNEL(int band, int coefficient) {
            block(band, coefficient) = sample<S>(band, coefficient, seed);
        });
}

}  // namespace amped::testing
