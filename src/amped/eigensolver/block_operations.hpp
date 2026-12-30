// SPDX-License-Identifier: Apache-2.0
//
// Element-by-element operations on whole blocks of bands.
//
// The eigensolvers are built from three kinds of step: applying the
// Hamiltonian, dense linear algebra on the bands (both elsewhere), and the
// simple combinations of blocks collected here. Every operation covers all
// k-points and bands in one kernel, and none allocates.
#pragma once

#include "amped/device/parallel.hpp"

#include <cstdint>

namespace amped {

/// Fills a block with values between -0.5 and 0.5 that look random but are
/// the same in every run. Padding entries are filled too.
template <RealScalar Real>
void fill_with_noise(const CoefficientBlock<Complex<Real>>& block) {
    auto* const elements = block.data();
    for_each(
        "fill_with_noise", extents(block.size()), AMPED_KERNEL(std::int64_t i) {
            // Knuth's multiplicative hash: the high and the low half of the
            // product give the real and the imaginary part.
            const std::uint32_t mixed = static_cast<std::uint32_t>(i + 1) * 2654435761U;
            const Real real = static_cast<Real>(mixed >> 16U) / Real(65536) - Real(0.5);
            const Real imaginary = static_cast<Real>(mixed & 0xFFFFU) / Real(65536) - Real(0.5);
            elements[i] = Complex<Real>(real, imaginary);
        });
}

/// block <- factor * block
template <RealScalar Real>
void scale(const CoefficientBlock<Complex<Real>>& block, double factor) {
    const Real f = static_cast<Real>(factor);
    for_each(
        "scale", extents(block.extent(0), block.extent(1), block.extent(2)),
        AMPED_KERNEL(int k, int band, int g) { block(k, band, g) *= f; });
}

/// result = a x + b y. `result` may be one of x and y.
template <RealScalar Real>
void combine(double a, const CoefficientBlock<Complex<Real>>& x, double b,
             const CoefficientBlock<Complex<Real>>& y,
             const CoefficientBlock<Complex<Real>>& result) {
    const Real fa = static_cast<Real>(a);
    const Real fb = static_cast<Real>(b);
    for_each(
        "combine_two", extents(result.extent(0), result.extent(1), result.extent(2)),
        AMPED_KERNEL(int k, int band, int g) {
            result(k, band, g) = fa * x(k, band, g) + fb * y(k, band, g);
        });
}

/// result = a x + b y + c z. `result` may be one of x, y and z.
template <RealScalar Real>
void combine(double a, const CoefficientBlock<Complex<Real>>& x, double b,
             const CoefficientBlock<Complex<Real>>& y, double c,
             const CoefficientBlock<Complex<Real>>& z,
             const CoefficientBlock<Complex<Real>>& result) {
    const Real fa = static_cast<Real>(a);
    const Real fb = static_cast<Real>(b);
    const Real fc = static_cast<Real>(c);
    for_each(
        "combine_three", extents(result.extent(0), result.extent(1), result.extent(2)),
        AMPED_KERNEL(int k, int band, int g) {
            result(k, band, g) = fa * x(k, band, g) + fb * y(k, band, g) + fc * z(k, band, g);
        });
}

/// The real part of sum conj(left) * right over every k-point, band and
/// coefficient. With left = right this is the squared norm of the block.
template <RealScalar Real>
double inner_product(const CoefficientBlock<Complex<Real>>& left,
                     const CoefficientBlock<Complex<Real>>& right) {
    return sum_over<double>(
        "inner_product", extents(left.extent(0), left.extent(1), left.extent(2)),
        AMPED_KERNEL(int k, int band, int g, double& sum) {
            const Complex<Real> a = left(k, band, g);
            const Complex<Real> b = right(k, band, g);
            sum += static_cast<double>(a.real() * b.real() + a.imag() * b.imag());
        });
}

/// sum |h_psi - eigenvalue * psi|^2 over every k-point, band and coefficient:
/// how far the bands are from being eigenvectors. `eigenvalues` is indexed
/// (band, k-point).
template <RealScalar Real>
double squared_residual(const CoefficientBlock<Complex<Real>>& h_psi,
                        const CoefficientBlock<Complex<Real>>& psi,
                        const VectorBatch<Real>& eigenvalues) {
    return sum_over<double>(
        "squared_residual", extents(psi.extent(0), psi.extent(1), psi.extent(2)),
        AMPED_KERNEL(int k, int band, int g, double& sum) {
            const Complex<Real> r = h_psi(k, band, g) - eigenvalues(band, k) * psi(k, band, g);
            sum += static_cast<double>(r.real() * r.real() + r.imag() * r.imag());
        });
}

}  // namespace amped
