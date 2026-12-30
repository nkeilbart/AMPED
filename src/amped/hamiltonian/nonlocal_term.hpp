// SPDX-License-Identifier: Apache-2.0
//
// The nonlocal pseudopotential, applied to a block of bands.
//
// In the separable form of Kleinman and Bylander, Phys. Rev. Lett. 48, 1425
// (1982), generalized to several projectors per angular momentum by Hamann,
// Phys. Rev. B 88, 085117 (2013),
//     V_nl psi = sum_pq |beta_p> D_pq <beta_q | psi>,
// where p and q run over the projectors of all atoms. This is three steps:
//     projections(q, band) = sum_G conj(beta_q(G)) psi(band, G)    a matrix product
//     coupled(p, band)     = sum_q D_pq projections(q, band)       a few terms each
//     h_psi(band, G)      += sum_p beta_p(G) coupled(p, band)      a matrix product
// The two products take nearly all the time. They are done by the linear algebra of
// the device layer, for all k-points in one call: with the many k-points of a small
// cell, a call per k-point costs more than the product itself.
#pragma once

#include "amped/device/linear_algebra.hpp"
#include "amped/device/parallel.hpp"
#include "amped/pseudopotential/projectors.hpp"

#include <concepts>
#include <stdexcept>

namespace amped {

namespace detail {

/// The projectors in the precision of the wave functions. In double precision this is
/// the same array, not a copy: it can be the largest one of a calculation.
template <RealScalar Real>
CoefficientBlock<Complex<Real>> projectors_in_precision(
    const CoefficientBlock<Complex<double>>& source) {
    if constexpr (std::same_as<Real, double>) {
        return source;
    } else {
        const CoefficientBlock<Complex<Real>> values(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "amped::NonlocalTerm::projectors"),
            source.extent(0), source.extent(1), source.extent(2));
        for_each(
            "convert_projectors", extents(source.extent(0), source.extent(1), source.extent(2)),
            AMPED_KERNEL(int k, int p, int g) {
                values(k, p, g) = Complex<Real>(static_cast<Real>(source(k, p, g).real()),
                                                static_cast<Real>(source(k, p, g).imag()));
            });
        return values;
    }
}

/// coupled(p, band, k) = sum_q D_pq projections(q, band, k) for the first `bands` columns,
/// over the few q that projector p is coupled to: q = partner(p, slot) with
/// D_pq = coupling(p, slot).
template <RealScalar Real>
void couple_projections(const Table<int>& partner, const Table<double>& coupling, int bands,
                        const DenseMatrixBatch<Complex<Real>>& projections,
                        const DenseMatrixBatch<Complex<Real>>& coupled) {
    const int slots = static_cast<int>(partner.extent(1));
    for_each(
        "couple_projections", extents(coupled.extent(2), bands, coupled.extent(0)),
        AMPED_KERNEL(int k, int band, int p) {
            Complex<Real> sum(0);
            for (int slot = 0; slot < slots; ++slot) {
                sum +=
                    static_cast<Real>(coupling(p, slot)) * projections(partner(p, slot), band, k);
            }
            coupled(p, band, k) = sum;
        });
}

}  // namespace detail

template <RealScalar Real>
class NonlocalTerm {
public:
    using Block = CoefficientBlock<Complex<Real>>;
    using MatrixBatch = DenseMatrixBatch<Complex<Real>>;

    explicit NonlocalTerm(const NonlocalProjectors& projectors)
        : values_(detail::projectors_in_precision<Real>(projectors.values())),
          partner_(projectors.partner()),
          coupling_(projectors.coupling()) {}

    /// The number of projectors of all atoms together.
    [[nodiscard]] int projector_count() const { return static_cast<int>(values_.extent(1)); }

    /// h_psi += V_nl psi for every band at every k-point.
    ///
    /// `projections` and `coupled` are scratch, indexed (projector, band, k-point), with
    /// room for at least the bands of `psi`.
    void add_to(LinearAlgebra& linear_algebra, ProductPrecision precision, const Block& psi,
                const MatrixBatch& projections, const MatrixBatch& coupled,
                const Block& h_psi) const {
        check(psi, projections, coupled, h_psi);
        if (projector_count() == 0) return;

        using S = Complex<Real>;
        const int bands = static_cast<int>(psi.extent(1));
        linear_algebra.overlap_each<S>(values_, psi, projections, precision);
        detail::couple_projections(partner_, coupling_, bands, projections, coupled);
        linear_algebra.rotate_add_each<S>(values_, coupled, h_psi, precision);
    }

private:
    void check(const Block& psi, const MatrixBatch& projections, const MatrixBatch& coupled,
               const Block& h_psi) const {
        const bool blocks_match =
            psi.extent(0) == values_.extent(0) && psi.extent(2) == values_.extent(2) &&
            h_psi.extent(0) == psi.extent(0) && h_psi.extent(1) == psi.extent(1) &&
            h_psi.extent(2) == psi.extent(2);
        const auto fits = [&](const MatrixBatch& batch) {
            return batch.extent(0) == values_.extent(1) && batch.extent(1) >= psi.extent(1) &&
                   batch.extent(2) == psi.extent(0);
        };
        if (!blocks_match) {
            throw std::invalid_argument("NonlocalTerm: the blocks do not match the projectors");
        }
        if (!fits(projections) || !fits(coupled)) {
            throw std::invalid_argument(
                "NonlocalTerm: scratch must be (projectors) x (at least the bands) x (k-points)");
        }
    }

    /// <k+G | beta_p>, indexed (k-point, projector, plane wave).
    Block values_;
    Table<int> partner_;
    Table<double> coupling_;
};

}  // namespace amped
