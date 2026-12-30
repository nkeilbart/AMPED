// SPDX-License-Identifier: Apache-2.0
//
// The plane-wave coefficients of real functions, half of them.
//
// The coefficient of a real function at -G is the conjugate of the one at G. So G = 0 and
// one of each pair G, -G are enough.
#pragma once

#include "amped/density/density_grid.hpp"
#include "amped/device/parallel.hpp"

#include <array>
#include <vector>

namespace amped {

class HalfBasis {
public:
    /// The grid must outlive this object. Its scratch is used for the transforms.
    explicit HalfBasis(const DensityGrid& grid)
        : grid_(grid), chosen_(half_of(grid.basis())), g_squared_("g_squared", chosen_.extent(0)) {
        fill_g_squared(grid.basis(), chosen_, g_squared_);
    }

    [[nodiscard]] const DensityGrid& grid() const { return grid_; }
    [[nodiscard]] int size() const { return static_cast<int>(chosen_.extent(0)); }

    /// Where each vector of the half is in the basis of the grid.
    [[nodiscard]] const Vector<int>& chosen() const { return chosen_; }

    /// |G|^2 in 1/bohr^2.
    [[nodiscard]] const Vector<double>& g_squared() const { return g_squared_; }

    /// values(r) = sum_G coefficients(G) exp(i G.r), over both halves.
    void to_real(const Vector<Complex<double>>& coefficients, const Vector<double>& values) const {
        place(chosen_, g_squared_, coefficients, grid_.coefficients());
        grid_.to_real(1);
        fill("clear_values", values, 0.0);
        grid_.add_real_part(0, 1.0, values);
    }

    /// The reverse of to_real.
    void to_reciprocal(const Vector<double>& values,
                       const Vector<Complex<double>>& coefficients) const {
        grid_.load(values, 0);
        grid_.to_reciprocal(1);
        pick(chosen_, grid_.coefficients(), coefficients);
    }

    // The kernels are public because CUDA does not allow them in private functions.

    static void fill_g_squared(const PlaneWaveBasis& basis, const Vector<int>& chosen,
                               const Vector<double>& g_squared) {
        // kinetic_energy holds |G|^2 / 2.
        const auto& half_g_squared = basis.kinetic_energy();
        for_each(
            "fill_g_squared", extents(chosen.extent(0)),
            AMPED_KERNEL(int i) { g_squared(i) = 2 * half_g_squared(0, chosen(i)); });
    }

    static void place(const Vector<int>& chosen, const Vector<double>& g_squared,
                      const Vector<Complex<double>>& from,
                      const CoefficientBlock<Complex<double>>& to) {
        for_each(
            "clear_coefficients", extents(to.extent(2)),
            AMPED_KERNEL(int g) { to(0, 0, g) = Complex<double>(0); });
        // Twice every G but zero stands for G and -G: the real part of the sum over half of
        // the vectors is then the whole sum.
        for_each(
            "place_half", extents(chosen.extent(0)), AMPED_KERNEL(int i) {
                to(0, 0, chosen(i)) = (g_squared(i) == 0 ? 1.0 : 2.0) * from(i);
            });
    }

    static void pick(const Vector<int>& chosen, const CoefficientBlock<Complex<double>>& from,
                     const Vector<Complex<double>>& to) {
        for_each(
            "pick_half", extents(chosen.extent(0)),
            AMPED_KERNEL(int i) { to(i) = from(0, 0, chosen(i)); });
    }

private:
    /// The numbers of G = 0 and of one of every pair G, -G: the one whose first Miller index
    /// that is not zero is positive.
    static Vector<int> half_of(const PlaneWaveBasis& basis) {
        const auto miller = host_copy(basis.miller_indices());
        std::vector<int> chosen;
        chosen.reserve(basis.size() / 2 + 1);
        for (int g = 0; g < basis.size(); ++g) {
            const std::array<int, 3> m = {miller(0, g, 0), miller(0, g, 1), miller(0, g, 2)};
            if (m >= std::array<int, 3>{0, 0, 0}) chosen.push_back(g);
        }
        Vector<int> result("amped::HalfBasis::chosen", chosen.size());
        copy_from_host(chosen, result);
        return result;
    }

    const DensityGrid& grid_;
    Vector<int> chosen_;
    Vector<double> g_squared_;
};

}  // namespace amped
