// SPDX-License-Identifier: Apache-2.0
//
// The Kohn-Sham Hamiltonian, applied to a block of bands at all k-points.
//
//     H psi = T psi + V psi + V_nl psi
//
// T is the kinetic energy, V the local potential (the local pseudopotential
// plus, once there is a density, the Hartree and exchange-correlation
// potentials) and V_nl the nonlocal pseudopotential. Applying H is the kernel
// that every eigensolver is built on, and where a calculation spends most of
// its time.
//
// The Hamiltonian reads the potential from an array the caller keeps up to date, and
// borrows its scratch from the Workspace. In double precision it shares the
// projectors it is given. In single precision it holds a copy of them.
#pragma once

#include "amped/device/workspace.hpp"
#include "amped/hamiltonian/local_term.hpp"
#include "amped/hamiltonian/nonlocal_term.hpp"

namespace amped {

template <RealScalar Real>
class Hamiltonian {
public:
    using Block = CoefficientBlock<Complex<Real>>;

    /// `local_potential` holds one value per point of the basis's FFT grid, in
    /// hartree. The Hamiltonian keeps a handle to it, not a copy: when the
    /// caller changes the values, the next apply() uses them.
    ///
    /// When the projectors change, build a new Hamiltonian, and destroy the old one first:
    /// it keeps its projectors, the largest array, alive.
    ///
    /// The basis, workspace and linear algebra must outlive the Hamiltonian.
    /// `precision` is how the matrix products of the nonlocal term are done.
    Hamiltonian(const PlaneWaveBasis& basis, const NonlocalProjectors& projectors,
                const Vector<double>& local_potential, Workspace<Real>& workspace,
                LinearAlgebra& linear_algebra,
                ProductPrecision precision = ProductPrecision::native)
        : basis_(basis),
          nonlocal_(projectors),
          local_potential_(local_potential),
          workspace_(workspace),
          linear_algebra_(linear_algebra),
          precision_(precision),
          fft_(planned_for_grid_scratch(workspace)),
          one_band_fft_(planned_for_one_band(workspace)) {}

    /// h_psi = H psi for every band at every k-point. `h_psi` must not alias `psi`.
    void apply(const Block& psi, const Block& h_psi) const {
        const auto grid = workspace_.grid_blocks.borrow();
        if (psi.extent(1) == 1) {
            // Finding the top of the spectrum needs H for one band. Transforming the whole
            // grid block for it would cost as much as for all the bands it holds.
            apply_kinetic_and_local(basis_, one_band_fft_, local_potential_, psi,
                                    smaller_grid_block(grid.view(), 1), h_psi);
        } else {
            apply_kinetic_and_local(basis_, fft_, local_potential_, psi, grid.view(), h_psi);
        }

        const auto projections = workspace_.projection_batches.borrow();
        const auto coupled = workspace_.projection_batches.borrow();
        nonlocal_.add_to(linear_algebra_, precision_, psi, projections.view(), coupled.view(),
                         h_psi);
    }

    [[nodiscard]] const PlaneWaveBasis& basis() const { return basis_; }

    /// The local potential on the FFT grid, in hartree, with its present values.
    [[nodiscard]] const Vector<double>& local_potential() const { return local_potential_; }

    /// The FFT planned for the grid blocks of the workspace.
    [[nodiscard]] const BatchedFft<Real>& fft() const { return fft_; }

private:
    /// Plans the transforms for the workspace's grid scratch, handing it to the
    /// FFT library in pieces of the size that is fastest on this machine.
    static BatchedFft<Real> planned_for_grid_scratch(Workspace<Real>& workspace) {
        const auto grid = workspace.grid_blocks.borrow();
        return BatchedFft<Real>(grid.view(),
                                BatchedFft<Real>::fastest_transforms_per_call(grid.view()));
    }

    static BatchedFft<Real> planned_for_one_band(Workspace<Real>& workspace) {
        const auto grid = workspace.grid_blocks.borrow();
        return BatchedFft<Real>(smaller_grid_block(grid.view(), 1));
    }

    const PlaneWaveBasis& basis_;
    NonlocalTerm<Real> nonlocal_;
    Vector<double> local_potential_;
    Workspace<Real>& workspace_;
    LinearAlgebra& linear_algebra_;
    ProductPrecision precision_;
    BatchedFft<Real> fft_;
    BatchedFft<Real> one_band_fft_;
};

}  // namespace amped
