// SPDX-License-Identifier: Apache-2.0
//
// Enforces the central memory rule: once setup is done, the operations an SCF
// iteration is made of neither allocate arrays nor copy them.
//
// The test runs every device-layer operation on scratch from the Workspace and
// fails if the AllocationCounter sees a single allocation or copy.
#include "amped/device/allocation_counter.hpp"
#include "amped/device/fft.hpp"
#include "amped/device/linear_algebra.hpp"
#include "amped/device/parallel.hpp"
#include "amped/device/workspace.hpp"
#include "amped/testing/helpers.hpp"

#include <catch2/catch_template_test_macros.hpp>

namespace amped::no_allocation_test {

TEMPLATE_TEST_CASE("device-layer operations do not allocate or copy", "[device][allocation]", float,
                   double) {
    using Real = TestType;
    using S = Complex<Real>;

    WorkspaceShape shape;
    shape.kpoints = 2;
    shape.bands = 6;
    shape.coefficients = 200;
    shape.grid = {8, 8, 8};
    shape.fft_bands = 6;

    // Setup: everything here may allocate.
    Workspace<Real> workspace(shape);
    LinearAlgebra linear_algebra(
        LinearAlgebraShape{.max_dimension = shape.bands, .max_matrices = shape.kpoints});
    DenseMatrixBatch<S> overlaps("overlaps", shape.bands, shape.bands, shape.kpoints);
    VectorBatch<Real> all_eigenvalues("eigenvalues", shape.bands, shape.kpoints);
    Vector<Real> eigenvalues("eigenvalues", shape.bands);
    auto bands_lease = workspace.coefficient_blocks.borrow();
    for (int k = 0; k < shape.kpoints; ++k) {
        BandBlock<S> bands = bands_at(bands_lease.view(), k);
        testing::fill_with_samples(bands, k);
    }
    auto grid_setup = workspace.grid_blocks.borrow();
    BatchedFft<Real> fft(grid_setup.view());
    Kokkos::deep_copy(grid_setup.view(), S(1, 0));

    // Kokkos allocates its own scratch memory for reductions once per program, at the
    // first reduction. Without this one, the test would depend on what ran before it.
    sum_over<Real>("first_reduction", extents(1), AMPED_KERNEL(int, Real& sum) { sum += Real(1); });

    // The loop: nothing here may allocate or copy.
    AllocationCounter counter;
    Real largest = 0;
    Real total = 0;
    for (int iteration = 0; iteration < 3; ++iteration) {
        fft.to_reciprocal(grid_setup.view());
        fft.to_real(grid_setup.view());
        fft.to_reciprocal_unscaled(grid_setup.view());

        fill("fill", eigenvalues, Real(1));
        for_each(
            "for_each", extents(shape.bands), AMPED_KERNEL(int i) { eigenvalues(i) += Real(i); });
        largest += max_over<Real>(
            "max_over", extents(shape.bands),
            AMPED_KERNEL(int i, Real& current) { current = Kokkos::max(current, eigenvalues(i)); });
        total += sum_over<Real>(
            "sum_over", extents(shape.bands),
            AMPED_KERNEL(int i, Real& sum) { sum += eigenvalues(i); });

        auto rotated_lease = workspace.coefficient_blocks.borrow();
        auto matrix_lease = workspace.band_matrices.borrow();
        const DenseMatrix<S> matrix = matrix_at(matrix_lease.view(), 0);
        for (int k = 0; k < shape.kpoints; ++k) {
            BandBlock<S> bands = bands_at(bands_lease.view(), k);
            BandBlock<S> rotated = bands_at(rotated_lease.view(), k);

            // Orthonormalize, then diagonalize the overlap and rotate.
            linear_algebra.overlap(bands, bands, matrix);
            linear_algebra.cholesky(matrix);
            linear_algebra.solve_upper_triangular(matrix, bands);
            linear_algebra.invert_upper_triangular(matrix);
            linear_algebra.overlap(bands, bands, matrix);
            linear_algebra.hermitian_eigensolve(matrix, eigenvalues);
            linear_algebra.rotate(bands, matrix, rotated);
        }

        // The same for all k-points at once.
        linear_algebra.overlap_each<S>(bands_lease.view(), bands_lease.view(), overlaps);
        linear_algebra.cholesky_each(overlaps);
        linear_algebra.overlap_each<S>(bands_lease.view(), bands_lease.view(), overlaps);
        linear_algebra.hermitian_eigensolve_each(overlaps, all_eigenvalues);
        linear_algebra.rotate_each<S>(bands_lease.view(), overlaps, rotated_lease.view());
    }
    Kokkos::fence();

    REQUIRE(counter.allocations() == 0);
    REQUIRE(counter.deep_copies() == 0);

    // 1 + (0 ... 5) in each of three iterations.
    REQUIRE(largest == Real(3 * 6));
    REQUIRE(total == Real(3 * 21));
}

}  // namespace amped::no_allocation_test
