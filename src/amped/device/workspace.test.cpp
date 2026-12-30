// SPDX-License-Identifier: Apache-2.0
#include "amped/device/workspace.hpp"

#include "amped/device/allocation_counter.hpp"

#include <catch2/catch_test_macros.hpp>

namespace amped::workspace_test {

TEST_CASE("a scratch pool lends each array to one borrower at a time", "[device][workspace]") {
    ScratchPool<Vector<double>> pool("pool", 2, 10);

    REQUIRE_FALSE(pool.any_in_use());
    auto first = pool.borrow();
    REQUIRE(pool.any_in_use());
    auto second = pool.borrow();
    REQUIRE(first.view().data() != second.view().data());
    REQUIRE_THROWS(pool.borrow());
}

TEST_CASE("a scratch array returns to the pool when its lease ends", "[device][workspace]") {
    ScratchPool<Vector<double>> pool("pool", 1, 10);
    const double* address = nullptr;
    {
        auto lease = pool.borrow();
        address = lease.view().data();
    }
    auto again = pool.borrow();
    REQUIRE(again.view().data() == address);
}

TEST_CASE("borrowing from a pool does not allocate", "[device][workspace]") {
    ScratchPool<Vector<double>> pool("pool", 2, 10);

    AllocationCounter counter;
    {
        auto first = pool.borrow();
        auto second = pool.borrow();
    }
    REQUIRE(counter.allocations() == 0);
}

TEST_CASE("a workspace sizes its pools from the shape", "[device][workspace]") {
    WorkspaceShape shape;
    shape.kpoints = 2;
    shape.bands = 6;
    shape.coefficients = 50;
    shape.grid = {8, 6, 10};
    shape.fft_bands = 3;

    Workspace<float> workspace(shape);

    auto coefficients = workspace.coefficient_blocks.borrow();
    REQUIRE(coefficients.view().extent(0) == 2);
    REQUIRE(coefficients.view().extent(1) == 6);
    REQUIRE(coefficients.view().extent(2) == 50);

    auto grid = workspace.grid_blocks.borrow();
    REQUIRE(grid.view().extent(1) == 3);
    REQUIRE(grid.view().extent(4) == 10);

    auto matrix = workspace.band_matrices.borrow();
    REQUIRE(matrix.view().extent(0) == 6);
    REQUIRE(matrix.view().extent(1) == 6);
    REQUIRE(matrix.view().extent(2) == 2);
}

TEST_CASE("a lease trades its array with the caller's", "[device][workspace]") {
    ScratchPool<Vector<double>> pool("scratch", 1, 4);
    Vector<double> mine("mine", 4);
    const double* const my_memory = mine.data();
    const double* scratch_memory = nullptr;
    {
        const auto lease = pool.borrow();
        scratch_memory = lease.view().data();
        lease.exchange(mine);
        REQUIRE(lease.view().data() == my_memory);

        Vector<double> longer("longer", 5);
        REQUIRE_THROWS_AS(lease.exchange(longer), std::invalid_argument);
    }
    REQUIRE(mine.data() == scratch_memory);
    REQUIRE(pool.borrow().view().data() == my_memory);
}

}  // namespace amped::workspace_test
