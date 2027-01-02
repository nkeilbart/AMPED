// SPDX-License-Identifier: Apache-2.0
#include "amped/device/workspace_loan.hpp"

#include "amped/device/allocation_counter.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <stdexcept>

namespace amped::workspace_loan_test {

namespace {

WorkspaceShape small_shape() {
    WorkspaceShape shape;
    shape.kpoints = 2;
    shape.bands = 3;
    shape.coefficients = 5;
    shape.grid = {4, 3, 2};
    shape.fft_bands = 2;
    shape.projectors = 7;
    return shape;
}

}  // namespace

TEST_CASE("a loan makes two single-precision arrays of each double one", "[device][workspace]") {
    Workspace<double> lender(small_shape());
    Workspace<float> borrower;
    const Complex<double>* memory = nullptr;
    std::size_t size = 0;
    {
        const auto block = lender.coefficient_blocks.borrow();
        memory = block.view().data();
        size = block.view().size();
    }

    const AllocationCounter counter;
    const WorkspaceLoan loan(lender, borrower);
    REQUIRE(counter.allocations() == 0);

    REQUIRE(borrower.coefficient_blocks.size() == 2 * lender.coefficient_blocks.size());
    REQUIRE(borrower.projection_batches.size() == 2 * lender.projection_batches.size());
    const auto first = borrower.coefficient_blocks.borrow();
    const auto second = borrower.coefficient_blocks.borrow();
    REQUIRE(first.view().extent(0) == 2);
    REQUIRE(first.view().extent(1) == 3);
    REQUIRE(first.view().extent(2) == 5);
    // The two lie one after the other and fill the array of doubles.
    REQUIRE(static_cast<const void*>(first.view().data()) == memory);
    REQUIRE(second.view().data() == first.view().data() + size);
    REQUIRE(static_cast<const void*>(second.view().data() + size) == memory + size);

    const auto matrices = borrower.projection_batches.borrow();
    REQUIRE(matrices.view().extent(0) == 7);
    REQUIRE(matrices.view().stride(1) == 7);
}

TEST_CASE("only one side of a loan has scratch at a time", "[device][workspace]") {
    Workspace<double> lender(small_shape());
    Workspace<float> borrower;
    REQUIRE_THROWS_AS(borrower.grid_blocks.borrow(), std::runtime_error);
    {
        const WorkspaceLoan loan(lender, borrower);
        REQUIRE_NOTHROW(borrower.grid_blocks.borrow());
        REQUIRE_THROWS_AS(lender.coefficient_blocks.borrow(), std::runtime_error);
        REQUIRE_THROWS_AS(lender.one_band_blocks.borrow(), std::runtime_error);
        REQUIRE_THROWS_AS(lender.grid_blocks.borrow(), std::runtime_error);
        REQUIRE_THROWS_AS(lender.band_matrices.borrow(), std::runtime_error);
        REQUIRE_THROWS_AS(lender.projection_batches.borrow(), std::runtime_error);
    }
    REQUIRE_NOTHROW(lender.grid_blocks.borrow());
    REQUIRE_THROWS_AS(borrower.grid_blocks.borrow(), std::runtime_error);
}

TEST_CASE("scratch in use cannot be lent, and none is lost in the attempt", "[device][workspace]") {
    Workspace<double> lender(small_shape());
    Workspace<float> borrower;
    {
        const auto in_use = lender.band_matrices.borrow();
        REQUIRE_THROWS_AS(WorkspaceLoan(lender, borrower), std::runtime_error);
        REQUIRE_THROWS_AS(borrower.coefficient_blocks.borrow(), std::runtime_error);
    }
    REQUIRE_NOTHROW(WorkspaceLoan(lender, borrower));
}

TEST_CASE("the lender can keep blocks that are in use", "[device][workspace]") {
    Workspace<double> lender(small_shape());
    Workspace<float> borrower;
    const int blocks = lender.coefficient_blocks.size();
    const auto kept = lender.coefficient_blocks.borrow();
    REQUIRE_THROWS_AS(WorkspaceLoan(lender, borrower), std::runtime_error);
    const WorkspaceLoan loan(lender, borrower, 1);
    REQUIRE(borrower.coefficient_blocks.size() == 2 * (blocks - 1));
    REQUIRE_THROWS_AS(lender.coefficient_blocks.borrow(), std::runtime_error);
}

}  // namespace amped::workspace_loan_test
