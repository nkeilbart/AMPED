// SPDX-License-Identifier: Apache-2.0
#include "amped/device/allocation_counter.hpp"

#include "amped/device/types.hpp"

#include <catch2/catch_test_macros.hpp>

namespace amped::allocation_counter_test {

TEST_CASE("the counter sees array allocations", "[device][allocation]") {
    AllocationCounter counter;
    REQUIRE(counter.allocations() == 0);

    Vector<double> array("array", 100);
    REQUIRE(counter.allocations() == 1);
}

TEST_CASE("the counter sees array copies", "[device][allocation]") {
    Vector<double> source("source", 100);
    Vector<double> destination("destination", 100);

    AllocationCounter counter;
    Kokkos::deep_copy(destination, source);
    REQUIRE(counter.deep_copies() == 1);
    REQUIRE(counter.allocations() == 0);
}

TEST_CASE("passing an array around is neither an allocation nor a copy", "[device][allocation]") {
    Vector<double> array("array", 100);

    AllocationCounter counter;
    // Copying the handle is the point of this test.
    Vector<double> same_data = array;  // NOLINT(performance-unnecessary-copy-initialization)
    auto part = Kokkos::subview(array, Kokkos::make_pair(10, 20));
    REQUIRE(same_data.data() == array.data());
    REQUIRE(part.extent(0) == 10);
    REQUIRE(counter.allocations() == 0);
    REQUIRE(counter.deep_copies() == 0);
}

}  // namespace amped::allocation_counter_test
