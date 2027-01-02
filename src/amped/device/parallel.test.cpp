// SPDX-License-Identifier: Apache-2.0
#include "amped/device/parallel.hpp"

#include <catch2/catch_test_macros.hpp>

namespace amped::parallel_test {

TEST_CASE("for_each visits every index combination once", "[device][parallel]") {
    const int rows = 4;
    const int columns = 7;
    BandBlock<int> visits("visits", rows, columns);

    for_each(
        "count_visits", extents(rows, columns),
        AMPED_KERNEL(int row, int column) { visits(row, column) += 1 + row * columns + column; });

    auto host = host_copy(visits);
    for (int row = 0; row < rows; ++row) {
        for (int column = 0; column < columns; ++column) {
            REQUIRE(host(row, column) == 1 + row * columns + column);
        }
    }
}

TEST_CASE("for_each handles a single index", "[device][parallel]") {
    const int count = 25;
    Vector<int> values("values", count);

    for_each("fill", extents(count), AMPED_KERNEL(int i) { values(i) = 2 * i; });

    auto host = host_copy(values);
    for (int i = 0; i < count; ++i) REQUIRE(host(i) == 2 * i);
}

TEST_CASE("sum_over adds every contribution", "[device][parallel]") {
    // The sum of i * j over 0 <= i < 10, 0 <= j < 20 is 45 * 190.
    const auto total = sum_over<long>(
        "sum", extents(10, 20),
        AMPED_KERNEL(int i, int j, long& sum) { sum += static_cast<long>(i) * j; });
    REQUIRE(total == 45L * 190L);
}

TEST_CASE("sum_over_last adds over the last index alone", "[device][parallel]") {
    const VectorBatch<double> sums("sums", 3, 4);
    sum_over_last<double>(
        "sums", extents(3, 4, 100), sums,
        AMPED_KERNEL(int i, int j, int l, double& sum) { sum += 10 * i + j + l; });
    const auto host = host_copy(sums);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 4; ++j) REQUIRE(host(i, j) == 100 * (10 * i + j) + 4950);
    }
}

TEST_CASE("max_over finds the largest contribution", "[device][parallel]") {
    const auto largest = max_over<double>(
        "max", extents(10, 20), AMPED_KERNEL(int i, int j, double& current) {
            current = Kokkos::max(current, 0.5 * i - j);
        });
    REQUIRE(largest == 4.5);
}

}  // namespace amped::parallel_test
