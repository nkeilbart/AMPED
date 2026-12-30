// SPDX-License-Identifier: Apache-2.0
//
// Entry point of the unit tests: starts Kokkos, then runs every test case.
#include "amped/device/types.hpp"

#include <catch2/catch_session.hpp>

int main(int argc, char* argv[]) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    return Catch::Session().run(argc, argv);
}
