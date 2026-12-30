// SPDX-License-Identifier: Apache-2.0
#include "amped/basis/atoms.hpp"

#include <catch2/catch_test_macros.hpp>

#include <stdexcept>

namespace amped::atoms_test {

TEST_CASE("each atom needs a species and a position", "[basis][atoms]") {
    const Atoms atoms({0, 1}, {{0.1, 0.2, 0.3}, {0.6, 0.55, 0.8}});
    REQUIRE(atoms.count() == 2);
    REQUIRE(atoms.species()[1] == 1);
    REQUIRE(atoms.fractional()[1] == Vector3{0.6, 0.55, 0.8});

    REQUIRE_THROWS_AS(Atoms({0, 1}, {{0.1, 0.2, 0.3}}), std::invalid_argument);
    REQUIRE_THROWS_AS(Atoms({-1}, {{0.1, 0.2, 0.3}}), std::invalid_argument);
}

TEST_CASE("each species needs a pseudopotential", "[basis][atoms]") {
    const Atoms atoms({0, 1}, {{0.1, 0.2, 0.3}, {0.6, 0.55, 0.8}});
    REQUIRE_NOTHROW(atoms.require_pseudopotentials(2));
    REQUIRE_THROWS_AS(atoms.require_pseudopotentials(1), std::invalid_argument);
}

}  // namespace amped::atoms_test
