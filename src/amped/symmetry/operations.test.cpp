// SPDX-License-Identifier: Apache-2.0
#include "amped/symmetry/operations.hpp"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

namespace amped::operations_test {

namespace {

Cell cubic_cell(double a) {
    return Cell{{{{a, 0.0, 0.0}, {0.0, a, 0.0}, {0.0, 0.0, a}}}};
}

/// The primitive cell of the face-centred cubic lattice with cube edge a.
Cell fcc_cell(double a) {
    const double h = a / 2;
    return Cell{{{{0.0, h, h}, {h, 0.0, h}, {h, h, 0.0}}}};
}

/// The two atoms of the diamond structure.
Atoms diamond_atoms() {
    return Atoms{{0, 0}, {{0.0, 0.0, 0.0}, {0.25, 0.25, 0.25}}};
}

/// Whether every operation puts every atom onto an atom of its species.
bool maps_atoms_onto_atoms(const std::vector<SymmetryOperation>& operations, const Atoms& atoms) {
    for (const SymmetryOperation& operation : operations) {
        for (int atom = 0; atom < atoms.count(); ++atom) {
            const Vector3 moved = transformed(operation, atoms.fractional()[atom]);
            bool found = false;
            for (int other = 0; other < atoms.count(); ++other) {
                found = found || (atoms.species()[other] == atoms.species()[atom] &&
                                  same_site(moved, atoms.fractional()[other], 1e-6));
            }
            if (!found) return false;
        }
    }
    return true;
}

IntegerMatrix3 product(const IntegerMatrix3& a, const IntegerMatrix3& b) {
    IntegerMatrix3 result{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) result[i][j] += a[i][k] * b[k][j];
        }
    }
    return result;
}

}  // namespace

TEST_CASE("the lattice symmetries are those of the crystal system", "[symmetry]") {
    REQUIRE(lattice_symmetries(cubic_cell(7.0)).size() == 48);
    REQUIRE(lattice_symmetries(fcc_cell(10.2)).size() == 48);
    // Tetragonal, orthorhombic, and a lattice with only the inversion.
    REQUIRE(
        lattice_symmetries(Cell{{{{7.0, 0.0, 0.0}, {0.0, 7.0, 0.0}, {0.0, 0.0, 9.0}}}}).size() ==
        16);
    REQUIRE(
        lattice_symmetries(Cell{{{{7.0, 0.0, 0.0}, {0.0, 8.0, 0.0}, {0.0, 0.0, 9.0}}}}).size() ==
        8);
    REQUIRE(
        lattice_symmetries(Cell{{{{8.0, 0.3, 0.0}, {0.0, 7.5, 0.4}, {0.2, 0.0, 8.5}}}}).size() ==
        2);
    // Hexagonal.
    const double a = 6.0;
    REQUIRE(
        lattice_symmetries(
            Cell{{{{a, 0.0, 0.0}, {-a / 2, a * std::numbers::sqrt3 / 2, 0.0}, {0.0, 0.0, 9.0}}}})
            .size() == 24);
}

TEST_CASE("the lattice symmetries do not depend on the choice of cell", "[symmetry]") {
    // The simple cubic lattice, described by skewed lattice vectors.
    const double a = 7.0;
    const Cell skewed{{{{a, 0.0, 0.0}, {a, a, 0.0}, {2 * a, a, a}}}};
    REQUIRE(lattice_symmetries(skewed).size() == 48);
}

TEST_CASE("the identity comes first", "[symmetry]") {
    const auto operations = find_symmetries(fcc_cell(10.2), diamond_atoms());
    REQUIRE(operations.front().rotation == SymmetryOperation().rotation);
    REQUIRE(norm(operations.front().translation) == 0.0);
}

TEST_CASE("diamond has 48 operations, half of them with a translation", "[symmetry]") {
    const Atoms atoms = diamond_atoms();
    const auto operations = find_symmetries(fcc_cell(10.2), atoms);

    REQUIRE(operations.size() == 48);
    REQUIRE(maps_atoms_onto_atoms(operations, atoms));
    int with_translation = 0;
    for (const SymmetryOperation& operation : operations) {
        if (norm(operation.translation) > 1e-6) ++with_translation;
    }
    // With the first atom at the origin, these are the operations that exchange the two
    // atoms, such as the inversion about the middle of the bond.
    REQUIRE(with_translation == 24);
}

TEST_CASE("atoms lower the symmetry of the lattice", "[symmetry]") {
    const Cell cell = cubic_cell(7.0);
    // A single atom lowers nothing, wherever it is: every R has a translation
    // that brings the atom back to where it was.
    REQUIRE(find_symmetries(cell, Atoms{{0}, {{0.1, 0.2, 0.3}}}).size() == 48);
    // Two different atoms along the cube diagonal: the 6 operations that keep
    // the diagonal and its direction.
    const Atoms diagonal{{0, 1}, {{0.0, 0.0, 0.0}, {0.2, 0.2, 0.2}}};
    const auto operations = find_symmetries(cell, diagonal);
    REQUIRE(operations.size() == 6);
    REQUIRE(maps_atoms_onto_atoms(operations, diagonal));
    // Three atoms in general positions: nothing but the identity.
    const Atoms general{{0, 0, 1}, {{0.1, 0.2, 0.3}, {0.6, 0.55, 0.8}, {0.9, 0.05, 0.45}}};
    REQUIRE(find_symmetries(cell, general).size() == 1);
}

TEST_CASE("the rotations form a group when an atom is off by about the tolerance", "[symmetry]") {
    // Judged one by one, some of the 48 rotations of diamond pass and their products do not.
    const double tolerance = 1e-5;
    for (const double shift : {0.4e-5, 0.8e-5, 1.5e-5}) {
        const Atoms atoms{{0, 0}, {{0.0, 0.0, 0.0}, {0.25 + shift, 0.25, 0.25}}};
        const auto operations = find_symmetries(fcc_cell(10.2), atoms, tolerance);
        CAPTURE(shift);
        REQUIRE(operations.size() == (shift < tolerance / 2 ? 48 : 4));
        for (const SymmetryOperation& a : operations) {
            for (const SymmetryOperation& b : operations) {
                REQUIRE(std::ranges::count(operations, product(a.rotation, b.rotation),
                                           &SymmetryOperation::rotation) == 1);
            }
        }
    }
}

TEST_CASE("coordinates with six decimals keep the symmetry", "[symmetry]") {
    const double a = 6.0;
    const Cell cell{{{{a, 0.0, 0.0}, {-a / 2, a * std::numbers::sqrt3 / 2, 0.0}, {0.0, 0.0, 9.8}}}};
    const Atoms atoms{{0, 0}, {{0.333333, 0.666667, 0.25}, {0.666667, 0.333333, 0.75}}};
    REQUIRE(find_symmetries(cell, atoms).size() == 24);
}

TEST_CASE("each rotation gets its shortest translation", "[symmetry]") {
    // The doubled cell again. The inversion puts the first atom onto itself with a
    // translation of half a cell, and onto the second one with none.
    const Cell cell{{{{14.0, 0.0, 0.0}, {0.0, 7.0, 0.0}, {0.0, 0.0, 7.0}}}};
    const Atoms atoms{{0, 0}, {{0.25, 0.0, 0.0}, {0.75, 0.0, 0.0}}};
    for (const SymmetryOperation& operation : find_symmetries(cell, atoms)) {
        REQUIRE(norm(operation.translation) == 0.0);
    }
}

TEST_CASE("an operation may not exchange atoms of different species", "[symmetry]") {
    // An atom with a neighbour on either side along the first axis. If the neighbours are
    // alike the 16 operations of a rod are left, otherwise the 8 that do not exchange them.
    const std::vector<Vector3> positions = {{0.0, 0.0, 0.0}, {0.3, 0.0, 0.0}, {-0.3, 0.0, 0.0}};
    REQUIRE(find_symmetries(cubic_cell(7.0), Atoms{{0, 1, 1}, positions}).size() == 16);
    REQUIRE(find_symmetries(cubic_cell(7.0), Atoms{{0, 1, 2}, positions}).size() == 8);
}

TEST_CASE("a doubled cell gives one operation per rotation", "[symmetry]") {
    // Two identical atoms half a cell apart: a simple cubic crystal in a cell
    // twice as long as needed. The lattice is tetragonal.
    const Cell cell{{{{14.0, 0.0, 0.0}, {0.0, 7.0, 0.0}, {0.0, 0.0, 7.0}}}};
    const Atoms atoms{{0, 0}, {{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}}};
    const auto operations = find_symmetries(cell, atoms);

    REQUIRE(operations.size() == 16);
    for (const SymmetryOperation& operation : operations) {
        REQUIRE(norm(operation.translation) == 0.0);
    }
}

}  // namespace amped::operations_test
