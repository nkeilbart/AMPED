// SPDX-License-Identifier: Apache-2.0
#include "amped/symmetry/operations.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>
#include <set>

namespace amped {

namespace {

/// An integer combination of the lattice vectors, and where it points.
struct LatticeVector {
    std::array<int, 3> coefficients;
    Vector3 cartesian;
};

/// Every lattice vector as long as lattice vector `j`: the places a symmetry
/// operation can move it to.
std::vector<LatticeVector> images_of(const Cell& cell, int j, double tolerance) {
    const Matrix3& lattice = cell.lattice_vectors();
    const double length = norm(lattice[j]);
    // A vector of that length has coefficients no larger than this: the
    // coefficient along a_i is its projection on the reciprocal vector b_i.
    std::array<int, 3> bound{};
    for (int i = 0; i < 3; ++i) {
        const double b = norm(cell.reciprocal_vectors()[i]) / (2 * std::numbers::pi);
        bound[i] = static_cast<int>(std::floor(length * b + tolerance));
    }

    std::vector<LatticeVector> images;
    for (int n0 = -bound[0]; n0 <= bound[0]; ++n0) {
        for (int n1 = -bound[1]; n1 <= bound[1]; ++n1) {
            for (int n2 = -bound[2]; n2 <= bound[2]; ++n2) {
                const Vector3 cartesian = combination(
                    {static_cast<double>(n0), static_cast<double>(n1), static_cast<double>(n2)},
                    lattice);
                if (std::abs(norm(cartesian) - length) <= tolerance * length) {
                    images.push_back({.coefficients = {n0, n1, n2}, .cartesian = cartesian});
                }
            }
        }
    }
    return images;
}

/// Whether the operation puts every atom onto an atom of its species.
bool is_symmetry_of(const Atoms& atoms, const SymmetryOperation& operation, double tolerance) {
    for (int atom = 0; atom < atoms.count(); ++atom) {
        const Vector3 moved = transformed(operation, atoms.fractional()[atom]);
        bool found = false;
        for (int other = 0; other < atoms.count() && !found; ++other) {
            found = atoms.species()[other] == atoms.species()[atom] &&
                    same_site(moved, atoms.fractional()[other], tolerance);
        }
        if (!found) return false;
    }
    return true;
}

/// An atom of the species with the fewest atoms: it has the fewest places to go to.
int atom_of_rarest_species(const Atoms& atoms) {
    const auto& species = atoms.species();
    const auto rarest = std::ranges::min_element(
        species, {}, [&](int s) { return std::ranges::count(species, s); });
    return static_cast<int>(rarest - species.begin());
}

/// The translations that put atom `first`, once rotated, onto an atom of its species. The
/// shortest comes first.
std::vector<Vector3> possible_translations(const IntegerMatrix3& rotation, const Atoms& atoms,
                                           int first, double tolerance) {
    const Vector3 rotated = transformed({.rotation = rotation}, atoms.fractional()[first]);
    std::vector<Vector3> translations;
    for (int target = 0; target < atoms.count(); ++target) {
        if (atoms.species()[target] != atoms.species()[first]) continue;
        Vector3 translation{};
        for (int axis = 0; axis < 3; ++axis) {
            const double shift = atoms.fractional()[target][axis] - rotated[axis];
            // Into (-1/2, 1/2], with values within the tolerance of zero set to zero.
            const double reduced = shift - std::ceil(shift - 0.5);
            translation[axis] = std::abs(reduced) <= tolerance ? 0.0 : reduced;
        }
        translations.push_back(translation);
    }
    std::ranges::stable_sort(translations, {}, [](const Vector3& t) { return norm(t); });
    return translations;
}

/// The shortest translation that makes `rotation` a symmetry of the atoms, if there is one.
std::optional<Vector3> translation_for(const IntegerMatrix3& rotation, const Atoms& atoms,
                                       int first, double tolerance) {
    for (const Vector3& translation : possible_translations(rotation, atoms, first, tolerance)) {
        if (is_symmetry_of(atoms, {.rotation = rotation, .translation = translation}, tolerance)) {
            return translation;
        }
    }
    return std::nullopt;
}

/// `a` after `b`.
IntegerMatrix3 product(const IntegerMatrix3& a, const IntegerMatrix3& b) {
    IntegerMatrix3 result{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) result[i][j] += a[i][k] * b[k][j];
        }
    }
    return result;
}

/// Whether every product of two rotations of the set is in the set. A finite set of invertible
/// matrices then holds the inverses, too.
bool rotations_form_a_group(const std::vector<SymmetryOperation>& operations) {
    std::set<IntegerMatrix3> rotations;
    for (const SymmetryOperation& operation : operations) rotations.insert(operation.rotation);
    return std::ranges::all_of(rotations, [&](const IntegerMatrix3& a) {
        return std::ranges::all_of(
            rotations, [&](const IntegerMatrix3& b) { return rotations.contains(product(a, b)); });
    });
}

/// The operations that keep the lattice and the atoms to within `tolerance`, each judged by
/// itself.
std::vector<SymmetryOperation> operations_within(const Cell& cell, const Atoms& atoms,
                                                 double tolerance) {
    std::vector<SymmetryOperation> operations = lattice_symmetries(cell, tolerance);
    if (atoms.count() == 0) return operations;
    const int first = atom_of_rarest_species(atoms);
    std::erase_if(operations, [&](SymmetryOperation& operation) {
        const auto translation = translation_for(operation.rotation, atoms, first, tolerance);
        if (translation) operation.translation = *translation;
        return !translation;
    });
    return operations;
}

bool is_identity(const IntegerMatrix3& rotation) {
    return rotation == SymmetryOperation().rotation;
}

}  // namespace

Vector3 transformed(const SymmetryOperation& operation, const Vector3& fractional) {
    Vector3 result = operation.translation;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) result[i] += operation.rotation[i][j] * fractional[j];
    }
    return result;
}

bool same_site(const Vector3& a, const Vector3& b, double tolerance) {
    for (int axis = 0; axis < 3; ++axis) {
        const double difference = a[axis] - b[axis];
        if (std::abs(difference - std::round(difference)) > tolerance) return false;
    }
    return true;
}

std::vector<SymmetryOperation> lattice_symmetries(const Cell& cell, double tolerance) {
    const Matrix3& lattice = cell.lattice_vectors();
    const std::array<std::vector<LatticeVector>, 3> images = {images_of(cell, 0, tolerance),
                                                              images_of(cell, 1, tolerance),
                                                              images_of(cell, 2, tolerance)};
    // The images of two lattice vectors must also keep the angle between them.
    const auto keeps_angle = [&](const LatticeVector& a, int i, const LatticeVector& b, int j) {
        const double scale = norm(lattice[i]) * norm(lattice[j]);
        return std::abs(dot(a.cartesian, b.cartesian) - dot(lattice[i], lattice[j])) <=
               tolerance * scale;
    };

    std::vector<SymmetryOperation> operations;
    for (const LatticeVector& first : images[0]) {
        for (const LatticeVector& second : images[1]) {
            if (!keeps_angle(first, 0, second, 1)) continue;
            for (const LatticeVector& third : images[2]) {
                if (!keeps_angle(first, 0, third, 2) || !keeps_angle(second, 1, third, 2)) {
                    continue;
                }
                // Column j of R is where lattice vector j goes.
                SymmetryOperation operation;
                for (int i = 0; i < 3; ++i) {
                    operation.rotation[i] = {first.coefficients[i], second.coefficients[i],
                                             third.coefficients[i]};
                }
                const bool identity = is_identity(operation.rotation);
                operations.insert(identity ? operations.begin() : operations.end(), operation);
            }
        }
    }
    return operations;
}

std::vector<SymmetryOperation> find_symmetries(const Cell& cell, const Atoms& atoms,
                                               double tolerance) {
    constexpr int most_attempts = 20;  // the last one with a millionth of the tolerance
    for (int attempt = 0; attempt < most_attempts; ++attempt, tolerance /= 2) {
        auto operations = operations_within(cell, atoms, tolerance);
        if (rotations_form_a_group(operations)) return operations;
    }
    return {SymmetryOperation()};
}

}  // namespace amped
