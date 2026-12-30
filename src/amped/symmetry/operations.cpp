// SPDX-License-Identifier: Apache-2.0
#include "amped/symmetry/operations.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <optional>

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

/// The translations that put the first atom, once rotated, onto an atom of its species. The
/// shortest comes first.
std::vector<Vector3> possible_translations(const IntegerMatrix3& rotation, const Atoms& atoms,
                                           double tolerance) {
    const Vector3 rotated = transformed({.rotation = rotation}, atoms.fractional()[0]);
    std::vector<Vector3> translations;
    for (int target = 0; target < atoms.count(); ++target) {
        if (atoms.species()[target] != atoms.species()[0]) continue;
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
                                       double tolerance) {
    if (atoms.count() == 0) return Vector3{0, 0, 0};
    for (const Vector3& translation : possible_translations(rotation, atoms, tolerance)) {
        if (is_symmetry_of(atoms, {.rotation = rotation, .translation = translation}, tolerance)) {
            return translation;
        }
    }
    return std::nullopt;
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
    std::vector<SymmetryOperation> operations;
    for (const SymmetryOperation& candidate : lattice_symmetries(cell, tolerance)) {
        if (const auto translation = translation_for(candidate.rotation, atoms, tolerance)) {
            operations.push_back({.rotation = candidate.rotation, .translation = *translation});
        }
    }
    return operations;
}

}  // namespace amped
