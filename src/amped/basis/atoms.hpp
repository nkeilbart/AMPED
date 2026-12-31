// SPDX-License-Identifier: Apache-2.0
//
// The atoms in the cell.
#pragma once

#include "amped/basis/vector3.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

namespace amped {

/// The species and the position of each atom.
class Atoms {
public:
    /// `species` holds an index into the list of pseudopotentials for each atom.
    /// `fractional` holds the positions along the lattice vectors:
    /// tau = f1 a1 + f2 a2 + f3 a3. Throws std::invalid_argument if the two differ in
    /// length or if a species is negative.
    Atoms(std::vector<int> species, std::vector<Vector3> fractional)
        : species_(std::move(species)), fractional_(std::move(fractional)) {
        if (species_.size() != fractional_.size()) {
            throw std::invalid_argument("Atoms: each atom needs a species and a position");
        }
        if (std::ranges::any_of(species_, [](int s) { return s < 0; })) {
            throw std::invalid_argument("Atoms: a species is negative");
        }
    }

    [[nodiscard]] int count() const { return static_cast<int>(species_.size()); }
    [[nodiscard]] const std::vector<int>& species() const { return species_; }
    [[nodiscard]] const std::vector<Vector3>& fractional() const { return fractional_; }

    /// Throws std::invalid_argument if an atom has a species for which there is no
    /// pseudopotential among `pseudopotential_count`.
    void require_pseudopotentials(std::size_t pseudopotential_count) const {
        const auto missing = [&](int s) {
            return std::cmp_greater_equal(s, pseudopotential_count);
        };
        if (std::ranges::any_of(species_, missing)) {
            throw std::invalid_argument("Atoms: an atom has a species without a pseudopotential");
        }
    }

private:
    std::vector<int> species_;
    std::vector<Vector3> fractional_;
};

}  // namespace amped
