// SPDX-License-Identifier: Apache-2.0
#include "amped/symmetry/irreducible_kpoints.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace amped {

namespace {

/// sign * R^T k.
Vector3 image_of(const Vector3& k, const SymmetryOperation& operation, double sign) {
    Vector3 image{};
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) image[j] += sign * operation.rotation[i][j] * k[i];
    }
    return image;
}

/// The k-points sorted into boxes of the unit cell of fractional coordinates. The points near a
/// given one are then found without looking at all of them, which would take seconds for the
/// tens of thousands of points of a dense grid.
class Boxes {
public:
    static constexpr int per_axis = 1024;

    explicit Boxes(const std::vector<Vector3>& points) {
        for (std::size_t i = 0; i < points.size(); ++i) {
            members_[key_of(box_of(points[i]))].push_back(static_cast<int>(i));
        }
    }

    /// Calls visit(i) for every point i in the box of `point` and in the boxes around it: all
    /// points that are closer than the width of a box, and some more.
    template <typename Visit>
    void for_each_near(const Vector3& point, const Visit& visit) const {
        const Box centre = box_of(point);
        for (int dx = -1; dx <= 1; ++dx) {
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dz = -1; dz <= 1; ++dz) {
                    const auto found =
                        members_.find(key_of({centre[0] + dx, centre[1] + dy, centre[2] + dz}));
                    if (found == members_.end()) continue;
                    for (const int i : found->second) visit(i);
                }
            }
        }
    }

private:
    using Box = std::array<int, 3>;

    static Box box_of(const Vector3& point) {
        Box box{};
        for (int axis = 0; axis < 3; ++axis) {
            box[axis] = static_cast<int>((point[axis] - std::floor(point[axis])) * per_axis);
        }
        return box;
    }

    /// One number for a box. Boxes beyond one end of the cell are those at the other end.
    static int key_of(const Box& box) {
        int key = 0;
        for (const int b : box) key = key * per_axis + (b + per_axis) % per_axis;
        return key;
    }

    std::unordered_map<int, std::vector<int>> members_;
};

}  // namespace

KPoints irreducible_kpoints(const KPoints& kpoints,
                            const std::vector<SymmetryOperation>& operations, bool time_reversal,
                            double tolerance) {
    if (!(tolerance >= 0) || tolerance > 1.0 / Boxes::per_axis) {
        throw std::invalid_argument("irreducible_kpoints: the tolerance is negative or too large");
    }
    KPoints reduced;
    const Boxes boxes(kpoints.fractional);
    std::vector<bool> taken(kpoints.count(), false);
    for (int k = 0; k < kpoints.count(); ++k) {
        if (taken[k]) continue;
        double weight = kpoints.weights[k];
        for (const SymmetryOperation& operation : operations) {
            for (const double sign : {1.0, -1.0}) {
                if (sign < 0 && !time_reversal) continue;
                const Vector3 image = image_of(kpoints.fractional[k], operation, sign);
                boxes.for_each_near(image, [&](int other) {
                    if (other > k && !taken[other] &&
                        same_site(image, kpoints.fractional[other], tolerance)) {
                        taken[other] = true;
                        weight += kpoints.weights[other];
                    }
                });
            }
        }
        reduced.fractional.push_back(kpoints.fractional[k]);
        reduced.weights.push_back(weight);
    }
    return reduced;
}

}  // namespace amped
