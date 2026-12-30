// SPDX-License-Identifier: Apache-2.0
#include "amped/symmetry/irreducible_kpoints.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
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

/// The k-points sorted into boxes of the unit cell of fractional coordinates,
/// so that the points near a given one are found without looking at all of
/// them: with the tens of thousands of points of a dense grid, comparing
/// every image with every point takes seconds.
class Boxes {
public:
    Boxes(const std::vector<Vector3>& points, double tolerance)
        // A box is at least two tolerances wide: what lies within the
        // tolerance of a point is in its box or in one next to it.
        : per_axis_(std::clamp(static_cast<std::int64_t>(0.5 / tolerance), std::int64_t{1},
                               largest_per_axis)) {
        for (std::size_t i = 0; i < points.size(); ++i) {
            members_[key_of(box_of(points[i]))].push_back(static_cast<int>(i));
        }
    }

    /// Calls visit(i) for every point i in the box of `point` and in the
    /// boxes around it.
    template <typename Visit>
    void for_each_near(const Vector3& point, const Visit& visit) const {
        const Box centre = box_of(point);
        // With fewer than three boxes along an axis the neighbours coincide.
        const std::int64_t reach = per_axis_ >= 3 ? 1 : 0;
        for (std::int64_t dx = -reach; dx <= reach; ++dx) {
            for (std::int64_t dy = -reach; dy <= reach; ++dy) {
                for (std::int64_t dz = -reach; dz <= reach; ++dz) {
                    const auto found =
                        members_.find(key_of({wrapped(centre[0] + dx), wrapped(centre[1] + dy),
                                              wrapped(centre[2] + dz)}));
                    if (found == members_.end()) continue;
                    for (const int i : found->second) visit(i);
                }
            }
        }
    }

private:
    using Box = std::array<std::int64_t, 3>;
    /// Three box numbers fit into one 64-bit key.
    static constexpr std::int64_t largest_per_axis = std::int64_t{1} << 20;

    [[nodiscard]] std::int64_t wrapped(std::int64_t box) const {
        return ((box % per_axis_) + per_axis_) % per_axis_;
    }

    [[nodiscard]] Box box_of(const Vector3& point) const {
        Box box{};
        for (int axis = 0; axis < 3; ++axis) {
            const double within_cell = point[axis] - std::floor(point[axis]);
            box[axis] =
                wrapped(static_cast<std::int64_t>(within_cell * static_cast<double>(per_axis_)));
        }
        return box;
    }

    [[nodiscard]] std::int64_t key_of(const Box& box) const {
        return (box[0] * per_axis_ + box[1]) * per_axis_ + box[2];
    }

    std::int64_t per_axis_;
    std::unordered_map<std::int64_t, std::vector<int>> members_;
};

}  // namespace

KPoints irreducible_kpoints(const KPoints& kpoints,
                            const std::vector<SymmetryOperation>& operations, bool time_reversal,
                            double tolerance) {
    KPoints reduced;
    const Boxes boxes(kpoints.fractional, tolerance);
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
