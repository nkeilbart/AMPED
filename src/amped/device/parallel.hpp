// SPDX-License-Identifier: Apache-2.0
//
// Parallel loops over index ranges.
//
// These are the loop forms the rest of the code uses. They run on the GPU or on
// the CPU, whichever Kokkos was configured for. A loop body is written as
//
//   for_each("label", extents(bands, coefficients), AMPED_KERNEL(int band, int g) {
//       ...
//   });
//
// and is called once for every combination of indices, in no particular order.
// The indices arrive as std::int64_t. A loop body may take them as int, as above,
// where each index alone fits: use std::int64_t for a single loop over all points of
// all bands. The body may only capture arrays and plain values, by value.
#pragma once

#include "amped/device/types.hpp"

#include <array>
#include <concepts>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

/// Introduces a loop body that can run on the device.
#define AMPED_KERNEL KOKKOS_LAMBDA

/// Marks a function that loop bodies may call.
#define AMPED_DEVICE_FUNCTION KOKKOS_INLINE_FUNCTION

namespace amped {

/// The number of values each loop index takes.
template <std::size_t Rank>
using Extents = std::array<std::int64_t, Rank>;

/// Builds loop extents from any mix of integer types.
template <typename... Counts>
constexpr Extents<sizeof...(Counts)> extents(Counts... counts) {
    return {static_cast<std::int64_t>(counts)...};
}

namespace detail {

// Every loop runs as one flat loop over all index combinations, and the
// position in that loop is split back into the separate indices. Kokkos's own
// multi-dimensional loop was measured to be several times slower on a GPU for
// simple kernels over a large grid.

/// The combined index space of a loop: the last index runs fastest.
template <std::size_t Rank>
struct IndexSpace {
    Kokkos::Array<std::int64_t, Rank> extent;

    explicit IndexSpace(const Extents<Rank>& extents) {
        for (std::size_t axis = 0; axis < Rank; ++axis) extent[axis] = extents[axis];
    }

    /// The number of index combinations.
    [[nodiscard]] std::int64_t size() const {
        std::int64_t count = 1;
        for (std::size_t axis = 0; axis < Rank; ++axis) count *= extent[axis];
        return count;
    }

    /// The separate indices of position `flat` in the flat loop.
    [[nodiscard]] AMPED_DEVICE_FUNCTION Kokkos::Array<std::int64_t, Rank> indices_of(
        std::int64_t flat) const {
        Kokkos::Array<std::int64_t, Rank> indices;
        for (std::size_t axis = Rank; axis-- > 1;) {
            indices[axis] = flat % extent[axis];
            flat /= extent[axis];
        }
        indices[0] = flat;
        return indices;
    }
};

/// Calls kernel(indices[0], indices[1], ..., extra...).
template <typename Kernel, std::size_t Rank, std::size_t... Axis, typename... Extra>
AMPED_DEVICE_FUNCTION void call(const Kernel& kernel,
                                const Kokkos::Array<std::int64_t, Rank>& indices,
                                std::index_sequence<Axis...> /*axes*/, Extra&... extra) {
    kernel(indices[Axis]..., extra...);
}

template <std::size_t Rank>
Kokkos::RangePolicy<ExecutionSpace> flat_policy(const IndexSpace<Rank>& space) {
    return {0, space.size()};
}

}  // namespace detail

/// Calls kernel(i, j, ...) for every index combination within the extents.
template <std::size_t Rank, typename Kernel>
void for_each(const char* label, const Extents<Rank>& extent, const Kernel& kernel) {
    const detail::IndexSpace<Rank> space(extent);
    Kokkos::parallel_for(
        label, detail::flat_policy(space), AMPED_KERNEL(std::int64_t flat) {
            detail::call(kernel, space.indices_of(flat), std::make_index_sequence<Rank>{});
        });
}

/// Sums the contributions of every index combination.
///
/// The kernel has the form kernel(i, j, ..., Value& sum) and adds to `sum`.
template <typename Value, std::size_t Rank, typename Kernel>
Value sum_over(const char* label, const Extents<Rank>& extent, const Kernel& kernel) {
    const detail::IndexSpace<Rank> space(extent);
    Value total{};
    Kokkos::parallel_reduce(
        label, detail::flat_policy(space),
        AMPED_KERNEL(std::int64_t flat, Value& sum) {
            detail::call(kernel, space.indices_of(flat), std::make_index_sequence<Rank>{}, sum);
        },
        total);
    return total;
}

/// Sums over the last index alone: result(i, j) = sum over l of what kernel(i, j, l, sum)
/// adds to `sum`.
template <typename Value, typename Kernel>
void sum_over_last(const char* label, const Extents<3>& extent,
                   const Kokkos::View<Value**, Kokkos::LayoutLeft, MemorySpace>& result,
                   const Kernel& kernel) {
    using Policy = Kokkos::TeamPolicy<ExecutionSpace>;
    const std::int64_t columns = extent[1];
    const std::int64_t terms = extent[2];
    Kokkos::parallel_for(
        label, Policy(static_cast<int>(extent[0] * columns), Kokkos::AUTO),
        AMPED_KERNEL(const typename Policy::member_type& team) {
            const std::int64_t i = team.league_rank() / columns;
            const std::int64_t j = team.league_rank() % columns;
            Value total{};
            Kokkos::parallel_reduce(
                Kokkos::TeamThreadRange(team, terms),
                [&](std::int64_t l, Value& sum) { kernel(i, j, l, sum); }, total);
            Kokkos::single(Kokkos::PerTeam(team), [&] { result(i, j) = total; });
        });
}

/// The largest contribution of any index combination.
///
/// The kernel has the form kernel(i, j, ..., Value& largest) and raises `largest`.
template <typename Value, std::size_t Rank, typename Kernel>
Value max_over(const char* label, const Extents<Rank>& extent, const Kernel& kernel) {
    const detail::IndexSpace<Rank> space(extent);
    Value largest{};
    Kokkos::parallel_reduce(
        label, detail::flat_policy(space),
        AMPED_KERNEL(std::int64_t flat, Value& current) {
            detail::call(kernel, space.indices_of(flat), std::make_index_sequence<Rank>{}, current);
        },
        Kokkos::Max<Value>(largest));
    return largest;
}

/// Sets every element of an array to `value`. The array must be contiguous: part of
/// a larger array, with gaps between its rows or columns, is refused.
template <typename ArrayType>
void fill(const char* label, const ArrayType& array,
          const std::type_identity_t<typename ArrayType::non_const_value_type>& value) {
    if (!array.span_is_contiguous()) {
        throw std::invalid_argument("fill: the array is not contiguous");
    }
    auto* const elements = array.data();
    for_each(label, extents(array.size()), AMPED_KERNEL(std::int64_t i) { elements[i] = value; });
}

/// A copy of a device array that can be read on the host. Allocates, so it is
/// for setup, output and tests, never for the SCF loop.
///
/// It is a separate array on every backend, also where the device is the host:
/// later changes to `array` do not show in the copy.
template <typename ArrayType>
auto host_copy(const ArrayType& array) {
    auto copy = Kokkos::create_mirror(Kokkos::HostSpace(), array);
    Kokkos::deep_copy(copy, array);
    return copy;
}

/// Fills a device array from host values listed with the last index running
/// fastest. For setup only: the transfer may allocate.
template <typename ArrayType>
void copy_from_host(const std::vector<typename ArrayType::non_const_value_type>& values,
                    const ArrayType& array) {
    static_assert(
        ArrayType::rank == 1 || std::same_as<typename ArrayType::array_layout, Kokkos::LayoutRight>,
        "copy_from_host needs an array whose last index runs fastest");
    if (values.size() != array.size()) {
        throw std::invalid_argument("copy_from_host: the number of values does not match");
    }
    using HostArray =
        Kokkos::View<typename ArrayType::const_data_type, typename ArrayType::array_layout,
                     Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;
    Kokkos::deep_copy(array, HostArray(values.data(), array.layout()));
}

}  // namespace amped
