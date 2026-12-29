// SPDX-License-Identifier: Apache-2.0
//
// Counts array allocations and array copies, to enforce the rule that the SCF
// loop performs neither.
//
// Counting uses the hooks Kokkos provides for profiling tools, so it sees every
// Kokkos::View allocation and every Kokkos::deep_copy, on the host and on the
// device. It does not see memory that a vendor library allocates internally.
#pragma once

namespace amped {

/// Counts while it is alive. Only one counter may exist at a time.
class AllocationCounter {
public:
    AllocationCounter();
    ~AllocationCounter();

    AllocationCounter(const AllocationCounter&) = delete;
    AllocationCounter& operator=(const AllocationCounter&) = delete;

    /// Arrays allocated since this counter was created.
    [[nodiscard]] long allocations() const;

    /// Array-to-array copies since this counter was created.
    [[nodiscard]] long deep_copies() const;
};

}  // namespace amped
