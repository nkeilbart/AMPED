// SPDX-License-Identifier: Apache-2.0
#include "amped/device/allocation_counter.hpp"

#include "amped/device/parallel.hpp"

#include <Kokkos_Core.hpp>

#include <atomic>
#include <cstdint>
#include <stdexcept>

namespace amped {

namespace {

std::atomic<long> allocation_count{0};
std::atomic<long> deep_copy_count{0};
std::atomic<bool> counter_exists{false};

/// What was called before the counter, for example by a profiling tool.
Kokkos::Tools::Experimental::EventSet previous_callbacks;

// Kokkos calls these with details of each event. Only the count is needed.
void on_allocation(Kokkos::Tools::SpaceHandle /*space*/, const char* /*label*/,
                   const void* /*address*/, std::uint64_t bytes) {
    // Kokkos asks for zero bytes of scratch whenever a team loop needs none.
    if (bytes > 0) ++allocation_count;
}

void on_deep_copy(Kokkos::Tools::SpaceHandle /*to_space*/, const char* /*to_label*/,
                  const void* /*to_address*/, Kokkos::Tools::SpaceHandle /*from_space*/,
                  const char* /*from_label*/, const void* /*from_address*/,
                  std::uint64_t /*bytes*/) {
    ++deep_copy_count;
}

/// Kokkos allocates scratch memory of its own once per program, at the first reduction.
/// This is that reduction, so that a count does not depend on what ran before.
void reduce_once() {
    sum_over<double>("first_reduction", extents(1), AMPED_KERNEL(int, double& sum) { sum += 1; });
}

}  // namespace

AllocationCounter::AllocationCounter() {
    reduce_once();
    if (counter_exists.exchange(true)) {
        throw std::logic_error("AllocationCounter: another counter is already active");
    }
    allocation_count = 0;
    deep_copy_count = 0;
    previous_callbacks = Kokkos::Tools::Experimental::get_callbacks();
    Kokkos::Tools::Experimental::set_allocate_data_callback(on_allocation);
    Kokkos::Tools::Experimental::set_begin_deep_copy_callback(on_deep_copy);
}

AllocationCounter::~AllocationCounter() {
    Kokkos::Tools::Experimental::set_callbacks(previous_callbacks);
    counter_exists = false;
}

long AllocationCounter::allocations() const {
    return allocation_count;
}

long AllocationCounter::deep_copies() const {
    return deep_copy_count;
}

}  // namespace amped
