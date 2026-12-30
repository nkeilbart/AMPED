// SPDX-License-Identifier: Apache-2.0
//
// What cuBLAS allocates for emulated products. NVIDIA GPUs only.
#include "amped/device/linear_algebra.hpp"

#include <catch2/catch_test_macros.hpp>

#include <cuda_runtime.h>

#include <utility>

namespace amped::linear_algebra_cuda_test {

namespace {

/// Device memory that the default memory pool, from which cuBLAS allocates, has held at
/// most since the last call.
class PoolWatch {
public:
    PoolWatch() {
        int device = 0;
        cudaGetDevice(&device);
        cudaDeviceGetDefaultMemPool(&pool_, device);
        restart();
    }

    unsigned long long most_used() {
        unsigned long long bytes = 0;
        cudaMemPoolGetAttribute(pool_, cudaMemPoolAttrUsedMemHigh, &bytes);
        restart();
        return bytes;
    }

private:
    void restart() {
        unsigned long long zero = 0;
        cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrUsedMemHigh, &zero);
    }

    cudaMemPool_t pool_ = nullptr;
};

}  // namespace

TEST_CASE("emulated products fit into the memory reserved for them", "[device][linear_algebra]") {
    using S = Complex<double>;
    const int coefficients = 5000;
    PoolWatch pool;
    for (const auto& [left, right] :
         {std::pair{144, 144}, {600, 100}, {100, 600}, {600, 600}, {1100, 700}}) {
        CAPTURE(left, right);
        const BandBlock<S> a("a", left, coefficients);
        const BandBlock<S> b("b", right, coefficients);
        const DenseMatrix<S> small("small", left, right);
        const LinearAlgebraShape shape{.emulation_workspace_bytes =
                                           emulation_workspace_for(left, right)};
        LinearAlgebra linear_algebra(shape);
        linear_algebra.overlap<S>(a, b, small, ProductPrecision::emulated);
        linear_algebra.rotate<S>(a, small, b, ProductPrecision::emulated);
        Kokkos::fence();
        REQUIRE(pool.most_used() == 0);
    }
}

TEST_CASE("a product that does not fit the reserved memory is native", "[device][linear_algebra]") {
    using S = Complex<double>;
    const BandBlock<S> a("a", 200, 5000);
    const DenseMatrix<S> overlap("overlap", 200, 200);
    LinearAlgebra linear_algebra(LinearAlgebraShape{.emulation_workspace_bytes = 1 << 20});
    PoolWatch pool;
    linear_algebra.overlap<S>(a, a, overlap, ProductPrecision::emulated);
    Kokkos::fence();
    REQUIRE(pool.most_used() == 0);
}

}  // namespace amped::linear_algebra_cuda_test
