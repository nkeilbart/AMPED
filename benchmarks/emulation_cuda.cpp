// SPDX-License-Identifier: Apache-2.0
//
// Matrix products in emulated double precision against native ones: how large a product
// must be to gain, and how much device memory cuBLAS takes for it.
//
// The products are overlaps <left|right> of two blocks of bands, with the settings that
// LinearAlgebra uses: 55 bits, always emulated. They are done with all coefficients in one
// call and in pieces. cuBLAS gets no workspace here, so that it takes what it needs from its
// memory pool, where it can be read off. LinearAlgebra's choices of when to emulate and how
// large a piece to take are based on these numbers.
//
// NVIDIA GPUs only.
#include "amped/device/parallel.hpp"
#include "timing.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <stdexcept>

using namespace amped;

namespace {

using S = Complex<double>;

void require(bool success, const char* what) {
    if (!success) throw std::runtime_error(what);
}

cublasHandle_t open_cublas() {
    cublasHandle_t blas = nullptr;
    const bool success =
        cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS &&
        cublasSetStream(blas, ExecutionSpace().cuda_stream()) == CUBLAS_STATUS_SUCCESS &&
        cublasSetEmulationStrategy(blas, CUBLAS_EMULATION_STRATEGY_EAGER) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasSetFixedPointEmulationMantissaControl(blas, CUDA_EMULATION_MANTISSA_CONTROL_FIXED) ==
            CUBLAS_STATUS_SUCCESS &&
        cublasSetFixedPointEmulationMaxMantissaBitCount(blas, 55) == CUBLAS_STATUS_SUCCESS;
    require(success, "setting up cuBLAS failed");
    return blas;
}

BandBlock<S> sample_bands(int bands, int coefficients) {
    const BandBlock<S> block("bands", bands, coefficients);
    for_each(
        "sample_bands", extents(bands, coefficients), AMPED_KERNEL(int band, int g) {
            const double phase = 0.37 * (band + 1) * (g % 1009);
            block(band, g) = S(Kokkos::cos(phase), Kokkos::sin(phase)) / (1.0 + 0.001 * g);
        });
    return block;
}

/// overlap = <left|right>, `piece` coefficients at a time.
void overlap_in_pieces(cublasHandle_t blas, const BandBlock<S>& left, const BandBlock<S>& right,
                       const DenseMatrix<S>& overlap, int piece, cublasComputeType_t type) {
    const int coefficients = static_cast<int>(left.extent(1));
    const int rows = static_cast<int>(left.extent(0));
    const int columns = static_cast<int>(right.extent(0));
    const S one(1);
    for (int first = 0; first < coefficients; first += piece) {
        const S kept(first > 0 ? 1 : 0);
        const cublasStatus_t status = cublasGemmEx(
            blas, CUBLAS_OP_C, CUBLAS_OP_N, rows, columns, std::min(piece, coefficients - first),
            &one, left.data() + first, CUDA_C_64F, coefficients, right.data() + first, CUDA_C_64F,
            coefficients, &kept, overlap.data(), CUDA_C_64F, rows, type, CUBLAS_GEMM_DEFAULT);
        require(status == CUBLAS_STATUS_SUCCESS, "a product failed");
    }
}

void run(cublasHandle_t blas, cudaMemPool_t pool, int rows, int columns, int coefficients) {
    const BandBlock<S> left = sample_bands(rows, coefficients);
    const BandBlock<S> right = sample_bands(columns, coefficients);
    const DenseMatrix<S> overlap("overlap", rows, columns);
    const auto time = [&](int piece, cublasComputeType_t type) {
        return benchmark::time_ms(
            [&] { overlap_in_pieces(blas, left, right, overlap, piece, type); });
    };
    std::printf("%4d x %4d, %6d coefficients   native %8.3f ms\n", rows, columns, coefficients,
                time(coefficients, CUBLAS_COMPUTE_64F));

    for (const int piece : {coefficients, 8192, 4096, 2048}) {
        if (piece > coefficients) continue;
        cudaMemPoolTrimTo(pool, 0);
        unsigned long long bytes = 0;
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &bytes);
        const double ms = time(piece, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT);
        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh, &bytes);
        std::printf("    emulated, %6d at a time   %8.3f ms   %5.0f MB\n", piece, ms,
                    static_cast<double>(bytes) / (1024.0 * 1024.0));
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    const Kokkos::ScopeGuard kokkos(argc, argv);
    int device = 0;
    cudaMemPool_t pool = nullptr;
    require(cudaGetDevice(&device) == cudaSuccess &&
                cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess,
            "no memory pool");
    cublasHandle_t blas = open_cublas();

    constexpr std::array<std::array<int, 3>, 9> products = {{{16, 16, 1000},
                                                             {32, 32, 4000},
                                                             {64, 64, 4000},
                                                             {512, 16, 17845},
                                                             {144, 144, 17845},
                                                             {512, 144, 17845},
                                                             {512, 512, 60000},
                                                             {1024, 512, 60000},
                                                             {2048, 512, 60000}}};
    for (const auto& [rows, columns, coefficients] : products) {
        run(blas, pool, rows, columns, coefficients);
    }
    cublasDestroy(blas);
    return 0;
}
