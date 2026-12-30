// SPDX-License-Identifier: Apache-2.0
//
// Finds how much device memory cuBLAS takes for a matrix product in emulated
// double precision, and whether a workspace handed to cuBLAS covers that need.
//
// The product is the rotation of a block of bands. While it runs, a second
// thread watches the free device memory, which gives the most that cuBLAS
// allocated on its own. The product is run without a workspace and then with
// workspaces of growing size: once the workspace is large enough, cuBLAS
// should allocate nothing.
//
// NVIDIA GPUs only.
#include "amped/device/types.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

using namespace amped;

namespace {

constexpr double megabyte = 1024.0 * 1024.0;
constexpr int repetitions = 5;

double free_megabytes() {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    cudaMemGetInfo(&free_bytes, &total_bytes);
    return static_cast<double>(free_bytes) / megabyte;
}

/// Records the lowest free device memory seen between construction and stop().
class MemoryWatch {
public:
    MemoryWatch() : start_(free_megabytes()), lowest_(start_), thread_([this] { watch(); }) {}

    /// The most extra memory that was in use at any moment, in megabytes.
    double stop() {
        running_ = false;
        thread_.join();
        return start_ - lowest_;
    }

private:
    void watch() {
        while (running_) {
            lowest_ = std::min(lowest_, free_megabytes());
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    }

    double start_;
    double lowest_;
    std::atomic<bool> running_{true};
    std::thread thread_;
};

struct Product {
    cublasHandle_t blas = nullptr;
    BandBlock<Complex<double>> bands;
    BandBlock<Complex<double>> rotated;
    DenseMatrix<Complex<double>> rotation;

    Product(int coefficients, int band_count)
        : bands("bands", band_count, coefficients),
          rotated("rotated", band_count, coefficients),
          rotation("rotation", band_count, band_count) {
        cublasCreate(&blas);
        cublasSetStream(blas, ExecutionSpace().cuda_stream());
        Kokkos::deep_copy(bands, Complex<double>(1, 0));
        Kokkos::deep_copy(rotation, Complex<double>(1e-3, 0));
    }
    ~Product() { cublasDestroy(blas); }
    Product(const Product&) = delete;
    Product& operator=(const Product&) = delete;

    cublasStatus_t run(cublasComputeType_t compute_type) const {
        const Complex<double> one(1);
        const Complex<double> zero(0);
        const int coefficients = static_cast<int>(bands.extent(1));
        const int band_count = static_cast<int>(bands.extent(0));
        const cublasStatus_t status = cublasGemmEx(
            blas, CUBLAS_OP_N, CUBLAS_OP_N, coefficients, band_count, band_count, &one,
            bands.data(), CUDA_C_64F, coefficients, rotation.data(), CUDA_C_64F, band_count, &zero,
            rotated.data(), CUDA_C_64F, coefficients, compute_type, CUBLAS_GEMM_DEFAULT);
        Kokkos::fence();
        return status;
    }

    /// Times the product and reports the memory cuBLAS allocated during it.
    void report(const char* label, cublasComputeType_t compute_type) const {
        cublasStatus_t status = run(compute_type);
        MemoryWatch watch;
        Kokkos::Timer timer;
        for (int r = 0; r < repetitions && status == CUBLAS_STATUS_SUCCESS; ++r) {
            status = run(compute_type);
        }
        const double ms = 1000.0 * timer.seconds() / repetitions;
        std::printf("  %-28s status %2d  %9.2f ms  cuBLAS allocated up to %7.0f MB\n", label,
                    static_cast<int>(status), ms, watch.stop());
    }
};

void run(int coefficients, int band_count) {
    const Product product(coefficients, band_count);
    const double block_megabytes =
        static_cast<double>(product.bands.size() * sizeof(Complex<double>)) / megabyte;
    std::printf("%d coefficients x %d bands, one block is %.0f MB, %.0f MB free\n", coefficients,
                band_count, block_megabytes, free_megabytes());

    product.report("native", CUBLAS_COMPUTE_64F);
    product.report("emulated, no workspace", CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT);

    for (const double megabytes :
         std::array{256.0, 1024.0, 2048.0, 3072.0, 3600.0, 3900.0, 4200.0}) {
        const Kokkos::View<std::byte*, MemorySpace> workspace(
            Kokkos::view_alloc(Kokkos::WithoutInitializing, "workspace"),
            static_cast<std::size_t>(megabytes * megabyte));
        cublasSetWorkspace(product.blas, workspace.data(), workspace.size());
        char label[64];
        std::snprintf(label, sizeof(label), "emulated, %4.0f MB workspace", megabytes);
        product.report(label, CUBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT);
        cublasSetWorkspace(product.blas, nullptr, 0);
    }
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    run(35690, 256);
    run(71380, 512);
    run(107070, 768);
    run(142760, 1024);
    return 0;
}
