// SPDX-License-Identifier: Apache-2.0
//
// Times two ways of applying the inverse of a Cholesky factor R to a block of
// bands, the last step of orthonormalization (bands <- bands * R^{-1}):
//
//   solve:    a triangular solve over the whole block
//   product:  invert the small bands x bands factor, then one matrix product
//
// The product can also run with emulated double precision; the solve cannot.
#include "amped/device/linear_algebra.hpp"
#include "timing.hpp"

#include <array>
#include <cstdio>

using namespace amped;
using amped::benchmark::time_ms;

namespace {

/// An upper-triangular matrix close to the identity, so that applying its
/// inverse many times in a row neither overflows nor underflows.
template <Scalar S>
DenseMatrix<S> well_conditioned_factor(int bands) {
    DenseMatrix<S> factor("factor", bands, bands);
    auto host = Kokkos::create_mirror_view(factor);
    for (int j = 0; j < bands; ++j) {
        for (int i = 0; i < j; ++i) host(i, j) = S(RealOf<S>(1e-3) / RealOf<S>(1 + j - i));
        host(j, j) = S(1);
    }
    Kokkos::deep_copy(factor, host);
    return factor;
}

/// Device memory reserved for emulated products: more than the largest case
/// here was seen to need (benchmarks/emulation_memory_cuda.cpp).
constexpr std::size_t emulation_workspace_bytes = std::size_t(5) << 30;

template <RealScalar Real>
void run(int coefficients, int bands) {
    using S = Complex<Real>;
    const char* precision = std::same_as<Real, float> ? "single" : "double";

    BandBlock<S> block("bands", bands, coefficients);
    BandBlock<S> result("result", bands, coefficients);
    Kokkos::deep_copy(block, S(1, 0));
    const DenseMatrix<S> factor = well_conditioned_factor<S>(bands);
    LinearAlgebra linear_algebra(LinearAlgebraShape{
        .max_dimension = bands, .emulation_workspace_bytes = emulation_workspace_bytes});

    const double solve_ms = time_ms([&] { linear_algebra.solve_upper_triangular(factor, block); });

    // The inverse overwrites its input, so each repetition starts from a copy.
    DenseMatrix<S> inverse("inverse", bands, bands);
    const double invert_ms = time_ms([&] {
        Kokkos::deep_copy(inverse, factor);
        linear_algebra.invert_upper_triangular(inverse);
    });

    const double native_ms =
        time_ms([&] { linear_algebra.rotate(block, inverse, result, ProductPrecision::native); });
    const double emulated_ms =
        time_ms([&] { linear_algebra.rotate(block, inverse, result, ProductPrecision::emulated); });

    std::printf(
        "%7d coefficients x %4d bands  %s  solve %8.3f ms  invert %6.3f ms  product %8.3f ms  "
        "emulated product %8.3f ms\n",
        coefficients, bands, precision, solve_ms, invert_ms, native_ms, emulated_ms);
}

}  // namespace

int main(int argc, char* argv[]) {
    Kokkos::ScopeGuard kokkos(argc, argv);
    std::printf("execution space: %s\n", ExecutionSpace::name());

    struct Case {
        int coefficients;
        int bands;
    };
    // Silicon supercells of 64, 256 and 512 atoms at a cutoff of 25 Ry.
    const std::array<Case, 3> cases = {{
        {.coefficients = 17845, .bands = 128},
        {.coefficients = 71380, .bands = 512},
        {.coefficients = 142760, .bands = 1024},
    }};
    for (const Case& c : cases) {
        run<float>(c.coefficients, c.bands);
        run<double>(c.coefficients, c.bands);
    }
    return 0;
}
