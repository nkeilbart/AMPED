// SPDX-License-Identifier: Apache-2.0
//
// Times Chebyshev-filtered subspace iteration for 64 atoms of silicon with 128
// bands (the system is described in silicon.hpp), starting from noise.
//
// Printed for each precision: the time and the residual of every iteration,
// then the time of the steps of one iteration on their own.
//
// The potential is the local pseudopotential alone, without the Hartree and
// exchange-correlation potentials of a density. The cost of an iteration does
// not depend on that; the eigenvalues do, so they are not those of silicon.
#include "amped/eigensolver/chebyshev_solver.hpp"
#include "silicon.hpp"

#include <concepts>
#include <cstdio>

using namespace amped;
using amped::benchmark::Silicon;

namespace {

constexpr int band_count = 128;
constexpr int fft_bands = 16;
constexpr int iterations = 8;

/// Wall time of one call of `operation`, in milliseconds.
template <typename Operation>
double once_ms(const Operation& operation) {
    Kokkos::fence();
    const Kokkos::Timer timer;
    operation();
    Kokkos::fence();
    return 1000.0 * timer.seconds();
}

template <RealScalar Real>
void run(const Silicon& system) {
    using S = Complex<Real>;
    const char* name = std::same_as<Real, float> ? "single" : "double";
    WorkspaceShape shape;
    shape.bands = band_count;
    shape.coefficients = system.basis.size();
    shape.grid = system.basis.grid();
    shape.fft_bands = fft_bands;
    shape.projectors = system.projectors.count();
    Workspace<Real> workspace(shape);
    constexpr bool in_double = std::same_as<Real, double>;
    constexpr auto products = ProductPrecision::emulated;
    LinearAlgebra linear_algebra(LinearAlgebraShape{
        .max_dimension = band_count,
        .emulation_workspace_bytes =
            in_double ? emulation_workspace_for(system.projectors.count(), band_count) : 0});
    const Hamiltonian<Real> hamiltonian(system.basis, system.projectors, system.potential,
                                        workspace, linear_algebra, products);
    const ChebyshevOptions options;
    ChebyshevSolver<Real> solver(hamiltonian, workspace, linear_algebra, options, products);

    CoefficientBlock<S> psi("psi", 1, band_count, system.basis.size());
    VectorBatch<Real> eigenvalues("eigenvalues", band_count, 1);
    fill_with_noise(psi);

    double residual = 0;
    double ms = once_ms([&] { residual = solver.prepare(psi, eigenvalues); });
    std::printf("%s  prepare      %8.1f ms   residual %9.2e Ha\n", name, ms, residual);
    solver.refresh_upper_bound();  // the first call also loads kernels and libraries
    ms = once_ms([&] { solver.refresh_upper_bound(); });
    std::printf("%s  upper bound  %8.1f ms   %.2f Ha\n", name, ms, solver.upper_bound());
    for (int iteration = 1; iteration <= iterations; ++iteration) {
        ms = once_ms([&] { residual = solver.iterate(psi, eigenvalues); });
        std::printf("%s  iteration %d  %8.1f ms   residual %9.2e Ha\n", name, iteration, ms,
                    residual);
    }

    // The steps of one more iteration, one at a time.
    const auto lowest = host_copy(eigenvalues);
    const FilterInterval interval{.damped_from = lowest(band_count - 1, 0),
                                  .damped_to = solver.upper_bound(),
                                  .lowest = lowest(0, 0)};
    const double filter_ms =
        once_ms([&] { chebyshev_filter(hamiltonian, interval, options.degree, workspace, psi); });
    const double orthonormalize_ms = once_ms([&] {
        orthonormalize(linear_algebra, workspace,
                       in_double ? OrthonormalizeBy::product : OrthonormalizeBy::triangular_solve,
                       products, psi);
    });
    const double rayleigh_ritz_ms = once_ms(
        [&] { rayleigh_ritz(hamiltonian, linear_algebra, workspace, products, psi, eigenvalues); });
    std::printf(
        "%s  filter of degree %d %8.1f ms   orthonormalize %6.1f ms   Rayleigh-Ritz "
        "%6.1f ms\n\n",
        name, options.degree, filter_ms, orthonormalize_ms, rayleigh_ritz_ms);
}

}  // namespace

int main(int argc, char* argv[]) {
    const Kokkos::ScopeGuard kokkos(argc, argv);
    const auto file = amped::benchmark::silicon_pseudopotential_file();
    if (!file) return 1;
    const Silicon system(*file);
    std::printf(
        "execution space: %s, %d atoms, %d plane waves, %d projectors, %d bands, "
        "%d bands on the grid at once\n",
        ExecutionSpace::name(), system.atoms.count(), system.basis.size(),
        system.projectors.count(), band_count, fft_bands);
    run<float>(system);
    run<double>(system);
    return 0;
}
