// SPDX-License-Identifier: Apache-2.0
//
// Exchange-correlation functionals for a density without spin polarization.
//
// Each function returns the exchange or correlation energy per unit volume, in
// hartree per bohr^3, as a function of the density n (electrons per bohr^3)
// and, for gradient-corrected functionals, of sigma = |grad n|^2. They are
// written with Dual numbers (dual.hpp), so the derivatives come with the value.
//
// Sources:
//   Exchange of the uniform electron gas: P. A. M. Dirac, Proc. Cambridge
//     Philos. Soc. 26, 376 (1930).
//   PW92 correlation of the uniform gas: J. P. Perdew and Y. Wang, Phys. Rev.
//     B 45, 13244 (1992).
//   PBE: J. P. Perdew, K. Burke and M. Ernzerhof, Phys. Rev. Lett. 77, 3865
//     (1996).
#pragma once

#include "amped/xc/dual.hpp"

#include <numbers>

namespace amped::xc {

/// The radius of the sphere that holds one electron: (4 pi / 3) rs^3 n = 1.
AMPED_XC_FUNCTION Dual wigner_seitz_radius(const Dual& n) {
    return cbrt(3 / (4 * std::numbers::pi * n));
}

/// The Fermi wave vector of a uniform gas of density n: kF^3 = 3 pi^2 n.
AMPED_XC_FUNCTION Dual fermi_wave_vector(const Dual& n) {
    return cbrt(3 * std::numbers::pi * std::numbers::pi * n);
}

/// Exchange energy of the uniform gas per volume: -(3 / 4 pi) kF n.
AMPED_XC_FUNCTION Dual uniform_exchange(const Dual& n) {
    return -3 / (4 * std::numbers::pi) * fermi_wave_vector(n) * n;
}

/// The first parameter of the PW92 correlation, in two versions.
///
/// Perdew and Wang (1992) print it in table I as 0.031091. That is a rounding
/// of (1 - ln 2) / pi^2 = 0.0310906908..., the value that makes the
/// high-density limit of the correlation energy exact. Codes differ in which
/// they use: Quantum ESPRESSO the printed value, others the more exact one
/// (the "modified" PW92). The choice moves the energy of silicon by 0.8
/// micro-rydberg per atom, so it matters only when comparing codes digit by
/// digit.
inline constexpr double pw92_a_as_printed = 0.031091;
inline constexpr double pw92_a_exact =
    (1 - std::numbers::ln2) / (std::numbers::pi * std::numbers::pi);

/// Correlation energy of the uniform gas per electron, as a function of rs:
/// Perdew and Wang (1992), equation 10 with the parameters of table I for the
/// unpolarized gas. `a` is the first parameter (see above).
AMPED_XC_FUNCTION Dual pw92_correlation_per_electron(const Dual& rs, double a = pw92_a_as_printed) {
    const double alpha1 = 0.21370;
    const double beta1 = 7.5957;
    const double beta2 = 3.5876;
    const double beta3 = 1.6382;
    const double beta4 = 0.49294;
    const Dual root = sqrt(rs);
    const Dual denominator =
        2 * a * (beta1 * root + beta2 * rs + beta3 * rs * root + beta4 * rs * rs);
    return -2 * a * (1 + alpha1 * rs) * log1p(1 / denominator);
}

/// Local density approximation: exchange and PW92 correlation of the uniform gas.
AMPED_XC_FUNCTION Dual lda(const Dual& n, double pw92_a = pw92_a_as_printed) {
    return uniform_exchange(n) + n * pw92_correlation_per_electron(wigner_seitz_radius(n), pw92_a);
}

/// PBE exchange: the uniform-gas exchange times the enhancement factor
///     F(s) = 1 + kappa - kappa / (1 + mu s^2 / kappa),
/// with the reduced gradient s = |grad n| / (2 kF n) (PBE equation 14).
AMPED_XC_FUNCTION Dual pbe_exchange(const Dual& n, const Dual& sigma) {
    const double kappa = 0.804;
    const double mu = 0.2195149727645171;
    const Dual kf = fermi_wave_vector(n);
    const Dual s_squared = sigma / (4 * kf * kf * n * n);
    const Dual enhancement = 1 + kappa - kappa / (1 + mu * s_squared / kappa);
    return uniform_exchange(n) * enhancement;
}

/// PBE correlation: n (e_c + H), where e_c is the PW92 correlation energy per
/// electron and H the gradient correction (PBE equations 7 and 8),
///     H = gamma log(1 + (beta / gamma) t^2 (1 + A t^2) / (1 + A t^2 + A^2 t^4)),
///     A = (beta / gamma) / (exp(-e_c / gamma) - 1),
/// with the reduced gradient t = |grad n| / (2 ks n) and the screening wave
/// vector ks = sqrt(4 kF / pi).
AMPED_XC_FUNCTION Dual pbe_correlation(const Dual& n, const Dual& sigma,
                                       double pw92_a = pw92_a_as_printed) {
    const double beta = 0.06672455060314922;
    const double gamma = (1 - std::numbers::ln2) / (std::numbers::pi * std::numbers::pi);
    const Dual uniform = pw92_correlation_per_electron(wigner_seitz_radius(n), pw92_a);
    const Dual ks_squared = 4 * fermi_wave_vector(n) / std::numbers::pi;
    const Dual t_squared = sigma / (4 * ks_squared * n * n);

    const Dual a = (beta / gamma) / expm1(-uniform / gamma);
    const Dual at2 = a * t_squared;
    const Dual h = gamma * log1p((beta / gamma) * t_squared * (1 + at2) / (1 + at2 + at2 * at2));
    return n * (uniform + h);
}

/// PBE exchange and correlation.
AMPED_XC_FUNCTION Dual pbe(const Dual& n, const Dual& sigma, double pw92_a = pw92_a_as_printed) {
    return pbe_exchange(n, sigma) + pbe_correlation(n, sigma, pw92_a);
}

}  // namespace amped::xc
