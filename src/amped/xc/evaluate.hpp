// SPDX-License-Identifier: Apache-2.0
//
// The entry point of the exchange-correlation module: the energy density and
// its derivatives at one point in space, for a functional chosen at run time.
#pragma once

#include "amped/xc/functionals.hpp"

#include <sstream>
#include <stdexcept>
#include <string>

namespace amped::xc {

enum class Functional {
    lda,  ///< uniform-gas exchange with PW92 correlation
    pbe,  ///< Perdew, Burke and Ernzerhof (1996)

    // The same two with the exact first parameter of PW92 in place of the
    // printed one (see pw92_a_exact in functionals.hpp). The printed value is
    // the default for now because it is what Quantum ESPRESSO uses, which
    // makes the two codes comparable digit by digit. The exact value is the
    // better number and is meant to become the default.
    lda_exact_pw92,
    pbe_exact_pw92,
};

/// Whether the functional depends on the gradient of the density.
AMPED_XC_FUNCTION bool uses_gradient(Functional functional) {
    return functional == Functional::pbe || functional == Functional::pbe_exact_pw92;
}

/// The first parameter of the PW92 correlation that the functional uses.
AMPED_XC_FUNCTION double pw92_a_of(Functional functional) {
    const bool exact =
        functional == Functional::lda_exact_pw92 || functional == Functional::pbe_exact_pw92;
    return exact ? pw92_a_exact : pw92_a_as_printed;
}

/// `text` with single spaces between its words and none around them.
inline std::string single_spaced(const std::string& text) {
    std::istringstream words(text);
    std::string result;
    for (std::string word; words >> word;) result += (result.empty() ? "" : " ") + word;
    return result;
}

/// The functional a pseudopotential file names, or one of this module's own
/// names for the variants with the exact PW92 parameter ("PBE-exact-PW92",
/// "LDA-exact-PW92"). Throws std::invalid_argument for a functional this module
/// does not have.
///
/// Files use the names of Quantum ESPRESSO. There, "LDA" means the correlation of Perdew
/// and Zunger (1981), not PW92, which is called "PW".
inline Functional functional_named(const std::string& name_in_file) {
    const std::string name = single_spaced(name_in_file);
    if (name == "PBE" || name == "SLA PW PBE PBE" || name == "SLA PW PBX PBC") {
        return Functional::pbe;
    }
    if (name == "PW" || name == "SLA PW NOGX NOGC") return Functional::lda;
    if (name == "LDA" || name == "PZ" || name == "SLA PZ NOGX NOGC") {
        throw std::invalid_argument("xc: '" + name +
                                    "' is the LDA of Perdew and Zunger, which is not available");
    }
    if (name == "PBE-exact-PW92") return Functional::pbe_exact_pw92;
    if (name == "LDA-exact-PW92") return Functional::lda_exact_pw92;
    throw std::invalid_argument("xc: unknown functional '" + name + "'");
}

/// The exchange-correlation energy density at one point, with what the
/// potential needs.
struct Point {
    double energy = 0;     ///< f: energy per volume, hartree / bohr^3
    double d_density = 0;  ///< df/dn at fixed sigma
    double d_sigma = 0;    ///< df/dsigma at fixed n; zero for the LDA
};

/// Densities below this count as empty space: everything is zero there. The
/// formulas divide by powers of the density and lose all accuracy below it.
inline constexpr double smallest_density = 1e-10;

/// Evaluates `functional` at density n (electrons per bohr^3) and
/// sigma = |grad n|^2. `sigma` is ignored by the LDA.
AMPED_XC_FUNCTION Point evaluate(Functional functional, double density, double sigma) {
    if (density < smallest_density) return {};
    const Dual n(density, 1, 0);
    const Dual s(sigma, 0, 1);
    const double a = pw92_a_of(functional);
    const Dual f = uses_gradient(functional) ? pbe(n, s, a) : lda(n, a);
    return {.energy = f.value, .d_density = f.d_density, .d_sigma = f.d_sigma};
}

}  // namespace amped::xc
