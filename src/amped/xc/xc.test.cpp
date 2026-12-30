// SPDX-License-Identifier: Apache-2.0
#include "amped/potential/device_xc.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <numbers>
#include <utility>
#include <vector>

namespace amped::xc_test {

using Catch::Approx;
using xc::Dual;

namespace {

/// The density with Wigner-Seitz radius rs.
double density_for(double rs) {
    return 3 / (4 * std::numbers::pi * rs * rs * rs);
}

Dual density(double n) {
    return {n, 1, 0};
}

Dual sigma(double s) {
    return {s, 0, 1};
}

}  // namespace

TEST_CASE("dual numbers carry the derivatives of an expression", "[xc]") {
    // f(n, sigma) = sqrt(n) * log(1 + sigma / n) - cbrt(n * sigma) + expm1(-n) / sigma
    const auto f = [](double n, double s) {
        return std::sqrt(n) * std::log1p(s / n) - std::cbrt(n * s) + std::expm1(-n) / s;
    };
    const double n = 0.7;
    const double s = 0.3;
    const Dual dn = density(n);
    const Dual ds = sigma(s);
    const Dual result = sqrt(dn) * log1p(ds / dn) - cbrt(dn * ds) + expm1(-dn) / ds;

    const double step = 1e-6;
    REQUIRE(result.value == Approx(f(n, s)).epsilon(1e-14));
    REQUIRE(result.d_density ==
            Approx((f(n + step, s) - f(n - step, s)) / (2 * step)).epsilon(1e-8));
    REQUIRE(result.d_sigma == Approx((f(n, s + step) - f(n, s - step)) / (2 * step)).epsilon(1e-8));
}

TEST_CASE("exchange of the uniform gas is -(3/4) (3/pi)^(1/3) n^(4/3)", "[xc]") {
    for (const double n : {0.01, 1.0, 3.5}) {
        const Dual exchange = xc::uniform_exchange(density(n));
        const double expected = -0.75 * std::cbrt(3 / std::numbers::pi) * std::pow(n, 4.0 / 3);
        REQUIRE(exchange.value == Approx(expected).epsilon(1e-13));
        // The exchange potential is 4/3 of the energy per electron.
        REQUIRE(exchange.d_density == Approx(4 * expected / (3 * n)).epsilon(1e-13));
    }
}

TEST_CASE("PW92 correlation reproduces the published energies", "[xc]") {
    // Correlation energy per electron of the unpolarized gas in hartree at
    // rs = 1, 2 and 5, as the parametrization of Perdew and Wang (1992) is
    // commonly tabulated, to four decimals.
    const double tolerance = 1e-4;
    REQUIRE(std::abs(xc::pw92_correlation_per_electron(1.0).value + 0.0598) < tolerance);
    REQUIRE(std::abs(xc::pw92_correlation_per_electron(2.0).value + 0.0448) < tolerance);
    REQUIRE(std::abs(xc::pw92_correlation_per_electron(5.0).value + 0.0282) < tolerance);
}

TEST_CASE("the functionals agree with Quantum ESPRESSO", "[xc][validation]") {
    // Computed with the routines xc and xc_gcx of version 7.6, in hartree and bohr. The
    // reduced gradients s^2 are 1, 4, 0.25, 1, 0.5 and 2.
    struct Reference {
        double density;
        double sigma;
        xc::Point lda;
        xc::Point pbe;
    };
    const std::vector<Reference> references = {
        {.density = 0.0001,
         .sigma = 8.247848038455759e-10,
         .lda = {.energy = -4.959709060924124e-06, .d_density = -0.0645047239230809, .d_sigma = 0},
         .pbe = {.energy = -4.934902470548128e-06,
                 .d_density = -0.06448777931999994,
                 .d_sigma = 3.712111476078803}},
        {.density = 0.001,
         .sigma = 1.5313246942878913e-06,
         .lda = {.energy = -9.879197777605856e-05, .d_density = -0.12828790027837844, .d_sigma = 0},
         .pbe = {.energy = -0.00010809477518045764,
                 .d_density = -0.11592601628532836,
                 .d_sigma = -6.693244789940713}},
        {.density = 0.01,
         .sigma = 4.442362466286834e-05,
         .lda = {.energy = -0.001968153659812815, .d_density = -0.2560329456429933, .d_sigma = 0},
         .pbe = {.energy = -0.001973788226311822,
                 .d_density = -0.2542505116932537,
                 .d_sigma = -0.2387592516308059}},
        {.density = 0.03,
         .sigma = 0.0033265749660904703,
         .lda = {.energy = -0.008228479040932319, .d_density = -0.3575143732501891, .d_sigma = 0},
         .pbe = {.energy = -0.008604080186700728,
                 .d_density = -0.33115467242166097,
                 .d_sigma = -0.15645293304977542}},
        {.density = 0.3,
         .sigma = 0.772029714931378,
         .lda = {.energy = -0.16678679195078164, .d_density = -0.7285421415961784, .d_sigma = 0},
         .pbe = {.energy = -0.17203948501419827,
                 .d_density = -0.6898406817793354,
                 .d_sigma = -0.00958347676442748}},
        {.density = 3.0,
         .sigma = 1433.377913123055,
         .lda = {.energy = -3.4370210886750234, .d_density = -1.5093780250530253, .d_sigma = 0},
         .pbe = {.energy = -4.129708110067633,
                 .d_density = -1.3417282788699434,
                 .d_sigma = -0.00038503554028644133}},
    };
    const auto require_equal = [](const xc::Point& actual, const xc::Point& expected) {
        REQUIRE(actual.energy == Approx(expected.energy).epsilon(1e-12));
        REQUIRE(actual.d_density == Approx(expected.d_density).epsilon(1e-12));
        REQUIRE(actual.d_sigma == Approx(expected.d_sigma).epsilon(1e-10));
    };
    for (const Reference& r : references) {
        CAPTURE(r.density);
        require_equal(xc::evaluate(xc::Functional::lda, r.density, r.sigma), r.lda);
        require_equal(xc::evaluate(xc::Functional::pbe, r.density, r.sigma), r.pbe);
    }
}

TEST_CASE("PBE reduces to the LDA for a uniform density", "[xc]") {
    for (const double rs : {0.5, 2.0, 6.0}) {
        const double n = density_for(rs);
        const xc::Point pbe = xc::evaluate(xc::Functional::pbe, n, 0);
        const xc::Point lda = xc::evaluate(xc::Functional::lda, n, 0);
        REQUIRE(pbe.energy == Approx(lda.energy).epsilon(1e-13));
        REQUIRE(pbe.d_density == Approx(lda.d_density).epsilon(1e-13));
        REQUIRE(lda.d_sigma == 0);
    }
}

TEST_CASE("PBE has the limits its construction demands", "[xc]") {
    const double n = density_for(2.0);
    const double kf = std::cbrt(3 * std::numbers::pi * std::numbers::pi * n);
    const double uniform = xc::uniform_exchange(n).value;

    // Small gradients: F(s) = 1 + mu s^2.
    const double s = 0.01;
    const double small_sigma = std::pow(2 * kf * n * s, 2);
    const double enhancement = xc::pbe_exchange(n, small_sigma).value / uniform;
    REQUIRE(enhancement == Approx(1 + 0.2195149727645171 * s * s).epsilon(1e-9));

    // Large gradients: F approaches 1 + kappa, the Lieb-Oxford bound, and the
    // gradient correction cancels the correlation energy altogether.
    const double large_sigma = 1e12;
    REQUIRE(xc::pbe_exchange(n, large_sigma).value / uniform == Approx(1.804).epsilon(1e-6));
    const double lda_correlation =
        n * xc::pw92_correlation_per_electron(xc::wigner_seitz_radius(n)).value;
    REQUIRE(std::abs(xc::pbe_correlation(n, large_sigma).value) < 1e-6 * std::abs(lda_correlation));
}

TEST_CASE("the derivatives agree with finite differences of the energy", "[xc]") {
    for (const auto functional : {xc::Functional::lda, xc::Functional::pbe}) {
        for (const double rs : {0.8, 2.0, 5.0}) {
            // The reduced gradient s = |grad n| / (2 kF n) sets the scale of sigma.
            for (const double s_squared : {0.0, 0.1, 2.0}) {
                const double n = density_for(rs);
                const double kf = std::cbrt(3 * std::numbers::pi * std::numbers::pi * n);
                const double sigma_at_s_of_one = 4 * kf * kf * n * n;
                const double s = s_squared * sigma_at_s_of_one;
                const double dn = 1e-5 * n;
                const double ds = 1e-5 * sigma_at_s_of_one;
                const auto energy = [&](double density, double sigma) {
                    return xc::evaluate(functional, density, sigma).energy;
                };
                const xc::Point point = xc::evaluate(functional, n, s);
                CAPTURE(rs, s_squared);
                REQUIRE(point.d_density ==
                        Approx((energy(n + dn, s) - energy(n - dn, s)) / (2 * dn)).epsilon(1e-7));
                if (xc::uses_gradient(functional)) {
                    const double difference = (energy(n, s + ds) - energy(n, s - ds)) / (2 * ds);
                    // At small gradients the exchange and correlation parts nearly
                    // cancel, as PBE is built to do, so the derivative can be tiny:
                    // hence the absolute margin.
                    REQUIRE(point.d_sigma ==
                            Approx(difference)
                                .epsilon(1e-6)
                                .margin(1e-8 * std::abs(point.energy) / sigma_at_s_of_one));
                }
            }
        }
    }
}

TEST_CASE("empty space contributes nothing", "[xc]") {
    const xc::Point point = xc::evaluate(xc::Functional::pbe, 1e-12, 1e-3);
    REQUIRE(point.energy == 0);
    REQUIRE(point.d_density == 0);
    REQUIRE(point.d_sigma == 0);
    REQUIRE(xc::evaluate(xc::Functional::lda, -0.1, 0).energy == 0);
}

TEST_CASE("functionals are found by the names pseudopotential files use", "[xc]") {
    REQUIRE(xc::functional_named("PBE") == xc::Functional::pbe);
    REQUIRE(xc::functional_named("SLA PW PBX PBC") == xc::Functional::pbe);
    REQUIRE(xc::functional_named(" SLA  PW   PBE  PBE") == xc::Functional::pbe);
    REQUIRE(xc::functional_named("PW") == xc::Functional::lda);
    REQUIRE(xc::functional_named("SLA  PW   NOGX NOGC") == xc::Functional::lda);
    REQUIRE_THROWS_AS(xc::functional_named("B3LYP"), std::invalid_argument);
    // The LDA of Perdew and Zunger must not be taken for that of Perdew and Wang.
    REQUIRE_THROWS_AS(xc::functional_named("LDA                 "), std::invalid_argument);
    REQUIRE_THROWS_AS(xc::functional_named("PZ"), std::invalid_argument);
}

TEST_CASE("the exact PW92 parameter is available and changes the energy only slightly", "[xc]") {
    REQUIRE(xc::pw92_a_exact == Approx(0.0310906908696549).epsilon(1e-14));
    REQUIRE(xc::functional_named("PBE-exact-PW92") == xc::Functional::pbe_exact_pw92);
    REQUIRE(xc::functional_named("LDA-exact-PW92") == xc::Functional::lda_exact_pw92);
    REQUIRE(xc::uses_gradient(xc::Functional::pbe_exact_pw92));
    REQUIRE_FALSE(xc::uses_gradient(xc::Functional::lda_exact_pw92));

    const double n = density_for(2.0);
    const double sigma = 1e-4;
    const std::array<std::pair<xc::Functional, xc::Functional>, 2> pairs = {
        {{xc::Functional::lda, xc::Functional::lda_exact_pw92},
         {xc::Functional::pbe, xc::Functional::pbe_exact_pw92}}};
    for (const auto& [printed, exact] : pairs) {
        const double with_printed = xc::evaluate(printed, n, sigma).energy;
        const double with_exact = xc::evaluate(exact, n, sigma).energy;
        // The printed value is the larger one, so its correlation is stronger.
        REQUIRE(with_printed < with_exact);
        REQUIRE(with_exact == Approx(with_printed).epsilon(1e-6));
    }
}

}  // namespace amped::xc_test
