// SPDX-License-Identifier: Apache-2.0

#include "amped/pseudopotential_reader/upf.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace amped::upf_test {

using Catch::Matchers::WithinAbs;

/// A complete, tiny UPF file with five mesh points and two projectors. The
/// header flags are parameters so that unsupported kinds can be tested.
std::string small_upf(const std::string& version = "2.0.1", const std::string& is_paw = "F",
                      const std::string& core_correction = "F") {
    return R"(<UPF version=")" + version + R"(">
  <PP_INFO> Made up for a test. </PP_INFO>
  <PP_HEADER element="Si" pseudo_type="NC" is_ultrasoft="F" is_paw=")" +
           is_paw + R"("
             is_coulomb="F" has_so="F" core_correction=")" +
           core_correction + R"("
             functional="PBE" z_valence="    4.00" mesh_size="5" number_of_proj="2"/>
  <PP_MESH>
    <PP_R type="real" size="5">   0.0 0.1 0.2 0.3 0.4 </PP_R>
    <PP_RAB type="real" size="5"> 0.1 0.1 0.1 0.1 0.1 </PP_RAB>
  </PP_MESH>
  <PP_NLCC> 0.5 0.4 0.3 0.2 0.1 </PP_NLCC>
  <PP_LOCAL type="real" size="5"> -8.0 -6.0 -4.0 -2.0 -1.0 </PP_LOCAL>
  <PP_NONLOCAL>
    <PP_BETA.1 angular_momentum="0" cutoff_radius_index="4"> 0.0 1.0 2.0 1.0 0.0 </PP_BETA.1>
    <PP_BETA.2 angular_momentum="1" cutoff_radius_index="4"> 0.0 0.5 0.7 0.5 0.0 </PP_BETA.2>
    <PP_DIJ type="real" size="4"> 3.0 0.0
                                  0.0 -1.0 </PP_DIJ>
  </PP_NONLOCAL>
  <PP_RHOATOM> 0.0 0.2 0.4 0.2 0.1 </PP_RHOATOM>
</UPF>)";
}

TEST_CASE("a UPF file is read and converted to hartree", "[pseudopotential][upf]") {
    const Pseudopotential p = parse_upf(small_upf());

    REQUIRE(p.element == "Si");
    REQUIRE(p.functional == "PBE");
    REQUIRE(p.valence_charge == 4.0);
    REQUIRE(p.radius == std::vector<double>{0.0, 0.1, 0.2, 0.3, 0.4});
    REQUIRE(p.radial_weight == std::vector<double>(5, 0.1));

    // Energies are stored in rydberg: half as many hartree.
    REQUIRE(p.local_potential == std::vector<double>{-4.0, -3.0, -2.0, -1.0, -0.5});
    REQUIRE(p.coupling == std::vector<double>{1.5, 0.0, 0.0, -0.5});
    REQUIRE(p.coupling_between(1, 1) == -0.5);

    // The projectors themselves are left as stored.
    REQUIRE(p.projector_count() == 2);
    REQUIRE(p.projectors[0].angular_momentum == 0);
    REQUIRE(p.projectors[1].angular_momentum == 1);
    REQUIRE(p.projectors[1].values == std::vector<double>{0.0, 0.5, 0.7, 0.5, 0.0});

    REQUIRE(p.atomic_density == std::vector<double>{0.0, 0.2, 0.4, 0.2, 0.1});
}

TEST_CASE("the core density is read only when the file declares one", "[pseudopotential][upf]") {
    REQUIRE(parse_upf(small_upf()).core_density.empty());

    const Pseudopotential with_core = parse_upf(small_upf("2.0.1", "F", "T"));
    REQUIRE(with_core.core_density == std::vector<double>{0.5, 0.4, 0.3, 0.2, 0.1});
}

/// `text` with the first `from` replaced.
std::string with(std::string text, const std::string& from, const std::string& to) {
    const std::size_t position = text.find(from);
    REQUIRE(position != std::string::npos);
    return text.replace(position, from.size(), to);
}

TEST_CASE("the description may mention the names of elements", "[pseudopotential][upf]") {
    const std::string text = with(small_upf(), "Made up for a test.",
                                  "Uses <PP_HEADER element=\"C\"/> and <PP_LOCAL> 1 </PP_LOCAL>.");
    REQUIRE(parse_upf(text).element == "Si");
    REQUIRE(parse_upf(text).local_potential.size() == 5);
}

TEST_CASE("a purely local pseudopotential has no projectors", "[pseudopotential][upf]") {
    const Pseudopotential p =
        parse_upf(with(small_upf(), "number_of_proj=\"2\"", "number_of_proj=\"0\""));
    REQUIRE(p.projector_count() == 0);
    REQUIRE(p.coupling.empty());
}

TEST_CASE("unsupported and malformed files are rejected", "[pseudopotential][upf]") {
    REQUIRE_THROWS_AS(parse_upf("not a pseudopotential"), std::runtime_error);
    REQUIRE_THROWS_AS(parse_upf(small_upf("1.0")), std::runtime_error);
    REQUIRE_THROWS_AS(parse_upf(small_upf("2.0.1", "T")), std::runtime_error);
    REQUIRE_THROWS_AS(read_upf("/no/such/file.upf"), std::runtime_error);

    const auto rejects = [](const std::string& from, const std::string& to) {
        REQUIRE_THROWS_AS(parse_upf(with(small_upf(), from, to)), std::runtime_error);
    };
    rejects("is_ultrasoft=\"F\"", "is_ultrasoft=\".true.\"");
    rejects("has_so=\"F\"", "has_so=\"T\"");
    rejects("is_coulomb=\"F\"", "is_coulomb=\"T\"");
    rejects("-8.0 ", "");                   // one value too few
    rejects("3.0 0.0", "3.0");              // a coupling is missing
    rejects("0.0 0.1 0.2", "0.0 0.2 0.1");  // the mesh does not increase
    rejects("number_of_proj=\"2\"", "number_of_proj=\"3\"");
    rejects("</PP_RHOATOM>", "");
}

TEST_CASE("a pseudopotential from ONCVPSP is read", "[pseudopotential][upf][files]") {
    // Needs real files: set AMPED_PSEUDO_DIR to a directory holding
    // Si_ONCV_PBE-1.1.upf (SG15, M. Schlipf and F. Gygi, Comput. Phys. Commun.
    // 196, 36 (2015)).
    const char* directory = std::getenv("AMPED_PSEUDO_DIR");
    if (directory == nullptr) SKIP("AMPED_PSEUDO_DIR is not set");

    const Pseudopotential p = read_upf(std::string(directory) + "/Si_ONCV_PBE-1.1.upf");

    REQUIRE(p.element == "Si");
    REQUIRE(p.valence_charge == 4.0);
    REQUIRE(p.radius.size() == 602);
    REQUIRE_THAT(p.radius.back(), WithinAbs(6.01, 1e-12));
    REQUIRE(p.core_density.empty());

    // Two projectors each for s and p.
    REQUIRE(p.projector_count() == 4);
    REQUIRE(p.projectors[0].angular_momentum == 0);
    REQUIRE(p.projectors[3].angular_momentum == 1);
    REQUIRE_THAT(p.coupling_between(0, 0), WithinAbs(0.5 * 13.605849050, 1e-9));

    // Far from the nucleus the local potential is that of the ion charge.
    REQUIRE_THAT(p.local_potential.back(), WithinAbs(-4.0 / 6.01, 1e-6));
}

}  // namespace amped::upf_test
