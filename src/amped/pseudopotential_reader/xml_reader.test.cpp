// SPDX-License-Identifier: Apache-2.0

#include "amped/pseudopotential_reader/xml_reader.hpp"

#include <catch2/catch_test_macros.hpp>

#include <stdexcept>
#include <string>
#include <vector>

namespace amped::xml_reader_test {

TEST_CASE("an element's attributes and body are found", "[pseudopotential][xml]") {
    const std::string text = R"(<ROOT version="2.0.1">
        <PP_BETA.1 type="real"
                   angular_momentum="1"
                   cutoff_radius="  3.59E+00" >
          1.0 2.0
        </PP_BETA.1>
    </ROOT>)";

    const XmlElement beta = require_element(text, "PP_BETA.1");
    REQUIRE(beta.attribute("type") == "real");
    REQUIRE(beta.integer("angular_momentum") == 1);
    REQUIRE(beta.number("cutoff_radius") == 3.59);
    REQUIRE(numbers_in(beta.body) == std::vector<double>{1.0, 2.0});

    REQUIRE(require_element(text, "ROOT").attribute("version") == "2.0.1");
}

TEST_CASE("a self-closing element has attributes and no body", "[pseudopotential][xml]") {
    const std::string text =
        R"(<PP_HEADER element="Si" is_paw="F" has_wfc='T' z_valence=" +4.00"/>)";

    const XmlElement header = require_element(text, "PP_HEADER");
    REQUIRE(header.attribute("element") == "Si");
    REQUIRE(header.number("z_valence") == 4.0);
    REQUIRE_FALSE(header.flag("is_paw"));
    REQUIRE(header.flag("has_wfc"));
    REQUIRE_FALSE(header.flag("not_there"));
    REQUIRE(header.body.empty());
}

TEST_CASE("a name that is the start of another name is not confused with it",
          "[pseudopotential][xml]") {
    const std::string text = "<PP_RAB> 1 2 </PP_RAB> <PP_R> 3 4 </PP_R>";

    REQUIRE(numbers_in(require_element(text, "PP_R").body) == std::vector<double>{3, 4});
    REQUIRE(numbers_in(require_element(text, "PP_RAB").body) == std::vector<double>{1, 2});
}

TEST_CASE("numbers are read in the notations Fortran writes", "[pseudopotential][xml]") {
    const std::vector<double> numbers = numbers_in("  1.5E+00 -2.5D-01\n\t+3 4.0e2 ");
    REQUIRE(numbers == std::vector<double>{1.5, -0.25, 3.0, 400.0});
    REQUIRE(numbers_in("   \n ").empty());

    // Fortran drops the exponent letter when the exponent has three digits.
    REQUIRE(numbers_in("1.5-101 -2.5+102 -1.0") == std::vector<double>{1.5e-101, -2.5e102, -1.0});

    // Too small for a double, as the tail of a wave function may be.
    REQUIRE(numbers_in("1.0E-400 3.0-999") == std::vector<double>{0.0, 0.0});
}

TEST_CASE("logical values are read in every spelling of Fortran", "[pseudopotential][xml]") {
    for (const std::string text : {"T", "t", "true", "True", "TRUE", ".true.", ".T."}) {
        REQUIRE(require_element("<A x=\"" + text + "\"/>", "A").flag("x"));
    }
    for (const std::string text : {"F", "f", "false", ".FALSE.", ".f."}) {
        REQUIRE_FALSE(require_element("<A x=\"" + text + "\"/>", "A").flag("x"));
    }
    REQUIRE_THROWS_AS(require_element("<A x=\"yes\"/>", "A").flag("x"), std::runtime_error);
}

TEST_CASE("comments are taken out", "[pseudopotential][xml]") {
    REQUIRE(without_comments("a<!-- <B> -->c<!---->d") == "acd");
    REQUIRE(without_comments("no comment") == "no comment");
    REQUIRE_THROWS_AS(without_comments("a <!-- b"), std::runtime_error);
}

TEST_CASE("missing and malformed input is reported", "[pseudopotential][xml]") {
    REQUIRE_FALSE(find_element("<A></A>", "B").has_value());
    REQUIRE_THROWS_AS(require_element("<A></A>", "B"), std::runtime_error);
    REQUIRE_THROWS_AS(require_element("<A> 1 2", "A"), std::runtime_error);
    REQUIRE_THROWS_AS(require_element("<A x=\"1\"/>", "A").attribute("y"), std::runtime_error);
    REQUIRE_THROWS_AS(require_element("<A x=\"one\"/>", "A").number("x"), std::runtime_error);
    for (const std::string text : {"1.0 two 3.0", "nan", "inf", "1.0E+400", "1.0E", "+-1", "1,5"}) {
        REQUIRE_THROWS_AS(numbers_in(text), std::runtime_error);
    }
}

}  // namespace amped::xml_reader_test
