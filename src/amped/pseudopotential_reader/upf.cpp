// SPDX-License-Identifier: Apache-2.0

#include "amped/pseudopotential_reader/upf.hpp"

#include "amped/pseudopotential_reader/xml_reader.hpp"

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <functional>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace amped {

namespace {

/// One rydberg in hartree.
constexpr double rydberg = 0.5;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("UPF: " + message);
}

/// The numbers of an element, checked against the size of the radial mesh.
std::vector<double> mesh_function(std::string_view text, std::string_view name,
                                  std::size_t mesh_size) {
    std::vector<double> values = numbers_in(require_element(text, name).body);
    if (values.size() != mesh_size) {
        fail(std::string(name) + " does not have one value per mesh point");
    }
    return values;
}

void check_supported(const XmlElement& header) {
    const bool norm_conserving =
        !header.flag("is_ultrasoft") && !header.flag("is_paw") && !header.flag("is_coulomb");
    if (!norm_conserving) fail("only norm-conserving pseudopotentials are supported so far");
    if (header.flag("has_so")) fail("spin-orbit pseudopotentials are not supported yet");
}

std::vector<RadialProjector> read_projectors(std::string_view nonlocal, int count,
                                             std::size_t mesh_size) {
    std::vector<RadialProjector> projectors;
    for (int i = 1; i <= count; ++i) {
        const std::string name = "PP_BETA." + std::to_string(i);
        const int angular_momentum = require_element(nonlocal, name).integer("angular_momentum");
        if (angular_momentum < 0) fail(name + " has a negative angular momentum");
        projectors.push_back({.angular_momentum = angular_momentum,
                              .values = mesh_function(nonlocal, name, mesh_size)});
    }
    return projectors;
}

/// D_ij, converted from rydberg to hartree.
///
/// The file stores r * beta(r) and D_ij such that beta D beta is in rydberg, so
/// with the projectors left as they are the whole factor goes to D.
std::vector<double> read_coupling(std::string_view nonlocal, int projector_count) {
    std::vector<double> coupling = numbers_in(require_element(nonlocal, "PP_DIJ").body);
    if (coupling.size() != static_cast<std::size_t>(projector_count) * projector_count) {
        fail("PP_DIJ does not have one value per pair of projectors");
    }
    for (double& value : coupling) value *= rydberg;
    return coupling;
}

void read_header(const XmlElement& header, Pseudopotential& pseudopotential) {
    check_supported(header);
    pseudopotential.element = header.attribute("element");
    pseudopotential.functional = header.attribute("functional");
    pseudopotential.valence_charge = header.number("z_valence");
    if (!(pseudopotential.valence_charge > 0)) fail("the valence charge is not positive");
}

void read_mesh(std::string_view text, Pseudopotential& pseudopotential) {
    const std::string_view mesh = require_element(text, "PP_MESH").body;
    std::vector<double>& radius = pseudopotential.radius;
    radius = numbers_in(require_element(mesh, "PP_R").body);
    if (radius.size() < 3) fail("the radial mesh is too short");

    const bool increasing =
        std::ranges::adjacent_find(radius, std::greater_equal<>()) == radius.end();
    if (radius.front() < 0 || !increasing) fail("the radial mesh does not increase from zero");
    pseudopotential.radial_weight = mesh_function(mesh, "PP_RAB", radius.size());
}

void read_nonlocal(std::string_view text, int projector_count, Pseudopotential& pseudopotential) {
    if (projector_count < 0) fail("the number of projectors is negative");
    if (projector_count == 0) return;  // A purely local potential.
    const std::string_view nonlocal = require_element(text, "PP_NONLOCAL").body;
    pseudopotential.projectors =
        read_projectors(nonlocal, projector_count, pseudopotential.radius.size());
    pseudopotential.coupling = read_coupling(nonlocal, projector_count);
}

/// The text after PP_INFO. That element is free text for people, which may mention
/// the names of other elements.
std::string_view without_info(std::string_view text) {
    const std::optional<XmlElement> info = find_element(text, "PP_INFO");
    if (!info || info->body.empty()) return text;
    const char* const info_end = info->body.data() + info->body.size();
    return text.substr(static_cast<std::size_t>(info_end - text.data()));
}

}  // namespace

Pseudopotential parse_upf(std::string_view text) {
    const std::optional<XmlElement> root = find_element(text, "UPF");
    if (!root || !root->attribute("version").starts_with("2.")) {
        fail("not a UPF version 2 file; Quantum ESPRESSO's upfconv.x converts older ones");
    }
    const std::string_view data = without_info(root->body);
    const XmlElement header = require_element(data, "PP_HEADER");

    Pseudopotential pseudopotential;
    read_header(header, pseudopotential);
    read_mesh(data, pseudopotential);
    const std::size_t mesh_size = pseudopotential.radius.size();

    pseudopotential.local_potential = mesh_function(data, "PP_LOCAL", mesh_size);
    for (double& value : pseudopotential.local_potential) value *= rydberg;
    read_nonlocal(data, header.integer("number_of_proj"), pseudopotential);

    if (header.flag("core_correction")) {
        pseudopotential.core_density = mesh_function(data, "PP_NLCC", mesh_size);
    }
    pseudopotential.atomic_density = mesh_function(data, "PP_RHOATOM", mesh_size);
    return pseudopotential;
}

Pseudopotential read_upf(const std::filesystem::path& file) {
    std::ifstream stream(file);
    std::ostringstream contents;
    contents << stream.rdbuf();
    if (!stream || !contents) fail("cannot read " + file.string());
    try {
        return parse_upf(contents.str());
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(file.string() + ": " + error.what());
    }
}

}  // namespace amped
