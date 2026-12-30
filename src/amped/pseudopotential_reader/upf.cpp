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
#include <utility>
#include <vector>

namespace amped {

namespace {

/// One rydberg in hartree.
constexpr double rydberg = 0.5;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("UPF: " + message);
}

/// The numbers in an element. Throws, naming the element, if there are not `count`.
std::vector<double> numbers_of(const XmlElement& element, const std::string& name,
                               std::size_t count) {
    std::vector<double> values;
    try {
        values = numbers_in(element.body);
    } catch (const std::runtime_error& error) {
        fail(name + ": " + error.what());
    }
    if (values.size() != count) {
        fail(name + " holds " + std::to_string(values.size()) + " numbers, not " +
             std::to_string(count));
    }
    return values;
}

std::vector<double> mesh_function(std::string_view text, const std::string& name,
                                  std::size_t mesh_size) {
    return numbers_of(require_element(text, name), name, mesh_size);
}

/// The kind is stated twice, by flags and by a name. Both have to agree, because a file
/// of another kind would give a wrong potential without any other sign.
void check_supported(const XmlElement& header) {
    const std::string& kind = header.attribute("pseudo_type");
    const bool norm_conserving = (kind == "NC" || kind == "SL") && !header.flag("is_ultrasoft") &&
                                 !header.flag("is_paw") && !header.flag("is_coulomb");
    if (!norm_conserving) {
        fail("only norm-conserving pseudopotentials are supported so far, not " + kind);
    }
    if (header.flag("has_so")) fail("spin-orbit pseudopotentials are not supported yet");
}

std::string projector_name(int number) {
    return "PP_BETA." + std::to_string(number);
}

/// The number of mesh points on which a projector is not zero.
std::size_t points_of(const XmlElement& projector, std::size_t mesh_size) {
    constexpr std::string_view name = "cutoff_radius_index";
    if (!projector.attributes.contains(name)) return mesh_size;
    const int points = projector.integer(name);
    const bool usable = points > 0 && std::cmp_less_equal(points, mesh_size);
    return usable ? static_cast<std::size_t>(points) : mesh_size;
}

std::vector<RadialProjector> read_projectors(std::string_view nonlocal, int count,
                                             std::size_t mesh_size) {
    std::vector<RadialProjector> projectors;
    for (int number = 1; number <= count; ++number) {
        const std::string name = projector_name(number);
        const XmlElement element = require_element(nonlocal, name);
        const int angular_momentum = element.integer("angular_momentum");
        if (angular_momentum < 0) fail(name + " has a negative angular momentum");
        projectors.push_back({.angular_momentum = angular_momentum,
                              .values = numbers_of(element, name, mesh_size),
                              .points = points_of(element, mesh_size)});
    }
    if (find_element(nonlocal, projector_name(count + 1))) {
        fail("there are more projectors than the header says");
    }
    return projectors;
}

/// D_ij, converted from rydberg to hartree.
///
/// The file stores r * beta(r) and D_ij such that beta D beta is in rydberg, so
/// with the projectors left as they are the whole factor goes to D.
std::vector<double> read_coupling(std::string_view nonlocal, std::size_t projector_count) {
    std::vector<double> coupling = numbers_of(require_element(nonlocal, "PP_DIJ"), "PP_DIJ",
                                              projector_count * projector_count);
    for (double& value : coupling) value *= rydberg;
    return coupling;
}

/// A coupling between different angular momenta would break the rotational symmetry
/// of the ion.
void check_coupling(const Pseudopotential& pseudopotential) {
    const std::vector<RadialProjector>& projectors = pseudopotential.projectors;
    for (int i = 0; i < pseudopotential.projector_count(); ++i) {
        for (int j = 0; j < pseudopotential.projector_count(); ++j) {
            const bool same = projectors[i].angular_momentum == projectors[j].angular_momentum;
            if (!same && pseudopotential.coupling_between(i, j) != 0) {
                fail("PP_DIJ couples projectors of different angular momentum");
            }
        }
    }
}

void read_header(const XmlElement& header, Pseudopotential& pseudopotential) {
    check_supported(header);
    pseudopotential.element = header.attribute("element");
    pseudopotential.functional = header.attribute("functional");
    pseudopotential.valence_charge = header.number("z_valence");
    if (!(pseudopotential.valence_charge > 0)) fail("the valence charge is not positive");
}

void read_mesh(std::string_view text, int mesh_size, Pseudopotential& pseudopotential) {
    const std::string_view mesh = require_element(text, "PP_MESH").body;
    std::vector<double>& radius = pseudopotential.radius;
    radius = numbers_in(require_element(mesh, "PP_R").body);
    if (radius.size() < 3) fail("the radial mesh is too short");
    if (!std::cmp_equal(radius.size(), mesh_size)) {
        fail("PP_R does not have the number of points that the header says");
    }

    const bool increasing =
        std::ranges::adjacent_find(radius, std::greater_equal<>()) == radius.end();
    if (radius.front() < 0 || !increasing) fail("the radial mesh does not increase from zero");
    pseudopotential.radial_weight = mesh_function(mesh, "PP_RAB", radius.size());
    if (std::ranges::min(pseudopotential.radial_weight) < 0) {
        fail("PP_RAB has a negative integration weight");
    }
}

void read_nonlocal(std::string_view text, int projector_count, Pseudopotential& pseudopotential) {
    if (projector_count < 0) fail("the number of projectors is negative");
    if (projector_count == 0) return;  // A purely local potential.
    const std::string_view nonlocal = require_element(text, "PP_NONLOCAL").body;
    pseudopotential.projectors =
        read_projectors(nonlocal, projector_count, pseudopotential.radius.size());
    pseudopotential.coupling = read_coupling(nonlocal, pseudopotential.projectors.size());
    check_coupling(pseudopotential);
}

/// The text without comments and without the contents of PP_INFO, a description for
/// people. Both may mention the names of elements.
std::string only_data(std::string_view text) {
    std::string data = without_comments(text);
    const std::optional<XmlElement> info = find_element(data, "PP_INFO");
    if (info && !info->body.empty()) {
        data.erase(static_cast<std::size_t>(info->body.data() - data.data()), info->body.size());
    }
    return data;
}

}  // namespace

Pseudopotential parse_upf(std::string_view text) {
    const std::string contents = only_data(text);
    const std::optional<XmlElement> root = find_element(contents, "UPF");
    if (!root || !root->attribute("version").starts_with("2.")) {
        fail("not a UPF version 2 file; Quantum ESPRESSO's upfconv.x converts older ones");
    }
    const std::string_view data = root->body;
    const XmlElement header = require_element(data, "PP_HEADER");

    Pseudopotential pseudopotential;
    read_header(header, pseudopotential);
    read_mesh(data, header.integer("mesh_size"), pseudopotential);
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
