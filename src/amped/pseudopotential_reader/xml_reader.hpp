// SPDX-License-Identifier: Apache-2.0
//
// A reader for the small part of XML that pseudopotential files use: elements
// with attributes and a text body.
//
//   <PP_BETA.1 angular_momentum="0" size="602"> 0.0 1.5 ... </PP_BETA.1>
//   <PP_HEADER element="Si" z_valence="4.0"/>
//
// It finds an element by name and hands back its attributes and body. It does
// not handle entities or namespaces, which these files do not need. Comments have to be
// taken out first, with without_comments.
#pragma once

#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace amped {

struct XmlElement {
    /// Attribute values by name, without the surrounding quotes or spaces.
    std::map<std::string, std::string, std::less<>> attributes;

    /// The text between the opening and closing tags; empty for <name ... />.
    /// It points into the text that was searched.
    std::string_view body;

    /// The value of an attribute. Throws std::runtime_error if it is missing.
    [[nodiscard]] const std::string& attribute(std::string_view name) const;

    /// An attribute read as a number. Throws if it is missing or not a number.
    [[nodiscard]] double number(std::string_view name) const;
    [[nodiscard]] int integer(std::string_view name) const;

    /// An attribute read as a logical value in any of the spellings of Fortran:
    /// T, true, .true. and their opposites, in either case. False if it is missing;
    /// throws if it is anything else.
    [[nodiscard]] bool flag(std::string_view name) const;
};

/// The text without its comments, <!-- ... -->. A comment may hold an element that
/// someone has disabled. Throws std::runtime_error if one is not closed.
std::string without_comments(std::string_view text);

/// The first element called `name` in `text`, or nothing if there is none.
/// Throws std::runtime_error if the element is not closed.
std::optional<XmlElement> find_element(std::string_view text, std::string_view name);

/// As find_element, but throws std::runtime_error if the element is missing.
XmlElement require_element(std::string_view text, std::string_view name);

/// The numbers in a text body, separated by white space, in the notations that
/// Fortran writes: 1.0E+00, 1.0D+00, and 1.0-100, where the letter is dropped to make
/// room for a third digit. A number too small for a double is zero. Throws
/// std::runtime_error on anything else.
std::vector<double> numbers_in(std::string_view body);

}  // namespace amped
