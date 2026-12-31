// SPDX-License-Identifier: Apache-2.0

#include "amped/pseudopotential_reader/xml_reader.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <stdexcept>
#include <system_error>

namespace amped {

namespace {

constexpr std::string_view white_space = " \t\r\n";

std::string_view trimmed(std::string_view text) {
    const std::size_t first = text.find_first_not_of(white_space);
    if (first == std::string_view::npos) return {};
    const std::size_t last = text.find_last_not_of(white_space);
    return text.substr(first, last - first + 1);
}

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("pseudopotential file: " + message);
}

/// The position of "<name" followed by a character that ends the name, so that
/// a search for PP_R does not stop at PP_RAB.
std::size_t find_opening(std::string_view text, std::string_view name) {
    const std::string opening = "<" + std::string(name);
    std::size_t position = text.find(opening);
    while (position != std::string_view::npos) {
        const std::size_t after = position + opening.size();
        const bool name_ends =
            after < text.size() &&
            std::string_view(" \t\r\n/>").find(text[after]) != std::string_view::npos;
        if (name_ends) return position;
        position = text.find(opening, after);
    }
    return std::string_view::npos;
}

/// The position of the '>' that closes a tag starting at `start`, skipping any
/// '>' inside a quoted attribute value.
std::size_t find_tag_end(std::string_view text, std::size_t start) {
    char quote = 0;
    for (std::size_t i = start; i < text.size(); ++i) {
        const char c = text[i];
        if (quote != 0) {
            if (c == quote) quote = 0;
        } else if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == '>') {
            return i;
        }
    }
    fail("a tag is not closed");
}

/// Reads name="value" pairs.
std::map<std::string, std::string, std::less<>> parse_attributes(std::string_view text) {
    std::map<std::string, std::string, std::less<>> attributes;
    while (true) {
        const std::size_t equals = text.find('=');
        if (equals == std::string_view::npos) break;
        const std::string_view name = trimmed(text.substr(0, equals));

        const std::size_t open = text.find_first_of("\"'", equals);
        if (open == std::string_view::npos) fail("an attribute value is not quoted");
        const std::size_t close = text.find(text[open], open + 1);
        if (close == std::string_view::npos) fail("an attribute value is not closed");

        attributes.emplace(name, trimmed(text.substr(open + 1, close - open - 1)));
        text.remove_prefix(close + 1);
    }
    return attributes;
}

[[noreturn]] void fail_not_a_number(std::string_view text, std::string_view what) {
    fail("'" + std::string(text) + "' in " + std::string(what) + " is not a number");
}

/// C++ does not read the plus sign that Fortran may write before a number.
std::string without_plus(std::string_view text) {
    const bool has_plus = text.starts_with('+') && !text.starts_with("+-");
    return std::string(has_plus ? text.substr(1) : text);
}

/// A number as Fortran writes it, in the notation that C++ reads.
std::string in_c_notation(std::string_view text) {
    std::string number = without_plus(text);
    for (char& c : number) {
        if (c == 'D' || c == 'd' || c == 'e') c = 'E';
    }
    // A sign that follows a digit starts an exponent whose letter was dropped.
    const std::size_t sign = number.find_last_of("+-");
    const bool letter_dropped = sign != std::string::npos && sign > 0 && number[sign - 1] != 'E';
    if (letter_dropped) number.insert(sign, "E");
    return number;
}

double parse_double(std::string_view text, std::string_view what) {
    const std::string number = in_c_notation(text);
    double value = 0;
    const char* const end = number.data() + number.size();
    const auto result = std::from_chars(number.data(), end, value);
    if (result.ptr != end) fail_not_a_number(text, what);
    if (result.ec == std::errc::result_out_of_range && number.find("E-") != std::string::npos) {
        return 0;
    }
    if (result.ec != std::errc() || !std::isfinite(value)) fail_not_a_number(text, what);
    return value;
}

int parse_integer(std::string_view text, std::string_view what) {
    const std::string number = without_plus(text);
    int value = 0;
    const char* const end = number.data() + number.size();
    const auto result = std::from_chars(number.data(), end, value);
    if (result.ec != std::errc() || result.ptr != end) fail_not_a_number(text, what);
    return value;
}

}  // namespace

const std::string& XmlElement::attribute(std::string_view name) const {
    const auto found = attributes.find(name);
    if (found == attributes.end()) fail("the attribute " + std::string(name) + " is missing");
    return found->second;
}

double XmlElement::number(std::string_view name) const {
    return parse_double(attribute(name), name);
}

int XmlElement::integer(std::string_view name) const {
    return parse_integer(attribute(name), name);
}

bool XmlElement::flag(std::string_view name) const {
    const auto found = attributes.find(name);
    if (found == attributes.end()) return false;

    std::string value;
    for (const char c : found->second) {
        if (c != '.') value += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (value == "t" || value == "true") return true;
    if (value == "f" || value == "false") return false;
    fail("the attribute " + std::string(name) + " is '" + found->second +
         "', neither true nor false");
}

std::string without_comments(std::string_view text) {
    constexpr std::string_view opening = "<!--";
    constexpr std::string_view closing = "-->";
    std::string result;
    result.reserve(text.size());
    while (true) {
        const std::size_t start = text.find(opening);
        result += text.substr(0, start);
        if (start == std::string_view::npos) return result;

        const std::size_t end = text.find(closing, start + opening.size());
        if (end == std::string_view::npos) fail("a comment is not closed");
        text.remove_prefix(end + closing.size());
    }
}

std::optional<XmlElement> find_element(std::string_view text, std::string_view name) {
    const std::size_t start = find_opening(text, name);
    if (start == std::string_view::npos) return std::nullopt;

    const std::size_t name_end = start + 1 + name.size();
    const std::size_t tag_end = find_tag_end(text, name_end);
    const bool self_closing = text[tag_end - 1] == '/';
    const std::size_t attributes_end = self_closing ? tag_end - 1 : tag_end;

    XmlElement element;
    element.attributes = parse_attributes(text.substr(name_end, attributes_end - name_end));
    if (self_closing) return element;

    const std::string closing = "</" + std::string(name) + ">";
    const std::size_t body_end = text.find(closing, tag_end);
    if (body_end == std::string_view::npos) {
        fail("the element " + std::string(name) + " is not closed");
    }
    element.body = text.substr(tag_end + 1, body_end - tag_end - 1);
    return element;
}

XmlElement require_element(std::string_view text, std::string_view name) {
    std::optional<XmlElement> element = find_element(text, name);
    if (!element) fail("the element " + std::string(name) + " is missing");
    return *element;
}

std::vector<double> numbers_in(std::string_view body) {
    std::vector<double> numbers;
    std::size_t position = body.find_first_not_of(white_space);
    while (position != std::string_view::npos) {
        const std::size_t end = std::min(body.find_first_of(white_space, position), body.size());
        numbers.push_back(parse_double(body.substr(position, end - position), "a list of numbers"));

        position = body.find_first_not_of(white_space, end);
    }
    return numbers;
}

}  // namespace amped
