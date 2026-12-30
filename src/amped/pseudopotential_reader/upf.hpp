// SPDX-License-Identifier: Apache-2.0
//
// Reading pseudopotentials in the Unified Pseudopotential Format (UPF),
// version 2, as written by ONCVPSP and by Quantum ESPRESSO's ld1.x.
//
// The format is described at
// https://pseudopotentials.quantum-espresso.org/home/unified-pseudopotential-format. Files store
// energies in rydberg; the reader converts to hartree. Only norm-conserving pseudopotentials
// without spin-orbit coupling are accepted for now.
//
// The reader needs a standard library whose std::from_chars reads floating-point numbers:
// that of GCC 11 or newer, or LLVM's from version 20 on.
#pragma once

#include "amped/pseudopotential_reader/pseudopotential.hpp"

#include <filesystem>
#include <string_view>

namespace amped {

/// Reads a UPF file. Throws std::runtime_error if the file cannot be read, is
/// not UPF version 2, or holds a kind of pseudopotential not yet supported.
Pseudopotential read_upf(const std::filesystem::path& file);

/// As read_upf, for the contents of a file already in memory.
Pseudopotential parse_upf(std::string_view text);

}  // namespace amped
