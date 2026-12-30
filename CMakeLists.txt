cmake_minimum_required(VERSION 3.27)

project(
  AMPED
  VERSION 0.1.0
  DESCRIPTION "Accelerated Mixed-Precision Electronic-structure DFT"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(AMPED_BUILD_TESTS "Build the unit tests" ON)
option(AMPED_BUILD_BENCHMARKS "Build the timing programs" ON)
# Each file of a GPU build is compiled twice, for the host and for the device, and
# the unit tests all compile the same templates again. Compiled several files at a
# time they share that work. Leave this off in the
# build that the static checks read (scripts/lint.sh), which need one compile
# command per file, and in at least one build that is tested, so that a file
# that only compiles next to another is noticed.
option(AMPED_UNITY_TESTS "Compile the unit tests several files at a time" OFF)
set(AMPED_UNITY_TESTS_BATCH 8 CACHE STRING "Files of the unit tests compiled together")

# How the FFT grid is chosen by default: "fastest" weighs the measured FFT cost
# of each grid size, "smallest" takes the smallest grid that fits.
set(AMPED_DEFAULT_GRID_CHOICE "fastest" CACHE STRING "Default choice of the FFT grid")
set_property(CACHE AMPED_DEFAULT_GRID_CHOICE PROPERTY STRINGS fastest smallest)
if(NOT AMPED_DEFAULT_GRID_CHOICE MATCHES "^(fastest|smallest)$")
  message(FATAL_ERROR "AMPED_DEFAULT_GRID_CHOICE must be fastest or smallest, "
                      "not '${AMPED_DEFAULT_GRID_CHOICE}'")
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(Dependencies)

# For our own code only: the dependencies are already set up.
add_compile_options(-Wall -Wextra)

if(AMPED_BUILD_TESTS)
  enable_testing()
endif()

add_subdirectory(src)

if(AMPED_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()
