# The device layer: the only code that calls vendor libraries.
add_library(
  amped_device
  amped/device/allocation_counter.cpp
  amped/device/linear_algebra_${AMPED_LINEAR_ALGEBRA_BACKEND}.cpp)
target_include_directories(amped_device PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(
  amped_device
  PUBLIC Kokkos::kokkos KokkosFFT::fft
  PRIVATE ${AMPED_LINEAR_ALGEBRA_LIBRARIES})

# The basis: the cell, the FFT grid, k-points and the plane waves of each k-point.
add_library(
  amped_basis
  amped/basis/cell.cpp
  amped/basis/fft_grid.cpp
  amped/basis/kpoints.cpp
  amped/basis/plane_waves.cpp)
target_link_libraries(amped_basis PUBLIC amped_device)
target_compile_definitions(
  amped_basis PUBLIC AMPED_DEFAULT_GRID_CHOICE=${AMPED_DEFAULT_GRID_CHOICE})

# The pseudopotential file reader. It stands alone: it needs only the C++ standard
# library, so it links to nothing.
add_library(
  amped_pseudopotential_reader
  amped/pseudopotential_reader/upf.cpp
  amped/pseudopotential_reader/xml_reader.cpp)
target_include_directories(amped_pseudopotential_reader PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

# The pseudopotentials in the plane-wave basis: local potential and projectors.
add_library(
  amped_pseudopotential
  amped/pseudopotential/local_potential.cpp
  amped/pseudopotential/projectors.cpp
  amped/pseudopotential/radial.cpp
  amped/pseudopotential/superposition.cpp)
target_link_libraries(amped_pseudopotential PUBLIC amped_basis amped_pseudopotential_reader)

# The density of the electrons, and the potentials that depend on it. The functionals in
# amped/xc are headers that need only the C++ standard library.
add_library(
  amped_density
  amped/density/atomic_density.cpp
  amped/density/density_grid.cpp
  amped/potential/exchange_correlation.cpp
  amped/potential/hartree.cpp)
target_link_libraries(amped_density PUBLIC amped_pseudopotential)

# The Hamiltonian is made of templates, so there is nothing to compile here.
add_library(amped_hamiltonian INTERFACE)
target_link_libraries(amped_hamiltonian INTERFACE amped_pseudopotential)

# So is the eigensolver.
add_library(amped_eigensolver INTERFACE)
target_link_libraries(amped_eigensolver INTERFACE amped_hamiltonian)

# The symmetry operations of a crystal, and what they do to k-points and the density.
add_library(
  amped_symmetry
  amped/symmetry/density_symmetrizer.cpp
  amped/symmetry/irreducible_kpoints.cpp
  amped/symmetry/operations.cpp)
target_link_libraries(amped_symmetry PUBLIC amped_density)

# The self-consistent loop, with the total energy and the density mixing.
add_library(
  amped_ground_state
  amped/energy/ewald.cpp
  amped/scf/damping.cpp
  amped/scf/mixer.cpp
  amped/scf/mixing_coefficients.cpp
  amped/scf/precision_switch.cpp)
target_link_libraries(amped_ground_state PUBLIC amped_density amped_eigensolver amped_symmetry)

# Unit tests sit next to the code they test, as <name>.test.cpp.
if(AMPED_BUILD_TESTS)
  add_executable(
    amped_tests
    amped/testing/main.cpp
    amped/device/allocation_counter.test.cpp
    amped/device/fft.test.cpp
    amped/device/linear_algebra.test.cpp
    amped/device/parallel.test.cpp
    amped/device/workspace.test.cpp
    amped/device/workspace_loan.test.cpp
    amped/device/no_allocation.test.cpp
    amped/basis/atoms.test.cpp
    amped/basis/cell.test.cpp
    amped/basis/fft_grid.test.cpp
    amped/basis/kpoints.test.cpp
    amped/basis/plane_waves.test.cpp
    amped/basis/transfer.test.cpp
    amped/density/density.test.cpp
    amped/eigensolver/band_selection.test.cpp
    amped/eigensolver/chebyshev_solver.test.cpp
    amped/eigensolver/davidson_solver.test.cpp
    amped/eigensolver/single_precision_solver.test.cpp
    amped/eigensolver/subspace_problem.test.cpp
    amped/energy/ewald.test.cpp
    amped/hamiltonian/hamiltonian.test.cpp
    amped/potential/potential.test.cpp
    amped/pseudopotential/local_potential.test.cpp
    amped/pseudopotential/projectors.test.cpp
    amped/pseudopotential/radial.test.cpp
    amped/pseudopotential/spherical_harmonics.test.cpp
    amped/pseudopotential_reader/upf.test.cpp
    amped/pseudopotential_reader/xml_reader.test.cpp
    amped/scf/damping.test.cpp
    amped/scf/ground_state.test.cpp
    amped/scf/mixer.test.cpp
    amped/scf/mixing_coefficients.test.cpp
    amped/scf/occupations.test.cpp
    amped/scf/precision_switch.test.cpp
    amped/symmetry/density_symmetrizer.test.cpp
    amped/symmetry/irreducible_kpoints.test.cpp
    amped/symmetry/operations.test.cpp
    amped/xc/xc.test.cpp)
  if(AMPED_LINEAR_ALGEBRA_BACKEND STREQUAL "cuda")
    target_sources(amped_tests PRIVATE amped/device/linear_algebra_cuda.test.cpp)
  endif()
  target_link_libraries(amped_tests PRIVATE amped_ground_state amped_hamiltonian amped_pseudopotential amped_basis amped_device amped_pseudopotential_reader
                                            Catch2::Catch2)
  if(AMPED_UNITY_TESTS)
    set_target_properties(amped_tests PROPERTIES UNITY_BUILD ON UNITY_BUILD_BATCH_SIZE
                                                 ${AMPED_UNITY_TESTS_BATCH})
  endif()
  add_test(NAME amped_tests COMMAND amped_tests)
endif()
