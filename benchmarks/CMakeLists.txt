add_executable(device_layer_benchmark device_layer.cpp)
target_link_libraries(device_layer_benchmark PRIVATE amped_device)

add_executable(orthonormalize_benchmark orthonormalize.cpp)
target_link_libraries(orthonormalize_benchmark PRIVATE amped_device)

add_executable(eigensolver_benchmark eigensolver.cpp)
target_link_libraries(eigensolver_benchmark PRIVATE amped_device)

add_executable(fft_batch_benchmark fft_batch.cpp)
target_link_libraries(fft_batch_benchmark PRIVATE amped_device)

add_executable(basis_benchmark basis.cpp)
target_link_libraries(basis_benchmark PRIVATE amped_basis)

add_executable(fft_sizes_benchmark fft_sizes.cpp)
target_link_libraries(fft_sizes_benchmark PRIVATE amped_basis)

add_executable(hamiltonian_benchmark hamiltonian.cpp)
target_link_libraries(hamiltonian_benchmark PRIVATE amped_hamiltonian)

add_executable(chebyshev_benchmark chebyshev.cpp)
target_link_libraries(chebyshev_benchmark PRIVATE amped_eigensolver)

add_executable(density_benchmark density.cpp)
target_link_libraries(density_benchmark PRIVATE amped_density)

add_executable(silicon_scf_benchmark silicon_scf.cpp)
target_link_libraries(silicon_scf_benchmark PRIVATE amped_ground_state)

add_executable(silicon_kpoints_benchmark silicon_kpoints.cpp)
target_link_libraries(silicon_kpoints_benchmark PRIVATE amped_ground_state)

# This one calls cuBLAS directly, to see what it allocates.
if(AMPED_LINEAR_ALGEBRA_BACKEND STREQUAL "cuda")
  add_executable(emulation_benchmark emulation_cuda.cpp)
  target_link_libraries(
    emulation_benchmark PRIVATE amped_device ${AMPED_LINEAR_ALGEBRA_LIBRARIES})
endif()
