# Third-party dependencies, fetched at pinned versions and built with the project.
#
# The backend (CUDA, CPU, ...) is chosen by the Kokkos options given at configure
# time, for example -DKokkos_ENABLE_CUDA=ON. See CMakePresets.json.

include(FetchContent)

# An FFTW built by scripts/install_fftw.sh is used if there is one. Set only then:
# with FFTW_ROOT set, an FFTW installed on the system would not be found.
if(NOT FFTW_ROOT AND EXISTS "${PROJECT_SOURCE_DIR}/.deps/fftw/lib")
  set(FFTW_ROOT "${PROJECT_SOURCE_DIR}/.deps/fftw")
endif()

FetchContent_Declare(
  Kokkos
  GIT_REPOSITORY https://github.com/kokkos/kokkos.git
  GIT_TAG 5.3.1
  GIT_SHALLOW TRUE
  SYSTEM)

FetchContent_Declare(
  KokkosFFT
  GIT_REPOSITORY https://github.com/kokkos/kokkos-fft.git
  GIT_TAG v2.0.0
  GIT_SHALLOW TRUE
  SYSTEM)

FetchContent_MakeAvailable(Kokkos KokkosFFT)

if(AMPED_BUILD_TESTS)
  FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.16.1
    GIT_SHALLOW TRUE
    SYSTEM)
  FetchContent_MakeAvailable(Catch2)
endif()

# Dense linear algebra is called directly from the vendor library of each backend.
if(Kokkos_ENABLE_CUDA)
  # Emulated products came with CUDA 13.0 Update 2. An update has no version number
  # of its own, so 13.0 is the closest that can be asked for.
  find_package(CUDAToolkit 13.0 REQUIRED)
  set(AMPED_LINEAR_ALGEBRA_BACKEND cuda)
  set(AMPED_LINEAR_ALGEBRA_LIBRARIES CUDA::cublas CUDA::cusolver CUDA::cudart)
elseif(Kokkos_ENABLE_HIP OR Kokkos_ENABLE_SYCL OR Kokkos_ENABLE_OPENMPTARGET)
  message(FATAL_ERROR "AMPED has no linear algebra for this GPU backend of Kokkos yet")
else()
  set(BLA_SIZEOF_INTEGER 4)  # linear_algebra_host.cpp passes 32-bit integers
  find_package(BLAS REQUIRED)
  find_package(LAPACK REQUIRED)
  set(AMPED_LINEAR_ALGEBRA_BACKEND host)
  set(AMPED_LINEAR_ALGEBRA_LIBRARIES LAPACK::LAPACK BLAS::BLAS)
endif()
