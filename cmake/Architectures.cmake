# Keep explicit architecture lists intact, including real/virtual qualifiers.
# Volta is supported by CUDA 12.x. CUDA 13 dropped offline SM70 compilation.
foreach(arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(arch MATCHES "^70(-real|-virtual)?$" AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
        message(FATAL_ERROR "Select CUDA 12.8 or 12.9 for SM70, or remove 70 from CMAKE_CUDA_ARCHITECTURES")
    endif()
    if(arch MATCHES "^120[af]?(-real|-virtual)?$" AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
        message(FATAL_ERROR "SM120 needs CUDA 12.8 or newer")
    endif()
endforeach()
if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0 AND CMAKE_CUDA_ARCHITECTURES STREQUAL "120")
    set(CMAKE_CUDA_ARCHITECTURES 120f)
endif()

# Test the pre-Ampere operator path on a more recent device. This never
# changes the driver capability or enables an unsupported instruction.
option(FASTDIT_TEST_LEGACY "Exercise the SM70/75 operator path on newer GPUs" OFF)
if(FASTDIT_TEST_LEGACY)
    add_compile_definitions(FASTDIT_TEST_LEGACY)
endif()

# Ship the requested CUDA targets with the binaries.
set(build_info "${CMAKE_CURRENT_BINARY_DIR}/BUILD.txt")
file(WRITE "${build_info}"
    "engine=${PROJECT_NAME} ${PROJECT_VERSION}\n"
    "platform=${CMAKE_SYSTEM_NAME} ${CMAKE_SYSTEM_PROCESSOR}\n"
    "compiler=${CMAKE_CUDA_COMPILER_ID} ${CMAKE_CUDA_COMPILER_VERSION}\n"
    "cuda_architectures=${CMAKE_CUDA_ARCHITECTURES}\n"
    "force_legacy_test=${FASTDIT_TEST_LEGACY}\n")
install(FILES "${build_info}" DESTINATION share/${PROJECT_NAME})
