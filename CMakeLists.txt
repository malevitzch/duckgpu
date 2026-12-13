cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(duckgpu LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
get_filename_component(DUCKGPU_CUDA_LIB_DIR "${CUDA_cudart_static_LIBRARY}" DIRECTORY)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
add_subdirectory(csrc)

find_program(DUCK_EXECUTABLE duck REQUIRED)
set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/.duck_build"
    "${CMAKE_CURRENT_SOURCE_DIR}/examples/basic/.duck_build"
)
add_custom_target(duckgpu_duck ALL
    COMMAND ${CMAKE_COMMAND} -E env
        "LIBRARY_PATH=$<TARGET_FILE_DIR:duckgpubind>:${DUCKGPU_CUDA_LIB_DIR}:$ENV{LIBRARY_PATH}"
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:duckgpubind>:$ENV{LD_LIBRARY_PATH}"
        "${DUCK_EXECUTABLE}" build
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/examples/basic/.duck_build/dev/duckgpu-example${CMAKE_EXECUTABLE_SUFFIX}"
        "${CMAKE_CURRENT_BINARY_DIR}/duckgpu-example${CMAKE_EXECUTABLE_SUFFIX}"
    BYPRODUCTS "${CMAKE_CURRENT_BINARY_DIR}/duckgpu-example${CMAKE_EXECUTABLE_SUFFIX}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/examples/basic"
    DEPENDS duckgpubind
    USES_TERMINAL
    VERBATIM
)
