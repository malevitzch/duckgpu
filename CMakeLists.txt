cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(duckgpu LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)
get_filename_component(
    DUCKGPU_CUDA_LIB_DIR
    "${CUDA_cudart_static_LIBRARY}"
    DIRECTORY
)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
add_subdirectory(csrc)

find_program(DUCK_EXECUTABLE duck REQUIRED)
set(EXAMPLE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/examples/basic")
set(EXAMPLE_NAME "duckgpu-example${CMAKE_EXECUTABLE_SUFFIX}")
set(EXAMPLE_SOURCE "${EXAMPLE_DIR}/.duck_build/dev/${EXAMPLE_NAME}")
set(EXAMPLE_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/${EXAMPLE_NAME}")
set(DUCKGPU_LIB_PATH
    "$<TARGET_FILE_DIR:duckgpubind>:${DUCKGPU_CUDA_LIB_DIR}"
)
set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/.duck_build"
    "${EXAMPLE_DIR}/.duck_build"
)
add_custom_target(duckgpu_duck ALL
    COMMAND ${CMAKE_COMMAND} -E env
        "LIBRARY_PATH=${DUCKGPU_LIB_PATH}:$ENV{LIBRARY_PATH}"
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:duckgpubind>:$ENV{LD_LIBRARY_PATH}"
        "${DUCK_EXECUTABLE}" build
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${EXAMPLE_SOURCE}"
        "${EXAMPLE_OUTPUT}"
    BYPRODUCTS "${EXAMPLE_OUTPUT}"
    WORKING_DIRECTORY "${EXAMPLE_DIR}"
    DEPENDS duckgpubind
    USES_TERMINAL
    VERBATIM
)
