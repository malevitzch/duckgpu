cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(duckgpu LANGUAGES CXX CUDA)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
add_subdirectory(csrc)

find_program(DUCK_EXECUTABLE duck REQUIRED)
set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES
    "${CMAKE_CURRENT_SOURCE_DIR}/.duck_build"
)
add_custom_target(duckgpu_duck ALL
    COMMAND ${CMAKE_COMMAND} -E env
        "LIBRARY_PATH=$<TARGET_FILE_DIR:duckgpubind>:$ENV{LIBRARY_PATH}"
        "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:duckgpubind>:$ENV{LD_LIBRARY_PATH}"
        "${DUCK_EXECUTABLE}" build
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    DEPENDS duckgpubind
    USES_TERMINAL
    VERBATIM
)
