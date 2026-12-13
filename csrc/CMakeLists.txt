add_library(duckgpubind STATIC cuda/gpu_memory.cu)
set_target_properties(duckgpubind PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
target_include_directories(duckgpubind PUBLIC include/)
