add_library(duckgpubind SHARED cuda/gpu_memory.cu)
target_include_directories(duckgpubind PUBLIC include/)
