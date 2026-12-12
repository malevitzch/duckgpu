#ifndef DUCKGPU_GPU_MEMORY_H
#define DUCKGPU_GPU_MEMORY_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void *gpualloc(uint64_t size);
void *gpucalloc(uint64_t num, uint64_t size);

void *gpufree(void *gpu_ptr);
void *copy_from_gpu_to_host(void *host_ptr, void *gpu_ptr, uint64_t size);
void *copy_from_host_to_gpu(void *host_ptr, void *gpu_ptr, uint64_t size);
void *copy_from_gpu_to_gpu(void *gpu_dest_ptr, void *gpu_src_ptr,
                           uint64_t size);

#ifdef __cplusplus
}
#endif

#endif
