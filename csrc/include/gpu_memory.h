#include <stddef.h>
void *gpualloc(size_t size);
void *gpucalloc(size_t num, size_t size);

void *gpufree(void *gpu_ptr);
void *copy_from_gpu_to_host(void *host_ptr, void *gpu_ptr, size_t size);
void *copy_from_host_to_gpu(void *host_ptr, void *gpu_ptr, size_t size);
void *copy_from_gpu_to_gpu(void *gpu_dest_ptr, void *gpu_src_ptr, size_t size);
