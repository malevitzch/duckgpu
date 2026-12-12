#include "gpu_memory.h"
#include <cuda_runtime.h>

void *gpualloc(uint64_t size) {
    if (size > SIZE_MAX) {
        return nullptr;
    }
    void *ptr;
    cudaError_t err = cudaMalloc(&ptr, size);
    if (err != cudaSuccess) {
        return nullptr;
    }
    return ptr;
}

void *gpucalloc(uint64_t num, uint64_t size) {
    if (size != 0 && num > SIZE_MAX / size) {
        return nullptr;
    }
    uint64_t total = num * size;
    void *ptr = gpualloc(total);
    if (!ptr) {
        return nullptr;
    }
    cudaError_t err = cudaMemset(ptr, 0, total);
    if (err != cudaSuccess) {
        cudaFree(ptr);
        return nullptr;
    }
    return ptr;
}

bool gpufree(void *gpu_ptr) {
    cudaError_t err = cudaFree(gpu_ptr);
    return err == cudaSuccess;
}

bool copy_from_gpu_to_host(void *host_ptr, void *gpu_ptr, uint64_t size) {
    if (size > SIZE_MAX) {
        return false;
    }
    return cudaMemcpy(host_ptr, gpu_ptr, size, cudaMemcpyDeviceToHost) ==
           cudaSuccess;
}

bool copy_from_host_to_gpu(void *host_ptr, void *gpu_ptr, uint64_t size) {
    if (size > SIZE_MAX) {
        return false;
    }
    return cudaMemcpy(gpu_ptr, host_ptr, size, cudaMemcpyHostToDevice) ==
           cudaSuccess;
}

bool copy_from_gpu_to_gpu(void *gpu_dest_ptr, void *gpu_src_ptr,
                          uint64_t size) {
    if (size > SIZE_MAX) {
        return false;
    }
    return cudaMemcpy(gpu_dest_ptr, gpu_src_ptr, size,
                      cudaMemcpyDeviceToDevice) == cudaSuccess;
}
