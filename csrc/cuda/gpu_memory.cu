#include "gpu_memory.h"
#include <cuda_runtime.h>

void *gpualloc(uint64_t size) {
    void *ptr;
    cudaError_t err = cudaMalloc(&ptr, size);
    if (err != cudaSuccess) {
        return nullptr;
    }
    return ptr;
}

// For no we are assuming nobody overflows this
// TODO: Add overflow check
void *gpucalloc(uint64_t num, uint64_t size) {
    void *ptr = gpualloc(size);
    if (!ptr) {
        return nullptr;
    }
    cudaError_t err = cudaMemset(ptr, 0, num * size);
    if (err != cudaSuccess) {
        cudaFree(ptr);
        return nullptr;
    }
    return ptr;
}

void *gpufree(void *gpu_ptr) {
    cudaError_t err = cudaFree(gpu_ptr);
    if (err != cudaSuccess) {
        return nullptr;
    }
    return nullptr;
}