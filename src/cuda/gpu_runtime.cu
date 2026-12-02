// Device management and memory: thin, error-checked wrappers over the CUDA runtime.

#include <cuda_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>

#include "gpu.h"
#include "gpu_check.h"

namespace gpu {

bool available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

std::string device_name() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp p;
    CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
    char buf[512];
    std::snprintf(buf, sizeof buf, "%s (sm_%d%d, %.1f GB)", p.name, p.major, p.minor,
                  double(p.totalGlobalMem) / 1e9);
    return buf;
}

void synchronize() { CUDA_CHECK(cudaDeviceSynchronize()); }

void* alloc_bytes(size_t bytes) {
    void* p = nullptr;
    if (bytes) CUDA_CHECK(cudaMalloc(&p, bytes));
    return p;
}

void free_bytes(void* p) {
    if (p) cudaFree(p);  // no throw: called from destructors
}

void upload(void* dst, const void* src, size_t bytes) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

void download(void* dst, const void* src, size_t bytes) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

void copy_d2d(void* dst, const void* src, size_t bytes) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
}

void copy_2d_d2d(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t row_bytes,
                 size_t rows) {
    CUDA_CHECK(cudaMemcpy2D(dst, dst_pitch, src, src_pitch, row_bytes, rows, cudaMemcpyDeviceToDevice));
}

}  // namespace gpu
