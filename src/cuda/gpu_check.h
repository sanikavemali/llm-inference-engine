#pragma once

// Error checking for CUDA runtime calls and kernel launches (for .cu files only).

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t err_ = (call);                                                           \
        if (err_ != cudaSuccess)                                                             \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err_) + \
                                     " at " + __FILE__ + ":" + std::to_string(__LINE__) +     \
                                     " in " #call);                                          \
    } while (0)

// After a <<<...>>> launch: catches bad launch configurations immediately. (Errors that
// happen while the kernel runs show up at the next synchronizing call.)
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())
