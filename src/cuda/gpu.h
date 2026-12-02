#pragma once

// Host-side interface to the GPU: memory management and kernel launches.
//
// This header has no CUDA types, so plain C++ files (the GPU model, tests, CLI) can use
// it without nvcc. Everything is implemented in gpu_runtime.cu and kernels.cu.
//
// "Device pointers" below are addresses in GPU memory. The host must never dereference
// them; move data with upload()/download().
//
// Kernels are launched asynchronously on the default stream, so consecutive launches run
// in order on the GPU while the CPU moves on. download() and synchronize() wait for all
// previously launched work. Every launch is checked for errors (throws std::runtime_error).

#include <cstddef>
#include <string>
#include <utility>

namespace gpu {

// ---- device and memory ------------------------------------------------------------------

bool available();             // at least one CUDA device
std::string device_name();    // e.g. "Tesla T4 (sm_75, 15.8 GB)"
void synchronize();           // wait for all launched work, then check for errors

void* alloc_bytes(size_t bytes);  // cudaMalloc; throws on failure
void free_bytes(void* p);
void upload(void* dst_dev, const void* src_host, size_t bytes);
void download(void* dst_host, const void* src_dev, size_t bytes);  // waits for prior work
void copy_d2d(void* dst_dev, const void* src_dev, size_t bytes);
// Copy `rows` rows of `row_bytes` each between device buffers with different row pitches
// (used to append K/V rows from the qkv buffer to the KV cache).
void copy_2d_d2d(void* dst_dev, size_t dst_pitch, const void* src_dev, size_t src_pitch,
                 size_t row_bytes, size_t rows);

// Owning device array (RAII). Movable, not copyable.
template <class T>
class DeviceArray {
public:
    DeviceArray() = default;
    explicit DeviceArray(size_t n) : n_(n), p_(n ? static_cast<T*>(alloc_bytes(n * sizeof(T))) : nullptr) {}
    ~DeviceArray() { free_bytes(p_); }
    DeviceArray(DeviceArray&& o) noexcept : n_(o.n_), p_(o.p_) { o.n_ = 0; o.p_ = nullptr; }
    DeviceArray& operator=(DeviceArray&& o) noexcept {
        std::swap(n_, o.n_);
        std::swap(p_, o.p_);
        return *this;
    }
    DeviceArray(const DeviceArray&) = delete;
    DeviceArray& operator=(const DeviceArray&) = delete;

    T* get() const { return p_; }
    size_t size() const { return n_; }
    void upload(const T* host, size_t n) { gpu::upload(p_, host, n * sizeof(T)); }
    void download(T* host, size_t n) const { gpu::download(host, p_, n * sizeof(T)); }

private:
    size_t n_ = 0;
    T* p_ = nullptr;
};

// ---- kernels (all pointers are device pointers; float32, row-major) -------------------
// Same math and layouts as the CPU ops in ops.h / attention.h / ops_fast.h.

// y[M,N] = x[M,K] @ W[K,N] + b[N] (b may be nullptr). One thread per output element,
// reading straight from global memory.
void matmul_naive(float* out, const float* x, const float* W, const float* b, int M, int K, int N);

// Same kernel as matmul_naive, launched with 1-D blocks of 256 threads along N (one thread
// per output column, grid.y = rows). For M == 1 (decode) every thread has work, whereas the
// 16x16 launch leaves 15 of every 16 threads without a row. Requires M <= 65535.
void matvec(float* out, const float* x, const float* W, const float* b, int M, int K, int N);

// Same result, shared-memory tiled: each 16x16 thread block stages 16x16 tiles of x and W
// in shared memory, so each value loaded from global memory is reused 16 times.
void matmul_tiled(float* out, const float* x, const float* W, const float* b, int M, int K, int N);

// Per row of x[M,N]: (x - mean) / sqrt(var + eps) * gamma + beta. One block per row.
void layernorm(float* out, const float* x, const float* gamma, const float* beta, int M, int N,
               float eps = 1e-5f);

// In place, tanh approximation. One thread per element.
void gelu(float* x, int n);

// Per row of x[M,N]: exp(x - max) / sum. One block per row. out may equal x.
void softmax(float* out, const float* x, int M, int N);

// Causal multi-head attention for T queries at absolute positions pos0..pos0+T-1 against
// keys/values 0..pos0+T-1 (same contract as attention_fast in ops_fast.h):
//   q [T, q_stride], K/V [pos0+T, kv_stride], head h at columns h*head_dim; out [T, C].
// One block per (query, head). Requires pos0 + T <= kMaxKeys.
constexpr int kMaxKeys = 1024;
void attention(float* out, const float* q, int q_stride, const float* K, const float* V,
               int kv_stride, int T, int pos0, int n_head, int head_dim);

// x[i] += y[i]. One thread per element.
void residual_add(float* x, const float* y, int n);

// x[t, :] = wte[tokens[t], :] + wpe[pos0 + t, :]. tokens is a device array of T ints.
void embed(float* x, const int* tokens, const float* wte, const float* wpe, int T, int pos0, int C);

}  // namespace gpu
