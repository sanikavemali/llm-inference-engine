// CUDA kernels for the GPT-2 forward pass, plus their host launch wrappers (gpu.h).
//
// Vocabulary used in the comments:
//   thread  - one instance of the kernel function, with its own threadIdx
//   block   - a group of up to 1024 threads that run on one SM, can share __shared__
//             memory and can wait for each other with __syncthreads()
//   grid    - all the blocks of one launch: kernel<<<grid, block>>>(args)
//   warp    - 32 consecutive threads of a block that execute in lockstep; they can
//             exchange registers directly with __shfl_*_sync
//   coalesced - the 32 threads of a warp read 32 consecutive floats, so the hardware
//             serves them with a few wide memory transactions instead of 32
//
// Every kernel computes exactly the same math as the CPU op of the same name.

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

#include "gpu.h"
#include "gpu_check.h"

namespace gpu {
namespace {

constexpr int kElementwiseThreads = 256;  // threads per block for one-thread-per-element kernels
constexpr int kRowThreads = 256;          // threads per block for one-block-per-row kernels
constexpr int kAttnThreads = 128;         // threads per block for attention
constexpr int kMaxHeadDim = 256;
constexpr int TILE = 16;                  // matmul tile: TILE x TILE threads, TILE x TILE outputs

int ceil_div(int a, int b) { return (a + b - 1) / b; }

// =========================================================================================
// Reductions (used by layernorm, softmax, attention)
// =========================================================================================

// Sum/max over the 32 threads of a warp. Butterfly: at each step every lane adds the value
// of the lane `offset` away (lane ^ offset), so after 5 steps (16, 8, 4, 2, 1) every lane
// holds the total. No shared memory and no __syncthreads: registers are exchanged directly.
__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_xor_sync(0xffffffffu, v, offset);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    return v;
}

// Sum over the whole block, returned to EVERY thread. Two levels:
//   1. each warp reduces its 32 values with shuffles;
//   2. lane 0 of each warp writes its warp's total to shared memory, and every warp then
//      reduces those (at most 32) partial totals with shuffles again.
// Requirements: blockDim.x is a multiple of 32, and all threads of the block call it
// (it contains __syncthreads()).
__device__ float block_sum(float v) {
    __shared__ float partial[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n_warps = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();  // a previous call may still be reading `partial`
    if (lane == 0) partial[warp] = v;
    __syncthreads();  // all partial totals written before anyone reads them
    return warp_sum(lane < n_warps ? partial[lane] : 0.0f);
}

__device__ float block_max(float v) {
    __shared__ float partial[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, n_warps = blockDim.x >> 5;
    v = warp_max(v);
    __syncthreads();
    if (lane == 0) partial[warp] = v;
    __syncthreads();
    return warp_max(lane < n_warps ? partial[lane] : -INFINITY);
}

// =========================================================================================
// Elementwise kernels: one thread per element
// =========================================================================================
//
// Thread mapping: global index i = blockIdx.x * blockDim.x + threadIdx.x. With 256 threads
// per block, block 0 handles elements 0..255, block 1 handles 256..511, and so on. The last
// block may be partly past the end, hence the `if (i < n)`. Neighbouring threads touch
// neighbouring elements, so every access is coalesced.

__global__ void residual_add_kernel(float* x, const float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

__global__ void gelu_kernel(float* x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    }
}

// x is [T, C]; element i is row t = i / C, column c = i % C.
__global__ void embed_kernel(float* x, const int* tokens, const float* wte, const float* wpe, int T,
                             int pos0, int C) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * C) {
        const int t = i / C, c = i % C;
        x[i] = wte[size_t(tokens[t]) * C + c] + wpe[size_t(pos0 + t) * C + c];
    }
}

// =========================================================================================
// matmul, naive: one thread per output element
// =========================================================================================
//
// 2-D mapping: a 16x16 block of threads computes a 16x16 tile of the output.
//   column j = blockIdx.x * 16 + threadIdx.x     (x varies fastest -> adjacent threads,
//   row    i = blockIdx.y * 16 + threadIdx.y      adjacent columns)
// Thread (i, j) computes out[i][j] = b[j] + sum_k x[i][k] * W[k][j] straight from global
// memory. In a warp (16 consecutive j, 2 rows), W[k][j..j+15] is coalesced and x[i][k] is
// one value broadcast to 16 threads. But every thread re-reads its whole row of x and
// column of W: 2*K global loads per output, with no reuse between threads.

__global__ void matmul_naive_kernel(float* out, const float* x, const float* W, const float* b,
                                    int M, int K, int N) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= M || j >= N) return;  // fine here: this kernel has no __syncthreads()
    float acc = b ? b[j] : 0.0f;
    const float* xi = x + size_t(i) * K;
    for (int k = 0; k < K; ++k) acc += xi[k] * W[size_t(k) * N + j];
    out[size_t(i) * N + j] = acc;
}

// matvec launch (gpu::matvec) reuses this kernel with blockDim = (256, 1): block (bx, i)
// computes out[i][bx*256 .. bx*256+255]. All 256 threads of a block share row i, so x[i][k]
// is one broadcast value and W[k][j..j+255] is 256 consecutive floats (fully coalesced), and
// for M == 1 no thread is idle.

// =========================================================================================
// matmul, tiled: shared-memory tiles
// =========================================================================================
//
// Same output mapping as the naive kernel (thread (ty, tx) of block (by, bx) owns
// out[by*16 + ty][bx*16 + tx]), but K is walked in steps of TILE = 16:
//
//   for each k-tile k0 = 0, 16, 32, ...:
//     1. every thread loads ONE element of x and ONE element of W into shared memory:
//          xs[ty][tx] = x[row][k0 + tx]       (the block's 16 rows x 16 k's of x)
//          ws[ty][tx] = W[k0 + ty][col]       (16 k's x the block's 16 columns of W)
//     2. __syncthreads()  - both tiles are complete
//     3. every thread does 16 multiply-adds reading only shared memory:
//          acc += xs[ty][kk] * ws[kk][tx]    for kk = 0..15
//     4. __syncthreads()  - nobody overwrites a tile another thread is still reading
//
// Each value fetched from global memory is now used by 16 threads (xs[ty][kk] by the 16
// threads of row ty, ws[kk][tx] by the 16 threads of column tx), so global loads drop
// from 2*K per output to 2*K/16. Out-of-range rows/columns load 0 and skip the final
// store, but they still take part in every __syncthreads().

__global__ void matmul_tiled_kernel(float* out, const float* x, const float* W, const float* b,
                                    int M, int K, int N) {
    __shared__ float xs[TILE][TILE];
    __shared__ float ws[TILE][TILE];
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        const int kx = k0 + tx;  // column of x this thread loads
        const int kw = k0 + ty;  // row of W this thread loads
        xs[ty][tx] = (row < M && kx < K) ? x[size_t(row) * K + kx] : 0.0f;
        ws[ty][tx] = (kw < K && col < N) ? W[size_t(kw) * N + col] : 0.0f;
        __syncthreads();
        for (int kk = 0; kk < TILE; ++kk) acc += xs[ty][kk] * ws[kk][tx];
        __syncthreads();
    }
    if (row < M && col < N) out[size_t(row) * N + col] = acc + (b ? b[col] : 0.0f);
}

// =========================================================================================
// Row kernels: one block per row
// =========================================================================================
//
// Mapping: block r owns row r. Its 256 threads stride across the row: thread t handles
// columns t, t+256, t+512, ... (for N = 768, 3 each). Consecutive threads read consecutive
// columns, so loads are coalesced. Row statistics (mean, variance, max, sum) need values
// from every thread, so they go through block_sum / block_max.

__global__ void layernorm_kernel(float* out, const float* x, const float* gamma, const float* beta,
                                 int N, float eps) {
    const float* xr = x + size_t(blockIdx.x) * N;
    float* orow = out + size_t(blockIdx.x) * N;

    float s = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) s += xr[j];
    const float mean = block_sum(s) / N;

    float sq = 0.0f;  // second pass over the row: sum of squared deviations
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        const float d = xr[j] - mean;
        sq += d * d;
    }
    const float rstd = rsqrtf(block_sum(sq) / N + eps);

    // Each thread rewrites only the columns it read itself, so out == x is safe.
    for (int j = threadIdx.x; j < N; j += blockDim.x) orow[j] = (xr[j] - mean) * rstd * gamma[j] + beta[j];
}

__global__ void softmax_kernel(float* out, const float* x, int N) {
    const float* xr = x + size_t(blockIdx.x) * N;
    float* orow = out + size_t(blockIdx.x) * N;

    float m = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) m = fmaxf(m, xr[j]);
    m = block_max(m);

    float s = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        const float e = expf(xr[j] - m);
        orow[j] = e;
        s += e;
    }
    const float inv = 1.0f / block_sum(s);
    for (int j = threadIdx.x; j < N; j += blockDim.x) orow[j] *= inv;
}

// =========================================================================================
// Causal attention: one block per (query, head)
// =========================================================================================
//
// Grid = (T, n_head): block (i, h) computes head h's output for query i, at absolute
// position p = pos0 + i, which may attend to keys 0..p (the causal mask is just the loop
// bound). 128 threads per block:
//   0. copy q_i (head h's head_dim values) into shared memory: every thread reads it many times
//   1. scores: one thread per KEY. Thread t computes keys t, t+128, ...:
//        scores[j] = dot(q, k_j) / sqrt(head_dim), kept in shared memory, then a block-wide
//        max over all scores
//   2. scores[j] = exp(scores[j] - max), and a block-wide sum
//   3. output: one thread per OUTPUT DIMENSION d (64 of the 128 threads for GPT-2):
//        out[d] = sum_j scores[j] * v_j[d] / sum.  Consecutive threads read consecutive d of
//        the same v_j, so the V reads are coalesced.
// The whole score row lives in shared memory (4 KB for 1024 keys), so a context is at most
// kMaxKeys long.

__global__ void attention_kernel(float* out, const float* q, int q_stride, const float* K,
                                 const float* V, int kv_stride, int pos0, int head_dim, int C,
                                 float scale) {
    __shared__ float scores[kMaxKeys];
    __shared__ float qs[kMaxHeadDim];
    const int i = blockIdx.x, h = blockIdx.y;
    const int n_keys = pos0 + i + 1;
    const int hoff = h * head_dim;

    const float* qi = q + size_t(i) * q_stride + hoff;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) qs[d] = qi[d];
    __syncthreads();

    float m = -INFINITY;
    for (int j = threadIdx.x; j < n_keys; j += blockDim.x) {
        const float* kj = K + size_t(j) * kv_stride + hoff;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += qs[d] * kj[d];
        dot *= scale;
        scores[j] = dot;
        m = fmaxf(m, dot);
    }
    m = block_max(m);

    float s = 0.0f;
    for (int j = threadIdx.x; j < n_keys; j += blockDim.x) {
        const float e = expf(scores[j] - m);
        scores[j] = e;
        s += e;
    }
    // block_sum contains __syncthreads(), so after it every scores[j] is visible to all threads.
    const float inv = 1.0f / block_sum(s);

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < n_keys; ++j) acc += scores[j] * V[size_t(j) * kv_stride + hoff + d];
        out[size_t(i) * C + hoff + d] = acc * inv;
    }
}

void check_dims(bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(std::string("gpu: bad arguments to ") + what);
}

}  // namespace

// =========================================================================================
// Launch wrappers
// =========================================================================================

void matmul_naive(float* out, const float* x, const float* W, const float* b, int M, int K, int N) {
    check_dims(M > 0 && K > 0 && N > 0 && M <= 65535 * 16, "matmul_naive");
    const dim3 block(16, 16);
    const dim3 grid(ceil_div(N, 16), ceil_div(M, 16));
    matmul_naive_kernel<<<grid, block>>>(out, x, W, b, M, K, N);
    CUDA_CHECK_LAUNCH();
}

void matvec(float* out, const float* x, const float* W, const float* b, int M, int K, int N) {
    check_dims(M > 0 && K > 0 && N > 0 && M <= 65535, "matvec");
    constexpr int kThreads = 256;
    const dim3 block(kThreads, 1);
    const dim3 grid(ceil_div(N, kThreads), M);
    matmul_naive_kernel<<<grid, block>>>(out, x, W, b, M, K, N);
    CUDA_CHECK_LAUNCH();
}

void matmul_tiled(float* out, const float* x, const float* W, const float* b, int M, int K, int N) {
    check_dims(M > 0 && K > 0 && N > 0 && M <= 65535 * TILE, "matmul_tiled");
    const dim3 block(TILE, TILE);
    const dim3 grid(ceil_div(N, TILE), ceil_div(M, TILE));
    matmul_tiled_kernel<<<grid, block>>>(out, x, W, b, M, K, N);
    CUDA_CHECK_LAUNCH();
}

void layernorm(float* out, const float* x, const float* gamma, const float* beta, int M, int N,
               float eps) {
    check_dims(M > 0 && N > 0, "layernorm");
    layernorm_kernel<<<M, kRowThreads>>>(out, x, gamma, beta, N, eps);
    CUDA_CHECK_LAUNCH();
}

void gelu(float* x, int n) {
    if (n <= 0) return;
    gelu_kernel<<<ceil_div(n, kElementwiseThreads), kElementwiseThreads>>>(x, n);
    CUDA_CHECK_LAUNCH();
}

void softmax(float* out, const float* x, int M, int N) {
    check_dims(M > 0 && N > 0, "softmax");
    softmax_kernel<<<M, kRowThreads>>>(out, x, N);
    CUDA_CHECK_LAUNCH();
}

void attention(float* out, const float* q, int q_stride, const float* K, const float* V,
               int kv_stride, int T, int pos0, int n_head, int head_dim) {
    check_dims(T > 0 && pos0 >= 0 && n_head > 0 && n_head <= 65535 && head_dim > 0 &&
                   head_dim <= kMaxHeadDim && pos0 + T <= kMaxKeys,
               "attention");
    const dim3 grid(T, n_head);
    attention_kernel<<<grid, kAttnThreads>>>(out, q, q_stride, K, V, kv_stride, pos0, head_dim,
                                             n_head * head_dim, 1.0f / std::sqrt(float(head_dim)));
    CUDA_CHECK_LAUNCH();
}

void residual_add(float* x, const float* y, int n) {
    if (n <= 0) return;
    residual_add_kernel<<<ceil_div(n, kElementwiseThreads), kElementwiseThreads>>>(x, y, n);
    CUDA_CHECK_LAUNCH();
}

void embed(float* x, const int* tokens, const float* wte, const float* wpe, int T, int pos0, int C) {
    check_dims(T > 0 && C > 0 && pos0 >= 0, "embed");
    embed_kernel<<<ceil_div(T * C, kElementwiseThreads), kElementwiseThreads>>>(x, tokens, wte, wpe,
                                                                               T, pos0, C);
    CUDA_CHECK_LAUNCH();
}

}  // namespace gpu
