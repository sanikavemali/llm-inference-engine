#include "ops_fast.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

constexpr int kColBlock = 64;  // output columns per matmul task

// One task: columns [j0, j1) of every output row, i-k-j order.
void matmul_block(float* out, const float* x, const float* W, const float* b, int M, int K, int N,
                  int j0, int j1) {
    for (int i = 0; i < M; ++i) {
        float* o = out + size_t(i) * N;
        for (int j = j0; j < j1; ++j) o[j] = b ? b[j] : 0.0f;
        const float* xi = x + size_t(i) * K;
        for (int k = 0; k < K; ++k) {
            const float xik = xi[k];
            const float* w = W + size_t(k) * N;
            for (int j = j0; j < j1; ++j) o[j] += xik * w[j];
        }
    }
}

// Few rows (decode): split K so each task streams a CONTIGUOUS slab of W rows
// [k0, k1) x N, the access pattern that gets full memory bandwidth, into its own
// partial output. Then a parallel reduction adds the partials and the bias.
constexpr int kSmallM = 4;
constexpr int kReduceBlock = 256;

void matmul_ksplit(ThreadPool& pool, float* out, const float* x, const float* W, const float* b,
                   int M, int K, int N) {
    const int n_parts = std::min(K, 2 * pool.size());
    thread_local std::vector<float> partial;  // [n_parts][M][N], owned by the calling thread
    partial.resize(size_t(n_parts) * M * N);
    float* part = partial.data();

    pool.parallel_for(n_parts, [&](int t) {
        const int k0 = int(int64_t(K) * t / n_parts), k1 = int(int64_t(K) * (t + 1) / n_parts);
        for (int i = 0; i < M; ++i) {
            float* acc = part + (size_t(t) * M + i) * N;
            for (int j = 0; j < N; ++j) acc[j] = 0.0f;
            const float* xi = x + size_t(i) * K;
            for (int k = k0; k < k1; ++k) {
                const float xik = xi[k];
                const float* w = W + size_t(k) * N;
                for (int j = 0; j < N; ++j) acc[j] += xik * w[j];
            }
        }
    });

    const int n_blocks = (N + kReduceBlock - 1) / kReduceBlock;
    pool.parallel_for(M * n_blocks, [&](int task) {
        const int i = task / n_blocks, j0 = (task % n_blocks) * kReduceBlock;
        const int j1 = std::min(N, j0 + kReduceBlock);
        float* o = out + size_t(i) * N;
        for (int j = j0; j < j1; ++j) o[j] = b ? b[j] : 0.0f;
        for (int t = 0; t < n_parts; ++t) {
            const float* acc = part + (size_t(t) * M + i) * N;
            for (int j = j0; j < j1; ++j) o[j] += acc[j];
        }
    });
}

}  // namespace

void matmul_fast(ThreadPool& pool, float* out, const float* x, const float* W, const float* b,
                 int M, int K, int N) {
    if (M <= kSmallM) {
        matmul_ksplit(pool, out, x, W, b, M, K, N);
        return;
    }
    const int n_blocks = (N + kColBlock - 1) / kColBlock;
    pool.parallel_for(n_blocks, [&](int t) {
        const int j0 = t * kColBlock, j1 = std::min(N, j0 + kColBlock);
        matmul_block(out, x, W, b, M, K, N, j0, j1);
    });
}

void attention_fast(ThreadPool& pool, float* out, const float* q, int q_stride, const float* K,
                    const float* V, int kv_stride, int T, int pos0, int n_head, int head_dim) {
    const int C = n_head * head_dim;
    const float scale = 1.0f / std::sqrt(float(head_dim));
    const int n_keys_max = pos0 + T;

    pool.parallel_for(n_head * T, [&](int task) {
        const int h = task / T, i = task % T;
        const int p = pos0 + i;  // absolute position: attends to keys 0..p
        thread_local std::vector<float> scores;
        if (int(scores.size()) < n_keys_max) scores.resize(n_keys_max);

        const float* qi = q + size_t(i) * q_stride + h * head_dim;
        float mx = -INFINITY;
        for (int j = 0; j <= p; ++j) {
            const float* kj = K + size_t(j) * kv_stride + h * head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) dot += qi[d] * kj[d];
            scores[j] = dot * scale;
            mx = std::max(mx, scores[j]);
        }
        float sum = 0.0f;
        for (int j = 0; j <= p; ++j) {
            scores[j] = std::exp(scores[j] - mx);
            sum += scores[j];
        }
        const float inv = 1.0f / sum;

        float* o = out + size_t(i) * C + h * head_dim;
        for (int d = 0; d < head_dim; ++d) o[d] = 0.0f;
        for (int j = 0; j <= p; ++j) {
            const float* vj = V + size_t(j) * kv_stride + h * head_dim;
            const float w = scores[j] * inv;
            for (int d = 0; d < head_dim; ++d) o[d] += w * vj[d];
        }
    });
}
