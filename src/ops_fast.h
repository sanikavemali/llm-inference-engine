#pragma once

// Optimized CPU kernels. Same math and memory layouts as ops.h / attention.h;
// the hand-written versions there remain the reference (--naive).

#include "threadpool.h"

// y[M,N] = x[M,K] @ W[K,N] + b[N] (b may be nullptr), parallel over blocks of output columns.
void matmul_fast(ThreadPool& pool, float* out, const float* x, const float* W, const float* b,
                 int M, int K, int N);

// Causal multi-head attention for T query rows at absolute positions pos0..pos0+T-1.
//   q:    [T, q_stride], head h at columns h*head_dim
//   K, V: [pos0+T, kv_stride] (head h at columns h*head_dim): either the KV cache
//         (kv_stride = C) or the k/v parts of qkv itself (kv_stride = 3C, pos0 = 0)
//   out:  [T, C]
// Parallel over (head, query row) pairs.
void attention_fast(ThreadPool& pool, float* out, const float* q, int q_stride, const float* K,
                    const float* V, int kv_stride, int T, int pos0, int n_head, int head_dim);
