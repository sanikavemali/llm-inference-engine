#pragma once

// Optimized CPU kernels. Same math and memory layouts as ops.h / attention.h;
// the hand-written versions there remain the reference (--naive).

#include "threadpool.h"

// y[M,N] = x[M,K] @ W[K,N] + b[N] (b may be nullptr).
//   M <= 4 (decode): K is split across tasks (each streams a contiguous slab of W), then reduced.
//   larger M (prefill): 2-D output tiles; with simd, a 4x16 register-blocked NEON micro-kernel.
// simd = false keeps the scalar loops (the compiler may still auto-vectorize them).
void matmul_fast(ThreadPool& pool, float* out, const float* x, const float* W, const float* b,
                 int M, int K, int N, bool simd = true);

// True if this build has the NEON kernels (arm64); otherwise simd falls back to scalar.
bool matmul_has_simd();

// Causal multi-head attention for T query rows at absolute positions pos0..pos0+T-1.
//   q:    [T, q_stride], head h at columns h*head_dim
//   K, V: [pos0+T, kv_stride] (head h at columns h*head_dim): either the KV cache
//         (kv_stride = C) or the k/v parts of qkv itself (kv_stride = 3C, pos0 = 0)
//   out:  [T, C]
// Parallel over (head, query row) pairs.
void attention_fast(ThreadPool& pool, float* out, const float* q, int q_stride, const float* K,
                    const float* V, int kv_stride, int T, int pos0, int n_head, int head_dim);

// Tied LM head for one row: out[v] = dot(h, wte[v]) for v in [0, V); wte is [V, C].
// Parallel over chunks of contiguous vocab rows; with simd, NEON dot products 4 rows at a time.
void lm_head_fast(ThreadPool& pool, const float* h, const float* wte, float* out, int C, int V,
                  bool simd = true);

// In-place GELU (tanh approximation) over n values, parallel over chunks; bit-identical to gelu().
void gelu_fast(ThreadPool& pool, float* x, int n);
