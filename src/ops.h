#pragma once

// CPU math ops for the GPT-2 forward pass: YOU write this file.
//
// tests/test_ops.cpp is written against the signatures below. If you change
// them, update the test to match.
//
// Conventions:
//   - All matrices are float32, row-major, contiguous.
//   - "rows" = M, "row length" = N. Row-wise ops act on each row independently.
//   - Unless noted, out may equal x (in-place). matmul must NOT alias.
//
//   // y[M,N] = x[M,K] @ W[K,N] + b[N]
//   // W is stored [in, out] = [K, N], as exported from HF's Conv1D.
//   // b may be nullptr (no bias). out must not overlap x or W.
//   void matmul(float* out, const float* x, const float* W, const float* b,
//               int M, int K, int N);
//
//   // Per row of x[M,N]: normalize to mean 0 / variance 1 (biased variance,
//   // divide by N), then scale by gamma[N] and shift by beta[N].
//   // GPT-2 uses eps = 1e-5.
//   void layernorm(float* out, const float* x, const float* gamma,
//                  const float* beta, int M, int N, float eps = 1e-5f);
//
//   // Elementwise over n values, tanh approximation:
//   //   0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
//   void gelu(float* out, const float* x, int n);
//
//   // Per row of x[M,N]: out = exp(x - max) / sum(exp(x - max)).
//   // Must handle large values (1000+) and -INFINITY entries (masked positions).
//   void softmax(float* out, const float* x, int M, int N);
void matmul(float* out, const float* x, const float* W, const float* b,
            int M, int K, int N);

void layernorm(float* out, const float* x, const float* gamma,
               const float* beta, int M, int N, float eps = 1e-5f);

void gelu(float* out, const float* x, int n);

void softmax(float* out, const float* x, int M, int N);