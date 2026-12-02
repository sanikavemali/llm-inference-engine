#include "ops.h"
#include "profile.h"
#include <cmath>

// ---------------------------------------------------------------------------
// matmul: y[M,N] = x[M,K] @ W[K,N] + b[N]
// i-k-j loop order: the inner loop walks a row of W and a row of out in order,
// which is cache-friendly and lets the compiler vectorize it.
// ---------------------------------------------------------------------------
void matmul(float* out, const float* x, const float* W, const float* b,
            int M, int K, int N) {
    for (int i = 0; i < M; ++i) {
        float* out_row = out + i * N;

        // start each output row as the bias (or zeros)
        for (int j = 0; j < N; ++j) {
            out_row[j] = (b != nullptr) ? b[j] : 0.0f;
        }

        // add x[i][k] * (row k of W) for every k
        for (int k = 0; k < K; ++k) {
            float xik = x[i * K + k];
            const float* W_row = W + k * N;
            for (int j = 0; j < N; ++j) {
                out_row[j] += xik * W_row[j];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// layernorm: per row, normalize to mean 0 / variance 1, then scale and shift.
// ---------------------------------------------------------------------------
void layernorm(float* out, const float* x, const float* gamma,
               const float* beta, int M, int N, float eps) {
    for (int r = 0; r < M; ++r) {
        const float* xr = x + r * N;
        float* outr = out + r * N;

        // pass 1: mean
        double sum = 0.0;
        for (int j = 0; j < N; ++j) sum += xr[j];
        double mean = sum / N;

        // pass 2: variance (divide by N, not N-1)
        double sq = 0.0;
        for (int j = 0; j < N; ++j) {
            double d = xr[j] - mean;
            sq += d * d;
        }
        double var = sq / N;
        float rstd = static_cast<float>(1.0 / std::sqrt(var + eps));
        float m = static_cast<float>(mean);

        // pass 3: normalize, scale, shift (safe in-place: stats are already done)
        for (int j = 0; j < N; ++j) {
            outr[j] = (xr[j] - m) * rstd * gamma[j] + beta[j];
        }
    }
}

// ---------------------------------------------------------------------------
// gelu (tanh approximation, as used by GPT-2):
//   0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
// ---------------------------------------------------------------------------
void gelu(float* out, const float* x, int n) {
    const float c = 0.7978845608f;   // sqrt(2 / pi)
    for (int i = 0; i < n; ++i) {
        float v = x[i];              // read before writing -> in-place safe
        out[i] = 0.5f * v * (1.0f + std::tanh(c * (v + 0.044715f * v * v * v)));
    }
}

// ---------------------------------------------------------------------------
// softmax: per row, exp(x - max) / sum(exp(x - max)).
// Subtracting the max prevents overflow; -inf entries become exactly 0.
// ---------------------------------------------------------------------------
void softmax(float* out, const float* x, int M, int N) {
    PROF_SCOPE(Softmax);  // benchmark timing only (src/profile.h); no effect unless enabled
    for (int r = 0; r < M; ++r) {
        const float* xr = x + r * N;
        float* outr = out + r * N;

        // 1. row max (start at -inf, not 0, because rows can be all negative)
        float m = -INFINITY;
        for (int j = 0; j < N; ++j) {
            if (xr[j] > m) m = xr[j];
        }

        // 2. exponentiate and sum
        float s = 0.0f;
        for (int j = 0; j < N; ++j) {
            float e = std::exp(xr[j] - m);
            outr[j] = e;
            s += e;
        }

        // 3. normalize
        float inv = 1.0f / s;
        for (int j = 0; j < N; ++j) {
            outr[j] *= inv;
        }
    }
}