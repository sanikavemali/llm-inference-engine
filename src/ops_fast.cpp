#include "ops_fast.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {

// =====================================================================================
// Scalar kernels (step 1): the hand-written loop order, just split across threads.
// =====================================================================================

// Rows [r0, r1) x columns [c0, c1) of the output, i-k-j order.
void block_scalar(float* out, const float* x, const float* W, const float* b, int K, int N, int r0,
                  int r1, int c0, int c1) {
    for (int i = r0; i < r1; ++i) {
        float* o = out + size_t(i) * N;
        for (int j = c0; j < c1; ++j) o[j] = b ? b[j] : 0.0f;
        const float* xi = x + size_t(i) * K;
        for (int k = 0; k < K; ++k) {
            const float xik = xi[k];
            const float* w = W + size_t(k) * N;
            for (int j = c0; j < c1; ++j) o[j] += xik * w[j];
        }
    }
}

// acc[0..N) = sum over k in [k0, k1) of xi[k] * W[k, :]
void partial_scalar(float* acc, const float* xi, const float* W, int k0, int k1, int N) {
    for (int j = 0; j < N; ++j) acc[j] = 0.0f;
    for (int k = k0; k < k1; ++k) {
        const float xik = xi[k];
        const float* w = W + size_t(k) * N;
        for (int j = 0; j < N; ++j) acc[j] += xik * w[j];
    }
}

// =====================================================================================
// NEON kernels (step 2): register blocking.
// =====================================================================================
#if defined(__ARM_NEON)

// Micro-kernel: an MR x 16 output tile held in MR*4 NEON registers for the whole K
// loop. Each k loads 16 floats of W (4 vectors) once and uses them for MR rows:
// MR*4 FMAs per 4 vector loads, and no loads/stores of the output inside the loop.
template <int MR>
inline void tile_neon(float* out, const float* x, const float* W, const float* b, int K, int N,
                      int i0, int j0) {
    float32x4_t acc[MR][4];
    for (int c = 0; c < 4; ++c) {
        const float32x4_t init = b ? vld1q_f32(b + j0 + 4 * c) : vdupq_n_f32(0.0f);
        for (int r = 0; r < MR; ++r) acc[r][c] = init;
    }
    const float* xr[MR];
    for (int r = 0; r < MR; ++r) xr[r] = x + size_t(i0 + r) * K;
    const float* w = W + j0;
    for (int k = 0; k < K; ++k, w += N) {
        const float32x4_t w0 = vld1q_f32(w), w1 = vld1q_f32(w + 4), w2 = vld1q_f32(w + 8),
                          w3 = vld1q_f32(w + 12);
        for (int r = 0; r < MR; ++r) {
            const float xv = xr[r][k];
            acc[r][0] = vfmaq_n_f32(acc[r][0], w0, xv);
            acc[r][1] = vfmaq_n_f32(acc[r][1], w1, xv);
            acc[r][2] = vfmaq_n_f32(acc[r][2], w2, xv);
            acc[r][3] = vfmaq_n_f32(acc[r][3], w3, xv);
        }
    }
    for (int r = 0; r < MR; ++r) {
        float* o = out + size_t(i0 + r) * N + j0;
        for (int c = 0; c < 4; ++c) vst1q_f32(o + 4 * c, acc[r][c]);
    }
}

void block_neon(float* out, const float* x, const float* W, const float* b, int K, int N, int r0,
                int r1, int c0, int c1) {
    int j = c0;
    for (; j + 16 <= c1; j += 16) {
        int i = r0;
        for (; i + 4 <= r1; i += 4) tile_neon<4>(out, x, W, b, K, N, i, j);
        switch (r1 - i) {
            case 3: tile_neon<3>(out, x, W, b, K, N, i, j); break;
            case 2: tile_neon<2>(out, x, W, b, K, N, i, j); break;
            case 1: tile_neon<1>(out, x, W, b, K, N, i, j); break;
            default: break;
        }
    }
    if (j < c1) block_scalar(out, x, W, b, K, N, r0, r1, j, c1);  // < 16 leftover columns
}

// K-split partial sum, 4 rows of W per pass: the accumulator is loaded and stored
// once per 4 rows instead of once per row (the memory stream of W is unchanged).
void partial_neon(float* acc, const float* xi, const float* W, int k0, int k1, int N) {
    for (int j = 0; j < N; ++j) acc[j] = 0.0f;
    int k = k0;
    for (; k + 4 <= k1; k += 4) {
        const float x0 = xi[k], x1 = xi[k + 1], x2 = xi[k + 2], x3 = xi[k + 3];
        const float* w0 = W + size_t(k) * N;
        const float* w1 = w0 + N;
        const float* w2 = w1 + N;
        const float* w3 = w2 + N;
        int j = 0;
        for (; j + 8 <= N; j += 8) {
            float32x4_t a0 = vld1q_f32(acc + j), a1 = vld1q_f32(acc + j + 4);
            a0 = vfmaq_n_f32(a0, vld1q_f32(w0 + j), x0);
            a1 = vfmaq_n_f32(a1, vld1q_f32(w0 + j + 4), x0);
            a0 = vfmaq_n_f32(a0, vld1q_f32(w1 + j), x1);
            a1 = vfmaq_n_f32(a1, vld1q_f32(w1 + j + 4), x1);
            a0 = vfmaq_n_f32(a0, vld1q_f32(w2 + j), x2);
            a1 = vfmaq_n_f32(a1, vld1q_f32(w2 + j + 4), x2);
            a0 = vfmaq_n_f32(a0, vld1q_f32(w3 + j), x3);
            a1 = vfmaq_n_f32(a1, vld1q_f32(w3 + j + 4), x3);
            vst1q_f32(acc + j, a0);
            vst1q_f32(acc + j + 4, a1);
        }
        for (; j < N; ++j) acc[j] += x0 * w0[j] + x1 * w1[j] + x2 * w2[j] + x3 * w3[j];
    }
    for (; k < k1; ++k) {
        const float xik = xi[k];
        const float* w = W + size_t(k) * N;
        for (int j = 0; j < N; ++j) acc[j] += xik * w[j];
    }
}

constexpr bool kHaveNeon = true;
#else
void block_neon(float* out, const float* x, const float* W, const float* b, int K, int N, int r0,
                int r1, int c0, int c1) {
    block_scalar(out, x, W, b, K, N, r0, r1, c0, c1);
}
void partial_neon(float* acc, const float* xi, const float* W, int k0, int k1, int N) {
    partial_scalar(acc, xi, W, k0, k1, N);
}
constexpr bool kHaveNeon = false;
#endif

// =====================================================================================
// Drivers
// =====================================================================================

// Few rows (decode): split K so each task streams a CONTIGUOUS slab of W rows
// [k0, k1) x N, the access pattern that gets full memory bandwidth, into its own
// partial output. Then a parallel reduction adds the partials and the bias.
constexpr int kSmallM = 4;
constexpr int kReduceBlock = 256;

void matmul_ksplit(ThreadPool& pool, float* out, const float* x, const float* W, const float* b,
                   int M, int K, int N, bool simd) {
    const int n_parts = std::min(K, 2 * pool.size());
    thread_local std::vector<float> partial;  // [n_parts][M][N], owned by the calling thread
    partial.resize(size_t(n_parts) * M * N);
    float* part = partial.data();

    pool.parallel_for(n_parts, [&](int t) {
        const int k0 = int(int64_t(K) * t / n_parts), k1 = int(int64_t(K) * (t + 1) / n_parts);
        for (int i = 0; i < M; ++i) {
            float* acc = part + (size_t(t) * M + i) * N;
            const float* xi = x + size_t(i) * K;
            if (simd) partial_neon(acc, xi, W, k0, k1, N);
            else partial_scalar(acc, xi, W, k0, k1, N);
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

// Many rows (prefill): 2-D tiles of the output, kRowBlock rows x kColBlock columns per task.
constexpr int kRowBlock = 32;
constexpr int kColBlock = 64;  // a multiple of the 16-column micro-tile

}  // namespace

bool matmul_has_simd() { return kHaveNeon; }

void matmul_fast(ThreadPool& pool, float* out, const float* x, const float* W, const float* b,
                 int M, int K, int N, bool simd) {
    if (M <= kSmallM) {
        matmul_ksplit(pool, out, x, W, b, M, K, N, simd);
        return;
    }
    const int n_rb = (M + kRowBlock - 1) / kRowBlock;
    const int n_cb = (N + kColBlock - 1) / kColBlock;
    pool.parallel_for(n_rb * n_cb, [&](int t) {
        const int r0 = (t / n_cb) * kRowBlock, r1 = std::min(M, r0 + kRowBlock);
        const int c0 = (t % n_cb) * kColBlock, c1 = std::min(N, c0 + kColBlock);
        if (simd) block_neon(out, x, W, b, K, N, r0, r1, c0, c1);
        else block_scalar(out, x, W, b, K, N, r0, r1, c0, c1);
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

// =====================================================================================
// LM head (step 3): logits[v] = dot(h, wte[v]) for every vocab row v.
// =====================================================================================

namespace {

constexpr int kVocabChunk = 512;  // vocab rows per task: a contiguous 1.5 MB slab of wte

#if defined(__ARM_NEON)
// Rows [v0, v1) of wte, 4 rows per pass so each vector of h is loaded once for 4 dot products.
void lm_head_rows_neon(const float* h, const float* wte, float* out, int C, int v0, int v1) {
    int v = v0;
    for (; v + 4 <= v1; v += 4) {
        const float* e0 = wte + size_t(v) * C;
        const float* e1 = e0 + C;
        const float* e2 = e1 + C;
        const float* e3 = e2 + C;
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
        int c = 0;
        for (; c + 4 <= C; c += 4) {
            const float32x4_t hv = vld1q_f32(h + c);
            a0 = vfmaq_f32(a0, hv, vld1q_f32(e0 + c));
            a1 = vfmaq_f32(a1, hv, vld1q_f32(e1 + c));
            a2 = vfmaq_f32(a2, hv, vld1q_f32(e2 + c));
            a3 = vfmaq_f32(a3, hv, vld1q_f32(e3 + c));
        }
        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
        for (; c < C; ++c) {
            s0 += h[c] * e0[c];
            s1 += h[c] * e1[c];
            s2 += h[c] * e2[c];
            s3 += h[c] * e3[c];
        }
        out[v] = s0;
        out[v + 1] = s1;
        out[v + 2] = s2;
        out[v + 3] = s3;
    }
    for (; v < v1; ++v) {
        const float* e = wte + size_t(v) * C;
        float32x4_t a = vdupq_n_f32(0);
        int c = 0;
        for (; c + 4 <= C; c += 4) a = vfmaq_f32(a, vld1q_f32(h + c), vld1q_f32(e + c));
        float sum = vaddvq_f32(a);
        for (; c < C; ++c) sum += h[c] * e[c];
        out[v] = sum;
    }
}
#endif

// Same as the model's original lm_head: 8 partial sums so the compiler can vectorize.
void lm_head_rows_scalar(const float* h, const float* wte, float* out, int C, int v0, int v1) {
    for (int v = v0; v < v1; ++v) {
        const float* e = wte + size_t(v) * C;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int c = 0;
        for (; c + 8 <= C; c += 8)
            for (int u = 0; u < 8; ++u) acc[u] += h[c + u] * e[c + u];
        float sum = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        for (; c < C; ++c) sum += h[c] * e[c];
        out[v] = sum;
    }
}

}  // namespace

void lm_head_fast(ThreadPool& pool, const float* h, const float* wte, float* out, int C, int V,
                  bool simd) {
    const int n_chunks = (V + kVocabChunk - 1) / kVocabChunk;
    pool.parallel_for(n_chunks, [&](int t) {
        const int v0 = t * kVocabChunk, v1 = std::min(V, v0 + kVocabChunk);
#if defined(__ARM_NEON)
        if (simd) {
            lm_head_rows_neon(h, wte, out, C, v0, v1);
            return;
        }
#endif
        (void)simd;
        lm_head_rows_scalar(h, wte, out, C, v0, v1);
    });
}

// =====================================================================================
// GELU (step 4): elementwise, so just split into chunks. Same formula and std::tanh as
// the reference, so results are bit-identical; only the work is spread across cores.
// =====================================================================================

void gelu_fast(ThreadPool& pool, float* x, int n) {
    constexpr int kChunk = 16384;
    const float c = 0.7978845608f;  // sqrt(2 / pi)
    pool.parallel_for((n + kChunk - 1) / kChunk, [&](int t) {
        const int i1 = std::min(n, (t + 1) * kChunk);
        for (int i = t * kChunk; i < i1; ++i) {
            const float v = x[i];
            x[i] = 0.5f * v * (1.0f + std::tanh(c * (v + 0.044715f * v * v * v)));
        }
    });
}
