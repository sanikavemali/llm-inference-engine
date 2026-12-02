#pragma once

// GPT-2 forward pass on CPU: token IDs -> logits.
//
//   x = wte[tokens] + wpe[0..T-1]
//   for each block:
//       x = x + c_proj(attention(c_attn(ln_1(x))))
//       x = x + mlp.c_proj(gelu(mlp.c_fc(ln_2(x))))
//   logits = ln_f(x) @ wte^T          (LM head tied to the token embeddings)

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "loader.h"
#include "threadpool.h"

// Called at checkpoints during forward() so tests can inspect activations.
// `data` is [rows, cols] row-major and only valid during the call.
// Names: embed, h.{i}.ln_1, h.{i}.qkv, h.{i}.attn_heads, h.{i}.attn,
//        h.{i}.ln_2, h.{i}.mlp, h.{i}.out, ln_f
using ActivationHook =
    std::function<void(const std::string& name, const float* data, int rows, int cols)>;

// Keys and values of every token processed so far, for every layer.
// k/v are [n_layer][n_ctx][C]; rows 0..len-1 of each layer are filled.
// Memory for GPT-2 small: 12 layers * 2 * 1024 * 768 * 4 B = 72 MiB.
struct KVCache {
    int len = 0;  // tokens cached so far = absolute position of the next token
    int n_layer = 0, n_ctx = 0, C = 0;
    std::vector<float> k, v;

    float* k_layer(int l) { return k.data() + size_t(l) * n_ctx * C; }
    float* v_layer(int l) { return v.data() + size_t(l) * n_ctx * C; }
    void reset() { len = 0; }  // forget everything (no need to clear memory)
};

// How forward passes execute.
struct ExecConfig {
    bool naive = false;  // true: the original single-threaded ops (ops.cpp, attention.cpp)
    int threads = 0;     // fast path thread count; 0 = number of performance cores
    bool simd = true;    // fast path: NEON matmul kernels (false = scalar loops, step 1)
};

class GPT2 {
public:
    // Looks up every tensor once and checks its shape. Throws on mismatch.
    // `w` must outlive this object (the model holds pointers into it).
    explicit GPT2(const Weights& w);

    // Full forward pass, no cache. tokens[T], 1 <= T <= n_ctx, each in [0, vocab_size).
    // logits must hold T * vocab_size floats; row t = next-token scores after tokens[0..t].
    void forward(const int* tokens, int T, float* logits, const ActivationHook& hook = nullptr);

    // Allocates a cache sized for n_ctx tokens.
    KVCache make_cache() const;

    // Incremental forward pass: processes tokens[T] at positions cache.len .. cache.len+T-1,
    // appends their keys/values to the cache, and advances cache.len by T.
    //   - prefill: call with the whole prompt (T = prompt length, cache empty)
    //   - decode:  call with T = 1 for each generated token
    // logits_last must hold vocab_size floats: scores for the token AFTER the last one.
    // Throws if cache.len + T > n_ctx.
    void forward_cached(const int* tokens, int T, KVCache& cache, float* logits_last,
                        const ActivationHook& hook = nullptr);

    const Config& config() const { return cfg_; }

    // Choose naive vs optimized kernels and the thread count. Default: fast, P-cores.
    void configure(const ExecConfig& exec);
    const ExecConfig& exec() const { return exec_; }
    int threads() const { return exec_.naive ? 1 : pool_->size(); }

private:
    // Shared implementation. cache == nullptr: plain forward over positions 0..T-1.
    // last_only: compute logits only for the last row (logits holds vocab_size floats).
    void forward_impl(const int* tokens, int T, KVCache* cache, float* logits, bool last_only,
                      const ActivationHook& hook);
    void lm_head(const float* h, float* out) const;  // one row: out[v] = dot(h, wte[v])

    // Op dispatch (model.cpp): each wraps one op with profiling.
    void op_matmul(float* out, const float* x, const float* W, const float* b, int M, int K, int N);
    void op_attention(float* out, const float* qkv, const float* K, const float* V, int T, int pos0,
                      int H, int hd);
    void op_layernorm(float* out, const float* x, const float* g, const float* b, int M, int N);
    void op_gelu(float* x, int n);
    void op_residual(float* x, const float* y, size_t n);

    struct Layer {
        const float *ln_1_w, *ln_1_b;
        const float *attn_w, *attn_b;            // c_attn      [C, 3C], [3C]
        const float *attn_proj_w, *attn_proj_b;  // attn.c_proj [C, C],  [C]
        const float *ln_2_w, *ln_2_b;
        const float *fc_w, *fc_b;                // mlp.c_fc    [C, 4C], [4C]
        const float *mlp_proj_w, *mlp_proj_b;    // mlp.c_proj  [4C, C], [C]
    };

    Config cfg_;
    ExecConfig exec_;
    std::unique_ptr<ThreadPool> pool_;
    const float* wte_;    // [V, C]
    const float* wpe_;    // [n_ctx, C]
    const float* ln_f_w_;
    const float* ln_f_b_;
    std::vector<Layer> layers_;

    // Scratch buffers, resized to T on each forward().
    std::vector<float> x_;      // [T, C]   residual stream
    std::vector<float> ln_;     // [T, C]   layernorm output
    std::vector<float> qkv_;    // [T, 3C]
    std::vector<float> heads_;  // [T, C]   attention output (merged heads)
    std::vector<float> proj_;   // [T, C]   c_proj output before the residual add
    std::vector<float> fc_;     // [T, 4C]  MLP hidden
};
