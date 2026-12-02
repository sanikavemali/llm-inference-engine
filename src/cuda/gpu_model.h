#pragma once

// GPT-2 forward pass on the GPU.
//
// Weights are uploaded once at construction. All activations and the KV cache live in GPU
// memory; per step only the token ids go up and the logits come back. Same structure and
// activation-hook names as the CPU GPT2 (model.h), so the same tests apply.

#include <string>
#include <vector>

#include "decoder.h"
#include "gpu.h"
#include "loader.h"
#include "model.h"

// Which matmul kernel the GPU model uses.
//   Auto  - tiled when M > 1 (prefill), matvec when M == 1 (decode). Default.
//   Naive - always the naive 16x16 kernel; Tiled - always the tiled kernel.
enum class GpuMatmul { Auto, Naive, Tiled };
const char* gpu_matmul_name(GpuMatmul mm);

class GPT2Cuda {
public:
    explicit GPT2Cuda(const Weights& w, GpuMatmul mm = GpuMatmul::Auto);

    const Config& config() const { return cfg_; }
    GpuMatmul matmul_kind() const { return mm_; }
    void set_matmul(GpuMatmul mm) { mm_ = mm; }

    // Full forward pass without the cache: logits for all T rows (T * vocab_size floats,
    // host memory). The hook receives HOST copies of each stage (slow; for tests).
    void forward(const int* tokens, int T, float* logits, const ActivationHook& hook = nullptr);

    // KV-cached forward pass (see GPT2::forward_cached): processes tokens at positions
    // cache_len().., appends their K/V to the GPU cache, returns last-row logits (host).
    void forward_cached(const int* tokens, int T, float* logits_last);
    void reset_cache() { cache_len_ = 0; }
    int cache_len() const { return cache_len_; }

private:
    struct Layer {
        gpu::DeviceArray<float> ln_1_w, ln_1_b, attn_w, attn_b, attn_proj_w, attn_proj_b;
        gpu::DeviceArray<float> ln_2_w, ln_2_b, fc_w, fc_b, mlp_proj_w, mlp_proj_b;
    };

    void forward_impl(const int* tokens, int T, bool use_cache, float* logits, bool last_only,
                      const ActivationHook& hook);
    void matmul(float* out, const float* x, const float* W, const float* b, int M, int K, int N);

    Config cfg_;
    GpuMatmul mm_;

    // weights (device)
    gpu::DeviceArray<float> wte_;   // [V, C]  token embeddings (for the embedding gather)
    gpu::DeviceArray<float> wteT_;  // [C, V]  transposed copy: the LM head is a plain matmul
    gpu::DeviceArray<float> wpe_, ln_f_w_, ln_f_b_;
    std::vector<Layer> layers_;

    // KV cache (device): [n_layer][n_ctx][C] each
    gpu::DeviceArray<float> k_cache_, v_cache_;
    int cache_len_ = 0;

    // activations (device), sized for n_ctx rows
    gpu::DeviceArray<int> tokens_;
    gpu::DeviceArray<float> x_, ln_, qkv_, heads_, proj_, fc_, logits_;
    std::vector<float> host_scratch_;  // for hook copies
};

class CudaDecoder : public Decoder {
public:
    explicit CudaDecoder(GPT2Cuda& m) : m_(m) {}
    const Config& config() const override { return m_.config(); }
    void reset() override { m_.reset_cache(); }
    int position() const override { return m_.cache_len(); }
    void step(const int* tokens, int T, float* logits_last) override { m_.forward_cached(tokens, T, logits_last); }
    std::string describe() const override;

private:
    GPT2Cuda& m_;
};
