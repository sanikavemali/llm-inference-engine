#include "gpu_model.h"

#include <stdexcept>

#include "profile.h"

namespace {

gpu::DeviceArray<float> upload_tensor(const Weights& w, const std::string& name,
                                      const std::vector<uint32_t>& shape) {
    const Tensor& t = w.get(name);
    if (t.shape != shape) throw std::runtime_error("GPT2Cuda: unexpected shape for " + name);
    gpu::DeviceArray<float> d(t.numel());
    d.upload(t.data, t.numel());
    return d;
}

// Runs one op. When the profiler is on (benchmark breakdown runs only), synchronize
// before and after so the measured wall time is the op's GPU time, not just the launch.
template <class F>
void timed(prof::Op op, F&& f) {
    if (!prof::t_enabled) {
        f();
        return;
    }
    gpu::synchronize();
    prof::Scope s(op);
    f();
    gpu::synchronize();
}

void dispatch_matmul(GpuMatmul mm, float* out, const float* x, const float* W, const float* b, int M,
                     int K, int N) {
    switch (mm) {
        case GpuMatmul::Naive: gpu::matmul_naive(out, x, W, b, M, K, N); break;
        case GpuMatmul::Tiled: gpu::matmul_tiled(out, x, W, b, M, K, N); break;
        case GpuMatmul::Auto:
            if (M == 1) gpu::matvec(out, x, W, b, M, K, N);
            else gpu::matmul_tiled(out, x, W, b, M, K, N);
            break;
    }
}

}  // namespace

const char* gpu_matmul_name(GpuMatmul mm) {
    switch (mm) {
        case GpuMatmul::Naive: return "naive";
        case GpuMatmul::Tiled: return "tiled";
        case GpuMatmul::Auto: break;
    }
    return "auto";
}

GPT2Cuda::GPT2Cuda(const Weights& w, GpuMatmul mm) : cfg_(w.config), mm_(mm) {
    if (!gpu::available()) throw std::runtime_error("no CUDA device available");
    const uint32_t C = cfg_.n_embd, V = cfg_.vocab_size, n_ctx = cfg_.n_ctx;
    if (C % cfg_.n_head != 0) throw std::runtime_error("n_embd must be divisible by n_head");
    if (n_ctx > uint32_t(gpu::kMaxKeys)) throw std::runtime_error("n_ctx exceeds gpu::kMaxKeys");

    wte_ = upload_tensor(w, "wte.weight", {V, C});
    {
        // The LM head computes logits = h @ wte^T. Uploading wte^T ([C, V]) once lets it
        // reuse the ordinary matmul kernels (cost: one extra 154 MB copy in GPU memory).
        const float* src = w.get("wte.weight").data;
        std::vector<float> t(size_t(C) * V);
        for (uint32_t v = 0; v < V; ++v)
            for (uint32_t c = 0; c < C; ++c) t[size_t(c) * V + v] = src[size_t(v) * C + c];
        wteT_ = gpu::DeviceArray<float>(t.size());
        wteT_.upload(t.data(), t.size());
    }
    wpe_ = upload_tensor(w, "wpe.weight", {n_ctx, C});
    ln_f_w_ = upload_tensor(w, "ln_f.weight", {C});
    ln_f_b_ = upload_tensor(w, "ln_f.bias", {C});

    layers_.resize(cfg_.n_layer);
    for (uint32_t i = 0; i < cfg_.n_layer; ++i) {
        const std::string p = "h." + std::to_string(i) + ".";
        Layer& L = layers_[i];
        L.ln_1_w = upload_tensor(w, p + "ln_1.weight", {C});
        L.ln_1_b = upload_tensor(w, p + "ln_1.bias", {C});
        L.attn_w = upload_tensor(w, p + "attn.c_attn.weight", {C, 3 * C});
        L.attn_b = upload_tensor(w, p + "attn.c_attn.bias", {3 * C});
        L.attn_proj_w = upload_tensor(w, p + "attn.c_proj.weight", {C, C});
        L.attn_proj_b = upload_tensor(w, p + "attn.c_proj.bias", {C});
        L.ln_2_w = upload_tensor(w, p + "ln_2.weight", {C});
        L.ln_2_b = upload_tensor(w, p + "ln_2.bias", {C});
        L.fc_w = upload_tensor(w, p + "mlp.c_fc.weight", {C, 4 * C});
        L.fc_b = upload_tensor(w, p + "mlp.c_fc.bias", {4 * C});
        L.mlp_proj_w = upload_tensor(w, p + "mlp.c_proj.weight", {4 * C, C});
        L.mlp_proj_b = upload_tensor(w, p + "mlp.c_proj.bias", {C});
    }

    const size_t cache = size_t(cfg_.n_layer) * n_ctx * C;
    k_cache_ = gpu::DeviceArray<float>(cache);
    v_cache_ = gpu::DeviceArray<float>(cache);

    tokens_ = gpu::DeviceArray<int>(n_ctx);
    x_ = gpu::DeviceArray<float>(size_t(n_ctx) * C);
    ln_ = gpu::DeviceArray<float>(size_t(n_ctx) * C);
    qkv_ = gpu::DeviceArray<float>(size_t(n_ctx) * 3 * C);
    heads_ = gpu::DeviceArray<float>(size_t(n_ctx) * C);
    proj_ = gpu::DeviceArray<float>(size_t(n_ctx) * C);
    fc_ = gpu::DeviceArray<float>(size_t(n_ctx) * 4 * C);
    logits_ = gpu::DeviceArray<float>(V);  // grown on demand for all-row logits
}

void GPT2Cuda::matmul(float* out, const float* x, const float* W, const float* b, int M, int K, int N) {
    timed(prof::Matmul, [&] { dispatch_matmul(mm_, out, x, W, b, M, K, N); });
}

void GPT2Cuda::forward(const int* tokens, int T, float* logits, const ActivationHook& hook) {
    forward_impl(tokens, T, /*use_cache=*/false, logits, /*last_only=*/false, hook);
}

void GPT2Cuda::forward_cached(const int* tokens, int T, float* logits_last) {
    forward_impl(tokens, T, /*use_cache=*/true, logits_last, /*last_only=*/true, nullptr);
}

void GPT2Cuda::forward_impl(const int* tokens, int T, bool use_cache, float* logits, bool last_only,
                            const ActivationHook& hook) {
    const int C = int(cfg_.n_embd), V = int(cfg_.vocab_size), H = int(cfg_.n_head);
    const int hd = C / H;
    const int pos0 = use_cache ? cache_len_ : 0;
    if (T < 1 || pos0 + T > int(cfg_.n_ctx))
        throw std::runtime_error("GPT2Cuda: positions " + std::to_string(pos0) + ".." +
                                 std::to_string(pos0 + T - 1) + " exceed n_ctx");
    for (int t = 0; t < T; ++t)
        if (tokens[t] < 0 || tokens[t] >= V) throw std::runtime_error("GPT2Cuda: token id out of range");

    auto emit = [&](const std::string& name, const float* dev, int cols) {
        if (!hook) return;
        host_scratch_.resize(size_t(T) * cols);
        gpu::download(host_scratch_.data(), dev, host_scratch_.size() * sizeof(float));
        hook(name, host_scratch_.data(), T, cols);
    };
    const size_t TC = size_t(T) * C;
    float *x = x_.get(), *ln = ln_.get(), *qkv = qkv_.get(), *heads = heads_.get(), *proj = proj_.get(),
          *fc = fc_.get();

    timed(prof::Embed, [&] {
        tokens_.upload(tokens, T);
        gpu::embed(x, tokens_.get(), wte_.get(), wpe_.get(), T, pos0, C);
    });
    emit("embed", x, C);

    for (size_t l = 0; l < layers_.size(); ++l) {
        const Layer& L = layers_[l];
        const std::string p = hook ? "h." + std::to_string(l) + "." : std::string();

        timed(prof::Layernorm, [&] { gpu::layernorm(ln, x, L.ln_1_w.get(), L.ln_1_b.get(), T, C); });
        emit(p + "ln_1", ln, C);
        matmul(qkv, ln, L.attn_w.get(), L.attn_b.get(), T, C, 3 * C);
        emit(p + "qkv", qkv, 3 * C);

        timed(prof::Attention, [&] {
            if (use_cache) {
                // Append the new tokens' K and V rows (columns C..2C and 2C..3C of qkv) to the cache.
                float* Kc = k_cache_.get() + size_t(l) * cfg_.n_ctx * C;
                float* Vc = v_cache_.get() + size_t(l) * cfg_.n_ctx * C;
                const size_t row = size_t(C) * sizeof(float);
                gpu::copy_2d_d2d(Kc + size_t(pos0) * C, row, qkv + C, 3 * row, row, T);
                gpu::copy_2d_d2d(Vc + size_t(pos0) * C, row, qkv + 2 * C, 3 * row, row, T);
                gpu::attention(heads, qkv, 3 * C, Kc, Vc, C, T, pos0, H, hd);
            } else {
                gpu::attention(heads, qkv, 3 * C, qkv + C, qkv + 2 * C, 3 * C, T, 0, H, hd);
            }
        });
        emit(p + "attn_heads", heads, C);
        matmul(proj, heads, L.attn_proj_w.get(), L.attn_proj_b.get(), T, C, C);
        emit(p + "attn", proj, C);
        timed(prof::Residual, [&] { gpu::residual_add(x, proj, int(TC)); });

        timed(prof::Layernorm, [&] { gpu::layernorm(ln, x, L.ln_2_w.get(), L.ln_2_b.get(), T, C); });
        emit(p + "ln_2", ln, C);
        matmul(fc, ln, L.fc_w.get(), L.fc_b.get(), T, C, 4 * C);
        timed(prof::Gelu, [&] { gpu::gelu(fc, int(4 * TC)); });
        matmul(proj, fc, L.mlp_proj_w.get(), L.mlp_proj_b.get(), T, 4 * C, C);
        emit(p + "mlp", proj, C);
        timed(prof::Residual, [&] { gpu::residual_add(x, proj, int(TC)); });
        emit(p + "out", x, C);
    }
    if (use_cache) cache_len_ += T;

    timed(prof::Layernorm, [&] { gpu::layernorm(ln, x, ln_f_w_.get(), ln_f_b_.get(), T, C); });
    emit("ln_f", ln, C);

    // LM head: logits = ln_f(x) @ wte^T, as a matmul against the transposed copy.
    const int rows = last_only ? 1 : T;
    const float* h = last_only ? ln + size_t(T - 1) * C : ln;
    if (logits_.size() < size_t(rows) * V) logits_ = gpu::DeviceArray<float>(size_t(rows) * V);
    timed(prof::Logits, [&] {
        dispatch_matmul(mm_, logits_.get(), h, wteT_.get(), nullptr, rows, C, V);
        logits_.download(logits, size_t(rows) * V);  // waits for the GPU to finish
    });
}

std::string CudaDecoder::describe() const {
    std::string mm = gpu_matmul_name(m_.matmul_kind());
    if (m_.matmul_kind() == GpuMatmul::Auto) mm += " (tiled if M>1, matvec if M=1)";
    return std::string("cuda: ") + gpu::device_name() + ", matmul " + mm;
}
