#include "model.h"

#include <stdexcept>

#include "attention.h"
#include "ops.h"

namespace {

// Fetch a tensor and check its shape, so a wrong file fails loudly at load time.
const float* get_checked(const Weights& w, const std::string& name,
                         const std::vector<uint32_t>& shape) {
    const Tensor& t = w.get(name);
    if (t.shape != shape) {
        std::string want, got;
        for (auto d : shape) want += std::to_string(d) + " ";
        for (auto d : t.shape) got += std::to_string(d) + " ";
        throw std::runtime_error(name + ": expected shape [ " + want + "], got [ " + got + "]");
    }
    return t.data;
}

void add_inplace(float* x, const float* y, size_t n) {
    for (size_t i = 0; i < n; ++i) x[i] += y[i];
}

}  // namespace

GPT2::GPT2(const Weights& w) : cfg_(w.config) {
    const uint32_t C = cfg_.n_embd, V = cfg_.vocab_size;
    if (cfg_.n_head == 0 || C % cfg_.n_head != 0)
        throw std::runtime_error("n_embd must be divisible by n_head");

    wte_ = get_checked(w, "wte.weight", {V, C});
    wpe_ = get_checked(w, "wpe.weight", {cfg_.n_ctx, C});
    ln_f_w_ = get_checked(w, "ln_f.weight", {C});
    ln_f_b_ = get_checked(w, "ln_f.bias", {C});

    layers_.resize(cfg_.n_layer);
    for (uint32_t i = 0; i < cfg_.n_layer; ++i) {
        const std::string p = "h." + std::to_string(i) + ".";
        Layer& L = layers_[i];
        L.ln_1_w = get_checked(w, p + "ln_1.weight", {C});
        L.ln_1_b = get_checked(w, p + "ln_1.bias", {C});
        L.attn_w = get_checked(w, p + "attn.c_attn.weight", {C, 3 * C});
        L.attn_b = get_checked(w, p + "attn.c_attn.bias", {3 * C});
        L.attn_proj_w = get_checked(w, p + "attn.c_proj.weight", {C, C});
        L.attn_proj_b = get_checked(w, p + "attn.c_proj.bias", {C});
        L.ln_2_w = get_checked(w, p + "ln_2.weight", {C});
        L.ln_2_b = get_checked(w, p + "ln_2.bias", {C});
        L.fc_w = get_checked(w, p + "mlp.c_fc.weight", {C, 4 * C});
        L.fc_b = get_checked(w, p + "mlp.c_fc.bias", {4 * C});
        L.mlp_proj_w = get_checked(w, p + "mlp.c_proj.weight", {4 * C, C});
        L.mlp_proj_b = get_checked(w, p + "mlp.c_proj.bias", {C});
    }
}

void GPT2::forward(const int* tokens, int T, float* logits, const ActivationHook& hook) {
    const int C = int(cfg_.n_embd);
    const int V = int(cfg_.vocab_size);
    const int H = int(cfg_.n_head);
    const int hd = C / H;

    if (T < 1 || T > int(cfg_.n_ctx))
        throw std::runtime_error("sequence length " + std::to_string(T) + " out of range");
    for (int t = 0; t < T; ++t) {
        if (tokens[t] < 0 || tokens[t] >= V)
            throw std::runtime_error("token id " + std::to_string(tokens[t]) + " out of range");
    }

    const size_t TC = size_t(T) * C;
    x_.resize(TC);
    ln_.resize(TC);
    qkv_.resize(3 * TC);
    heads_.resize(TC);
    proj_.resize(TC);
    fc_.resize(4 * TC);

    auto emit = [&](const std::string& name, const float* data, int cols) {
        if (hook) hook(name, data, T, cols);
    };

    // Embeddings: x[t] = wte[token_t] + wpe[t]
    for (int t = 0; t < T; ++t) {
        const float* te = wte_ + size_t(tokens[t]) * C;
        const float* pe = wpe_ + size_t(t) * C;
        float* xt = x_.data() + size_t(t) * C;
        for (int c = 0; c < C; ++c) xt[c] = te[c] + pe[c];
    }
    emit("embed", x_.data(), C);

    for (size_t i = 0; i < layers_.size(); ++i) {
        const Layer& L = layers_[i];
        const std::string p = "h." + std::to_string(i) + ".";

        // Attention sub-block: x = x + c_proj(attention(c_attn(ln_1(x))))
        layernorm(ln_.data(), x_.data(), L.ln_1_w, L.ln_1_b, T, C);
        emit(p + "ln_1", ln_.data(), C);
        matmul(qkv_.data(), ln_.data(), L.attn_w, L.attn_b, T, C, 3 * C);
        emit(p + "qkv", qkv_.data(), 3 * C);
        attention(heads_.data(), qkv_.data(), T, H, hd);
        emit(p + "attn_heads", heads_.data(), C);
        matmul(proj_.data(), heads_.data(), L.attn_proj_w, L.attn_proj_b, T, C, C);
        emit(p + "attn", proj_.data(), C);
        add_inplace(x_.data(), proj_.data(), TC);

        // MLP sub-block: x = x + mlp.c_proj(gelu(mlp.c_fc(ln_2(x))))
        layernorm(ln_.data(), x_.data(), L.ln_2_w, L.ln_2_b, T, C);
        emit(p + "ln_2", ln_.data(), C);
        matmul(fc_.data(), ln_.data(), L.fc_w, L.fc_b, T, C, 4 * C);
        gelu(fc_.data(), fc_.data(), int(4 * TC));
        matmul(proj_.data(), fc_.data(), L.mlp_proj_w, L.mlp_proj_b, T, 4 * C, C);
        emit(p + "mlp", proj_.data(), C);
        add_inplace(x_.data(), proj_.data(), TC);
        emit(p + "out", x_.data(), C);
    }

    layernorm(ln_.data(), x_.data(), ln_f_w_, ln_f_b_, T, C);
    emit("ln_f", ln_.data(), C);

    // Tied LM head: logits[t][v] = dot(ln_f(x)[t], wte[v]). Both rows are contiguous,
    // so this is a plain dot product, not matmul() (which wants W as [C, V]).
    for (int t = 0; t < T; ++t) {
        const float* h = ln_.data() + size_t(t) * C;
        float* out = logits + size_t(t) * V;
        for (int v = 0; v < V; ++v) {
            const float* e = wte_ + size_t(v) * C;
            float acc = 0.0f;
            for (int c = 0; c < C; ++c) acc += h[c] * e[c];
            out[v] = acc;
        }
    }
}
