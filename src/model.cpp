#include "model.h"

#include <algorithm>
#include <stdexcept>

#include "attention.h"
#include "attention_kv.h"
#include "ops.h"
#include "ops_fast.h"
#include "profile.h"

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
    configure(ExecConfig{});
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
    forward_impl(tokens, T, nullptr, logits, /*last_only=*/false, hook);
}

void GPT2::configure(const ExecConfig& exec) {
    exec_ = exec;
    const int n = exec.naive ? 1 : (exec.threads > 0 ? exec.threads : ThreadPool::default_threads());
    if (!pool_ || pool_->size() != n) pool_ = std::make_unique<ThreadPool>(n);
    exec_.threads = n;
}

KVCache GPT2::make_cache() const {
    KVCache c;
    c.n_layer = int(cfg_.n_layer);
    c.n_ctx = int(cfg_.n_ctx);
    c.C = int(cfg_.n_embd);
    const size_t n = size_t(c.n_layer) * c.n_ctx * c.C;
    c.k.assign(n, 0.0f);
    c.v.assign(n, 0.0f);
    return c;
}

void GPT2::forward_cached(const int* tokens, int T, KVCache& cache, float* logits_last,
                          const ActivationHook& hook) {
    if (cache.n_layer != int(cfg_.n_layer) || cache.n_ctx != int(cfg_.n_ctx) ||
        cache.C != int(cfg_.n_embd))
        throw std::runtime_error("KV cache was not made by this model (use make_cache())");
    forward_impl(tokens, T, &cache, logits_last, /*last_only=*/true, hook);
}

// Tied LM head for one row: out[v] = dot(h, wte[v]).
// Eight independent partial sums let the compiler vectorize the dot product
// (a single running sum cannot be reordered without -ffast-math).
void GPT2::lm_head(const float* h, float* out) const {
    const int C = int(cfg_.n_embd), V = int(cfg_.vocab_size);
    for (int v = 0; v < V; ++v) {
        const float* e = wte_ + size_t(v) * C;
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        int c = 0;
        for (; c + 8 <= C; c += 8) {
            for (int u = 0; u < 8; ++u) acc[u] += h[c + u] * e[c + u];
        }
        float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
        for (; c < C; ++c) s += h[c] * e[c];
        out[v] = s;
    }
}

// ---- op dispatch: every op call goes through here (profiling, and the naive/fast switch) ----

void GPT2::op_matmul(float* out, const float* x, const float* W, const float* b, int M, int K,
                     int N) {
    PROF_SCOPE(Matmul);
    if (exec_.naive) {
        matmul(out, x, W, b, M, K, N);
    } else {
        matmul_fast(*pool_, out, x, W, b, M, K, N, exec_.simd);
    }
}

// K/V == nullptr: plain causal attention over qkv. Otherwise the new tokens' K/V are
// already in the cache at pos0.. and attention reads earlier positions from it.
void GPT2::op_attention(float* out, const float* qkv, const float* K, const float* V, int T,
                        int pos0, int H, int hd) {
    PROF_SCOPE(Attention);
    const int C = H * hd;
    if (!exec_.naive) {
        if (K) {
            attention_fast(*pool_, out, qkv, 3 * C, K, V, C, T, pos0, H, hd);
        } else {
            attention_fast(*pool_, out, qkv, 3 * C, qkv + C, qkv + 2 * C, 3 * C, T, 0, H, hd);
        }
    } else if (!K || pos0 == 0) {
        attention(out, qkv, T, H, hd);  // nothing cached before: the hand-written attention()
    } else {
        attention_kv(out, qkv, 3 * C, K, V, T, pos0, H, hd);
    }
}

void GPT2::op_layernorm(float* out, const float* x, const float* g, const float* b, int M, int N) {
    PROF_SCOPE(Layernorm);
    layernorm(out, x, g, b, M, N);
}

void GPT2::op_gelu(float* x, int n) {
    PROF_SCOPE(Gelu);
    if (exec_.naive) gelu(x, x, n);
    else gelu_fast(*pool_, x, n);
}

void GPT2::op_residual(float* x, const float* y, size_t n) {
    PROF_SCOPE(Residual);
    add_inplace(x, y, n);
}

void GPT2::forward_impl(const int* tokens, int T, KVCache* cache, float* logits, bool last_only,
                        const ActivationHook& hook) {
    const int C = int(cfg_.n_embd);
    const int V = int(cfg_.vocab_size);
    const int H = int(cfg_.n_head);
    const int hd = C / H;
    const int pos0 = cache ? cache->len : 0;  // absolute position of tokens[0]

    if (T < 1 || pos0 + T > int(cfg_.n_ctx))
        throw std::runtime_error("positions " + std::to_string(pos0) + ".." +
                                 std::to_string(pos0 + T - 1) + " exceed n_ctx " +
                                 std::to_string(cfg_.n_ctx));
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

    // Embeddings: x[t] = wte[token_t] + wpe[pos0 + t]
    {
    PROF_SCOPE(Embed);
    for (int t = 0; t < T; ++t) {
        const float* te = wte_ + size_t(tokens[t]) * C;
        const float* pe = wpe_ + size_t(pos0 + t) * C;
        float* xt = x_.data() + size_t(t) * C;
        for (int c = 0; c < C; ++c) xt[c] = te[c] + pe[c];
    }
    }
    emit("embed", x_.data(), C);

    for (size_t i = 0; i < layers_.size(); ++i) {
        const Layer& L = layers_[i];
        const std::string p = hook ? "h." + std::to_string(i) + "." : std::string();

        // Attention sub-block: x = x + c_proj(attention(c_attn(ln_1(x))))
        op_layernorm(ln_.data(), x_.data(), L.ln_1_w, L.ln_1_b, T, C);
        emit(p + "ln_1", ln_.data(), C);
        op_matmul(qkv_.data(), ln_.data(), L.attn_w, L.attn_b, T, C, 3 * C);
        emit(p + "qkv", qkv_.data(), 3 * C);

        if (cache) {
            // Append this layer's K and V for the new tokens to the cache.
            float* K = cache->k_layer(int(i));
            float* Vc = cache->v_layer(int(i));
            for (int t = 0; t < T; ++t) {
                const float* row = qkv_.data() + size_t(t) * 3 * C;
                std::copy(row + C, row + 2 * C, K + size_t(pos0 + t) * C);
                std::copy(row + 2 * C, row + 3 * C, Vc + size_t(pos0 + t) * C);
            }
            op_attention(heads_.data(), qkv_.data(), K, Vc, T, pos0, H, hd);
        } else {
            op_attention(heads_.data(), qkv_.data(), nullptr, nullptr, T, 0, H, hd);
        }
        emit(p + "attn_heads", heads_.data(), C);
        op_matmul(proj_.data(), heads_.data(), L.attn_proj_w, L.attn_proj_b, T, C, C);
        emit(p + "attn", proj_.data(), C);
        op_residual(x_.data(), proj_.data(), TC);

        // MLP sub-block: x = x + mlp.c_proj(gelu(mlp.c_fc(ln_2(x))))
        op_layernorm(ln_.data(), x_.data(), L.ln_2_w, L.ln_2_b, T, C);
        emit(p + "ln_2", ln_.data(), C);
        op_matmul(fc_.data(), ln_.data(), L.fc_w, L.fc_b, T, C, 4 * C);
        op_gelu(fc_.data(), int(4 * TC));
        op_matmul(proj_.data(), fc_.data(), L.mlp_proj_w, L.mlp_proj_b, T, 4 * C, C);
        emit(p + "mlp", proj_.data(), C);
        op_residual(x_.data(), proj_.data(), TC);
        emit(p + "out", x_.data(), C);
    }
    if (cache) cache->len += T;

    op_layernorm(ln_.data(), x_.data(), ln_f_w_, ln_f_b_, T, C);
    emit("ln_f", ln_.data(), C);

    PROF_SCOPE(Logits);
    auto head = [&](const float* h, float* out) {
        if (exec_.naive) lm_head(h, out);
        else lm_head_fast(*pool_, h, wte_, out, C, V, exec_.simd);
    };
    if (last_only) {
        head(ln_.data() + size_t(T - 1) * C, logits);
    } else {
        for (int t = 0; t < T; ++t) head(ln_.data() + size_t(t) * C, logits + size_t(t) * V);
    }
}
