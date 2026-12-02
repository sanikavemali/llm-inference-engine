// attention() unit test on small inputs (tests/data/ops_ref.h, from
// scripts/gen_ops_refs.py, cross-checked against torch's
// scaled_dot_product_attention with is_causal=True).
//
//   attention_small: the worked example (T=3, n_head=2, head_dim=2)
//   attention_rand:  random T=5, n_head=3, head_dim=4
//
// The output buffer is pre-filled with NaN plus a guard value past the end, as in test_ops.
// No weights file needed; for real GPT-2 shapes see test_model (section [1]).

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "attention.h"
#include "attention_kv.h"
#include "ops_ref.h"

constexpr float kAtol = 1e-5f, kRtol = 1e-5f, kGuard = 12345.0f;

static bool check(const std::string& name, const float* qkv, const float* want, int T, int H,
                  int hd) {
    const size_t n = size_t(T) * H * hd;
    std::vector<float> out(n + 1, NAN);
    out[n] = kGuard;
    attention(out.data(), qkv, T, H, hd);

    int bad = 0;
    for (size_t i = 0; i < n; ++i) {
        bool ok = std::isfinite(out[i]) && std::fabs(out[i] - want[i]) <= kAtol + kRtol * std::fabs(want[i]);
        if (!ok && bad++ < 6) {
            const int C = H * hd;
            std::fprintf(stderr, "FAIL %s: token %zu, head %zu, dim %zu: got %.7g, expected %.7g\n",
                         name.c_str(), i / C, (i % C) / hd, i % hd, out[i], want[i]);
        }
    }
    if (out[n] != kGuard) {
        std::fprintf(stderr, "FAIL %s: wrote past the end of out\n", name.c_str());
        ++bad;
    }
    if (!bad) std::printf("  ok  %s\n", name.c_str());
    return bad == 0;
}

// attention_kv() must reproduce full causal attention when the earlier positions come
// from a cache: checked for a prefix+chunk split and for one-token-at-a-time decoding.
static bool check_kv(const float* qkv, const float* want, int T, int H, int hd) {
    const int C = H * hd;
    std::vector<float> K(size_t(T) * C), V(size_t(T) * C);  // the "cache"
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            K[size_t(t) * C + c] = qkv[size_t(t) * 3 * C + C + c];
            V[size_t(t) * C + c] = qkv[size_t(t) * 3 * C + 2 * C + c];
        }
    }
    bool ok = true;
    auto run = [&](const std::string& name, int pos0, int Tn) {
        std::vector<float> out(size_t(Tn) * C + 1, NAN);
        out.back() = kGuard;
        attention_kv(out.data(), qkv + size_t(pos0) * 3 * C, 3 * C, K.data(), V.data(), Tn, pos0, H, hd);
        for (size_t i = 0; i < size_t(Tn) * C; ++i) {
            float w = want[size_t(pos0) * C + i];
            if (!std::isfinite(out[i]) || std::fabs(out[i] - w) > kAtol + kRtol * std::fabs(w)) {
                std::fprintf(stderr, "FAIL %s: row %zu col %zu: got %.7g, expected %.7g\n", name.c_str(),
                             pos0 + i / C, i % C, out[i], w);
                ok = false;
                return;
            }
        }
        if (out.back() != kGuard) {
            std::fprintf(stderr, "FAIL %s: wrote past the end of out\n", name.c_str());
            ok = false;
        }
    };
    run("attention_kv (no cache, all rows)", 0, T);
    run("attention_kv (2 cached + 3 new)", 2, T - 2);
    for (int p = 0; p < T; ++p) run("attention_kv (decode pos " + std::to_string(p) + ")", p, 1);
    if (ok) std::printf("  ok  attention_kv matches full attention (chunked and token-by-token)\n");
    return ok;
}

int main() {
    using namespace ref;
    bool ok = true;
    ok &= check("attention_small", attention_small_qkv, attention_small_y, attention_small_T,
                attention_small_n_head, attention_small_head_dim);
    ok &= check("attention_rand", attention_rand_qkv, attention_rand_y, attention_rand_T,
                attention_rand_n_head, attention_rand_head_dim);
    ok &= check_kv(attention_rand_qkv, attention_rand_y, attention_rand_T, attention_rand_n_head,
                   attention_rand_head_dim);
    std::printf(ok ? "attention test: PASS\n" : "attention test: FAIL\n");
    return ok ? 0 : 1;
}
