// Optimized kernels (src/ops_fast.h) vs the hand-written reference ops, on many
// shapes and thread counts. No weights needed.
//
// matmul tolerance: |fast - ref| <= 1e-5 * sum_k |x_ik * w_kj| + 1e-6, the standard
// float32 error bound for a dot product, so reordered or fused (FMA) arithmetic in
// optimized kernels passes while indexing bugs fail by orders of magnitude.

#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "attention.h"
#include "attention_kv.h"
#include "ops.h"
#include "ops_fast.h"

static int g_failures = 0, g_cases = 0;

static std::vector<float> randn(size_t n, std::mt19937& rng) {
    std::normal_distribution<float> d(0.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}

static void test_matmul(ThreadPool& pool, int M, int K, int N, bool bias, bool simd, std::mt19937& rng) {
    auto x = randn(size_t(M) * K, rng), W = randn(size_t(K) * N, rng), b = randn(N, rng);
    std::vector<float> ref(size_t(M) * N), got(size_t(M) * N + 1, NAN), bound(size_t(M) * N, 0.0f);
    got.back() = 12345.0f;
    matmul(ref.data(), x.data(), W.data(), bias ? b.data() : nullptr, M, K, N);
    matmul_fast(pool, got.data(), x.data(), W.data(), bias ? b.data() : nullptr, M, K, N, simd);
    for (int i = 0; i < M; ++i)
        for (int k = 0; k < K; ++k)
            for (int j = 0; j < N; ++j) bound[size_t(i) * N + j] += std::fabs(x[size_t(i) * K + k] * W[size_t(k) * N + j]);

    ++g_cases;
    for (size_t e = 0; e < ref.size(); ++e) {
        const float tol = 1e-5f * bound[e] + 1e-6f + (bias ? 1e-6f * std::fabs(b[e % N]) : 0.0f);
        if (!std::isfinite(got[e]) || std::fabs(got[e] - ref[e]) > tol) {
            std::fprintf(stderr, "FAIL matmul M=%d K=%d N=%d bias=%d simd=%d threads=%d: [%zu,%zu] got %.7g want %.7g\n",
                         M, K, N, bias, simd, pool.size(), e / N, e % N, got[e], ref[e]);
            ++g_failures;
            return;
        }
    }
    if (got.back() != 12345.0f) {
        std::fprintf(stderr, "FAIL matmul M=%d K=%d N=%d: wrote past the end\n", M, K, N);
        ++g_failures;
    }
}

static void test_attention(ThreadPool& pool, int T, int H, int hd, std::mt19937& rng) {
    const int C = H * hd;
    auto qkv = randn(size_t(T) * 3 * C, rng);
    std::vector<float> ref(size_t(T) * C), got(size_t(T) * C, NAN);
    attention(ref.data(), qkv.data(), T, H, hd);

    auto check = [&](const std::string& what, const float* g, int row0, int rows) {
        ++g_cases;
        for (size_t e = 0; e < size_t(rows) * C; ++e) {
            const float want = ref[size_t(row0) * C + e];
            if (!std::isfinite(g[e]) || std::fabs(g[e] - want) > 1e-5f * (1.0f + std::fabs(want))) {
                std::fprintf(stderr, "FAIL attention %s T=%d H=%d hd=%d threads=%d: row %zu col %zu got %.7g want %.7g\n",
                             what.c_str(), T, H, hd, pool.size(), row0 + e / C, e % C, g[e], want);
                ++g_failures;
                return;
            }
        }
    };

    // Uncached: keys/values read straight from qkv (stride 3C).
    attention_fast(pool, got.data(), qkv.data(), 3 * C, qkv.data() + C, qkv.data() + 2 * C, 3 * C, T, 0, H, hd);
    check("uncached", got.data(), 0, T);

    // Cached: K/V copied into a [T, C] cache; prefix pos0 cached, the rest new.
    std::vector<float> Kc(size_t(T) * C), Vc(size_t(T) * C);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c) {
            Kc[size_t(t) * C + c] = qkv[size_t(t) * 3 * C + C + c];
            Vc[size_t(t) * C + c] = qkv[size_t(t) * 3 * C + 2 * C + c];
        }
    for (int pos0 : {0, T / 2, T - 1}) {
        const int Tn = T - pos0;
        std::vector<float> g(size_t(Tn) * C, NAN);
        attention_fast(pool, g.data(), qkv.data() + size_t(pos0) * 3 * C, 3 * C, Kc.data(), Vc.data(), C, Tn, pos0, H, hd);
        check("cached pos0=" + std::to_string(pos0), g.data(), pos0, Tn);
    }
}

static void test_lm_head(ThreadPool& pool, int C, int V, bool simd, std::mt19937& rng) {
    auto h = randn(C, rng), wte = randn(size_t(V) * C, rng);
    std::vector<float> got(size_t(V) + 1, NAN);
    got.back() = 12345.0f;
    lm_head_fast(pool, h.data(), wte.data(), got.data(), C, V, simd);
    ++g_cases;
    for (int v = 0; v < V; ++v) {
        double ref = 0, bound = 0;
        for (int c = 0; c < C; ++c) {
            ref += double(h[c]) * wte[size_t(v) * C + c];
            bound += std::fabs(double(h[c]) * wte[size_t(v) * C + c]);
        }
        if (!std::isfinite(got[v]) || std::fabs(got[v] - ref) > 1e-5 * bound + 1e-6) {
            std::fprintf(stderr, "FAIL lm_head C=%d V=%d simd=%d threads=%d: [%d] got %.7g want %.7g\n", C, V,
                         simd, pool.size(), v, got[v], ref);
            ++g_failures;
            return;
        }
    }
    if (got.back() != 12345.0f) {
        std::fprintf(stderr, "FAIL lm_head C=%d V=%d: wrote past the end\n", C, V);
        ++g_failures;
    }
}

static void test_gelu(ThreadPool& pool, int n, std::mt19937& rng) {
    auto x = randn(size_t(n), rng);
    for (auto& v : x) v *= 4.0f;
    std::vector<float> ref(n), got(x);
    gelu(ref.data(), x.data(), n);
    gelu_fast(pool, got.data(), n);
    ++g_cases;
    for (int i = 0; i < n; ++i) {
        if (got[i] != ref[i]) {  // same formula, same std::tanh: must be bit-identical
            std::fprintf(stderr, "FAIL gelu n=%d threads=%d: [%d] got %.9g want %.9g\n", n, pool.size(), i,
                         got[i], ref[i]);
            ++g_failures;
            return;
        }
    }
}

int main() {
    std::mt19937 rng(7);
    for (int threads : {1, 3, 10}) {
        ThreadPool pool(threads);
        // shapes: tiny/odd sizes, decode (M=1), GPT-2 sizes, prefill-like M
        const int shapes[][3] = {{1, 1, 1},   {2, 3, 4},     {5, 7, 6},     {1, 768, 2304}, {1, 3072, 768},
                                 {3, 17, 129}, {4, 64, 65},  {7, 33, 200},  {16, 768, 768}, {33, 100, 3072},
                                 {128, 768, 64}, {1, 5, 1000}, {9, 1, 31}};
        for (auto& s : shapes) {
            for (bool simd : {true, false}) {
                test_matmul(pool, s[0], s[1], s[2], true, simd, rng);
                test_matmul(pool, s[0], s[1], s[2], false, simd, rng);
            }
        }
        const int att[][3] = {{1, 1, 1}, {3, 2, 2}, {5, 3, 4}, {17, 12, 64}, {64, 12, 64}, {9, 4, 7}};
        for (auto& a : att) test_attention(pool, a[0], a[1], a[2], rng);
        for (int n : {1, 3072, 16384, 16385, 128 * 3072}) test_gelu(pool, n, rng);
        for (bool simd : {true, false}) {
            for (auto cv : {std::pair<int, int>{768, 1037}, {7, 9}, {3, 1}, {64, 513}, {768, 4}})
                test_lm_head(pool, cv.first, cv.second, simd, rng);
        }
    }
    if (g_failures) {
        std::printf("fast ops test: FAIL (%d of %d cases)\n", g_failures, g_cases);
        return 1;
    }
    std::printf("fast ops test: PASS (%d cases, threads 1/3/10, NEON %s)\n", g_cases,
                matmul_has_simd() ? "+ scalar" : "unavailable: scalar only");
    return 0;
}
