// CPU math ops test: compares each op in src/ops.h against NumPy reference
// values (tests/data/ops_ref.h, made by scripts/gen_ops_refs.py and
// cross-checked there against torch / Hugging Face).
//
// Each output buffer is pre-filled with NaN, with an extra guard value past
// the end. That catches ops that accumulate into the output without
// initializing it, and ops that write out of bounds.

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "ops.h"
#include "ops_ref.h"

static int g_failures = 0;
static int g_checks = 0;

constexpr float kAtol = 1e-5f;
constexpr float kRtol = 1e-5f;
constexpr float kGuard = 12345.0f;

// Output buffer of n floats, all NaN, plus one guard float at index n.
static std::vector<float> make_out(size_t n) {
    std::vector<float> v(n + 1, NAN);
    v[n] = kGuard;
    return v;
}

static void expect_close(const std::string& name, const float* got, const float* want, size_t n) {
    int bad = 0;
    for (size_t i = 0; i < n; ++i) {
        ++g_checks;
        float tol = kAtol + kRtol * std::fabs(want[i]);
        bool ok = std::isfinite(got[i]) && std::fabs(got[i] - want[i]) <= tol;
        if (!ok) {
            if (bad < 5) {
                std::fprintf(stderr, "FAIL %s[%zu]: got %.9g, expected %.9g\n", name.c_str(), i,
                             got[i], want[i]);
            }
            ++bad;
        }
    }
    if (bad) {
        if (bad > 5) std::fprintf(stderr, "FAIL %s: ... %d mismatches total\n", name.c_str(), bad);
        ++g_failures;
    } else {
        std::printf("  ok  %s (%zu values)\n", name.c_str(), n);
    }
}

static void expect_guard(const std::string& name, const std::vector<float>& out) {
    if (out.back() != kGuard) {
        std::fprintf(stderr, "FAIL %s: wrote past the end of the output\n", name.c_str());
        ++g_failures;
    }
}

// ---- matmul -----------------------------------------------------------------

static void test_matmul(const std::string& name, const float* x, const float* W, const float* b,
                        const float* y, int M, int K, int N) {
    auto out = make_out(size_t(M) * N);
    matmul(out.data(), x, W, b, M, K, N);
    expect_close(name, out.data(), y, size_t(M) * N);
    expect_guard(name, out);
}

// ---- layernorm --------------------------------------------------------------

static void test_layernorm(const std::string& name, const float* x, const float* g,
                           const float* b, const float* y, int M, int N) {
    const size_t n = size_t(M) * N;
    auto out = make_out(n);
    layernorm(out.data(), x, g, b, M, N, ref::layernorm_eps);
    expect_close(name, out.data(), y, n);
    expect_guard(name, out);

    std::vector<float> inplace(x, x + n);
    layernorm(inplace.data(), inplace.data(), g, b, M, N, ref::layernorm_eps);
    expect_close(name + " (in-place)", inplace.data(), y, n);
}

// ---- gelu -------------------------------------------------------------------

static void test_gelu() {
    const int n = ref::gelu_n;
    auto out = make_out(n);
    gelu(out.data(), ref::gelu_x, n);
    expect_close("gelu", out.data(), ref::gelu_y, n);
    expect_guard("gelu", out);

    std::vector<float> inplace(ref::gelu_x, ref::gelu_x + n);
    gelu(inplace.data(), inplace.data(), n);
    expect_close("gelu (in-place)", inplace.data(), ref::gelu_y, n);
}

// ---- softmax ----------------------------------------------------------------

static void test_softmax(const std::string& name, const float* x, const float* y, int M, int N) {
    const size_t n = size_t(M) * N;
    auto out = make_out(n);
    softmax(out.data(), x, M, N);
    expect_close(name, out.data(), y, n);
    expect_guard(name, out);

    for (int i = 0; i < M; ++i) {
        double s = 0;
        for (int j = 0; j < N; ++j) s += out[size_t(i) * N + j];
        ++g_checks;
        if (std::fabs(s - 1.0) > 1e-5) {
            std::fprintf(stderr, "FAIL %s: row %d sums to %.9g, not 1\n", name.c_str(), i, s);
            ++g_failures;
        }
    }

    std::vector<float> inplace(x, x + n);
    softmax(inplace.data(), inplace.data(), M, N);
    expect_close(name + " (in-place)", inplace.data(), y, n);
}

int main() {
    using namespace ref;

    test_matmul("matmul_small", matmul_small_x, matmul_small_W, matmul_small_b, matmul_small_y,
                matmul_small_M, matmul_small_K, matmul_small_N);
    test_matmul("matmul_nobias", matmul_nobias_x, matmul_nobias_W, nullptr, matmul_nobias_y,
                matmul_nobias_M, matmul_nobias_K, matmul_nobias_N);
    test_matmul("matmul_rand", matmul_rand_x, matmul_rand_W, matmul_rand_b, matmul_rand_y,
                matmul_rand_M, matmul_rand_K, matmul_rand_N);

    test_layernorm("layernorm_small", layernorm_small_x, layernorm_small_gamma,
                   layernorm_small_beta, layernorm_small_y, layernorm_small_M, layernorm_small_N);
    test_layernorm("layernorm_rand", layernorm_rand_x, layernorm_rand_gamma, layernorm_rand_beta,
                   layernorm_rand_y, layernorm_rand_M, layernorm_rand_N);

    test_gelu();

    test_softmax("softmax_small", softmax_small_x, softmax_small_y, softmax_small_M,
                 softmax_small_N);
    test_softmax("softmax_rand", softmax_rand_x, softmax_rand_y, softmax_rand_M, softmax_rand_N);

    if (g_failures) {
        std::fprintf(stderr, "%d test case(s) failed\n", g_failures);
        return 1;
    }
    std::printf("ops test: PASS (%d values checked)\n", g_checks);
    return 0;
}
