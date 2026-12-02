// Each CUDA kernel vs the CPU op of the same name, on random inputs.
//
//   test_cuda_kernels
//
// Shapes include sizes that are not multiples of the 16x16 tile or of the 32-thread warp
// (1, 3, 17, 33, ...), single rows, rows longer than a block (layernorm/softmax N = 1000 with
// 256 threads), softmax rows containing -inf (the causal mask), and attention at the
// kMaxKeys boundary.
//
// Tolerances: the GPU sums in a different order than the CPU (and the CPU layernorm
// accumulates in double), so results agree to float32 rounding, not bit-for-bit:
//   matmul        |got - want| <= 1e-5 * sum_k |x_ik * w_kj| + 1e-6   (rounding bound)
//   others        |got - want| <= 1e-4 * (1 + |want|)
//
// Exit codes: 0 pass, 1 fail, 77 no CUDA device (skipped).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "attention.h"
#include "attention_kv.h"
#include "gpu.h"
#include "ops.h"

static std::mt19937 rng(1234);
static int g_cases = 0, g_failures = 0;

static std::vector<float> rand_vec(size_t n, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng);
    return v;
}

template <class T>
static gpu::DeviceArray<T> to_dev(const std::vector<T>& h) {
    gpu::DeviceArray<T> d(h.size());
    d.upload(h.data(), h.size());
    return d;
}

static std::vector<float> to_host(const gpu::DeviceArray<float>& d) {
    std::vector<float> h(d.size());
    d.download(h.data(), h.size());
    return h;
}

// Compares element-wise with per-element bound tol[i] (or a scalar relative tolerance).
static void report(const std::string& name, const std::vector<float>& got, const std::vector<float>& want,
                   const std::vector<double>& bound) {
    ++g_cases;
    double worst = 0;  // max error / bound
    size_t wi = 0;
    bool finite = true;
    for (size_t i = 0; i < want.size(); ++i) {
        if (std::isfinite(want[i]) != std::isfinite(got[i])) {
            finite = false;
            wi = i;
            break;
        }
        if (!std::isfinite(want[i])) continue;
        double r = std::fabs(double(got[i]) - want[i]) / bound[i];
        if (r > worst) {
            worst = r;
            wi = i;
        }
    }
    const bool ok = finite && worst <= 1.0;
    if (!ok) {
        ++g_failures;
        std::printf("  FAIL %-44s at %zu: got %.8g want %.8g (error/bound %.2f)\n", name.c_str(), wi,
                    got[wi], want[wi], worst);
    } else {
        std::printf("  ok   %-44s error/bound %.3f\n", name.c_str(), worst);
    }
}

static std::vector<double> rel_bound(const std::vector<float>& want, double tol = 1e-4) {
    std::vector<double> b(want.size());
    for (size_t i = 0; i < want.size(); ++i) b[i] = tol * (1.0 + std::fabs(double(want[i])));
    return b;
}

static void test_matmul(int M, int K, int N, bool bias) {
    auto x = rand_vec(size_t(M) * K), W = rand_vec(size_t(K) * N), b = rand_vec(N);
    std::vector<float> zero(N, 0.0f), want(size_t(M) * N);
    matmul(want.data(), x.data(), W.data(), bias ? b.data() : zero.data(), M, K, N);

    std::vector<double> bound(want.size());
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += std::fabs(double(x[size_t(i) * K + k]) * W[size_t(k) * N + j]);
            bound[size_t(i) * N + j] = 1e-5 * s + 1e-6;
        }

    auto dx = to_dev(x), dW = to_dev(W), db = to_dev(b);
    gpu::DeviceArray<float> dout(want.size());
    char shape[96];
    std::snprintf(shape, sizeof shape, "%dx%d @ %dx%d%s", M, K, K, N, bias ? " + b" : "");
    gpu::matmul_naive(dout.get(), dx.get(), dW.get(), bias ? db.get() : nullptr, M, K, N);
    report(std::string("matmul_naive ") + shape, to_host(dout), want, bound);
    gpu::matmul_tiled(dout.get(), dx.get(), dW.get(), bias ? db.get() : nullptr, M, K, N);
    report(std::string("matmul_tiled ") + shape, to_host(dout), want, bound);
    gpu::matvec(dout.get(), dx.get(), dW.get(), bias ? db.get() : nullptr, M, K, N);
    report(std::string("matvec       ") + shape, to_host(dout), want, bound);
}

static void test_layernorm(int M, int N) {
    auto x = rand_vec(size_t(M) * N, -3.0f, 5.0f), g = rand_vec(N), b = rand_vec(N);
    std::vector<float> want(x.size());
    layernorm(want.data(), x.data(), g.data(), b.data(), M, N);
    auto dx = to_dev(x), dg = to_dev(g), db = to_dev(b);
    gpu::DeviceArray<float> dout(x.size());
    gpu::layernorm(dout.get(), dx.get(), dg.get(), db.get(), M, N);
    report("layernorm " + std::to_string(M) + "x" + std::to_string(N), to_host(dout), want, rel_bound(want));
    gpu::layernorm(dx.get(), dx.get(), dg.get(), db.get(), M, N);  // in place
    report("layernorm in place " + std::to_string(M) + "x" + std::to_string(N), to_host(dx), want,
           rel_bound(want));
}

static void test_softmax(int M, int N, bool masked) {
    auto x = rand_vec(size_t(M) * N, -10.0f, 10.0f);
    if (masked)  // causal-mask pattern: row i keeps columns 0..i (at least one finite per row)
        for (int i = 0; i < M; ++i)
            for (int j = i + 1; j < N; ++j) x[size_t(i) * N + j] = -std::numeric_limits<float>::infinity();
    std::vector<float> want(x.size());
    softmax(want.data(), x.data(), M, N);
    auto dx = to_dev(x);
    gpu::DeviceArray<float> dout(x.size());
    gpu::softmax(dout.get(), dx.get(), M, N);
    report("softmax " + std::to_string(M) + "x" + std::to_string(N) + (masked ? " causal -inf" : ""),
           to_host(dout), want, rel_bound(want));
}

static void test_gelu(int n) {
    auto x = rand_vec(n, -6.0f, 6.0f);
    std::vector<float> want(n);
    gelu(want.data(), x.data(), n);
    auto dx = to_dev(x);
    gpu::gelu(dx.get(), n);
    report("gelu n=" + std::to_string(n), to_host(dx), want, rel_bound(want, 1e-5));
}

static void test_residual(int n) {
    auto x = rand_vec(n), y = rand_vec(n);
    std::vector<float> want(n);
    for (int i = 0; i < n; ++i) want[i] = x[i] + y[i];
    auto dx = to_dev(x), dy = to_dev(y);
    gpu::residual_add(dx.get(), dy.get(), n);
    report("residual_add n=" + std::to_string(n), to_host(dx), want, rel_bound(want, 1e-7));
}

static void test_embed(int T, int pos0, int C, int V, int n_ctx) {
    auto wte = rand_vec(size_t(V) * C), wpe = rand_vec(size_t(n_ctx) * C);
    std::vector<int> tok(T);
    std::uniform_int_distribution<int> d(0, V - 1);
    for (int& t : tok) t = d(rng);
    std::vector<float> want(size_t(T) * C);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c)
            want[size_t(t) * C + c] = wte[size_t(tok[t]) * C + c] + wpe[size_t(pos0 + t) * C + c];
    auto dwte = to_dev(wte), dwpe = to_dev(wpe);
    auto dtok = to_dev(tok);
    gpu::DeviceArray<float> dout(want.size());
    gpu::embed(dout.get(), dtok.get(), dwte.get(), dwpe.get(), T, pos0, C);
    report("embed T=" + std::to_string(T) + " pos0=" + std::to_string(pos0) + " C=" + std::to_string(C),
           to_host(dout), want, rel_bound(want, 1e-7));
}

// Uncached: q, K, V all inside one qkv buffer [T, 3C] (stride 3C), vs attention().
static void test_attention_full(int T, int H, int hd) {
    const int C = H * hd;
    auto qkv = rand_vec(size_t(T) * 3 * C, -2.0f, 2.0f);
    std::vector<float> want(size_t(T) * C);
    attention(want.data(), qkv.data(), T, H, hd);
    auto d = to_dev(qkv);
    gpu::DeviceArray<float> dout(want.size());
    gpu::attention(dout.get(), d.get(), 3 * C, d.get() + C, d.get() + 2 * C, 3 * C, T, 0, H, hd);
    report("attention T=" + std::to_string(T) + " H=" + std::to_string(H) + " hd=" + std::to_string(hd),
           to_host(dout), want, rel_bound(want));
}

// Cached: T new queries at positions pos0.. against a K/V cache [pos0+T, C], vs attention_kv().
static void test_attention_cached(int T, int pos0, int H, int hd) {
    const int C = H * hd, n = pos0 + T;
    auto q = rand_vec(size_t(T) * 3 * C, -2.0f, 2.0f);  // stride 3C, like the qkv buffer
    auto K = rand_vec(size_t(n) * C, -2.0f, 2.0f), V = rand_vec(size_t(n) * C, -2.0f, 2.0f);
    std::vector<float> want(size_t(T) * C);
    attention_kv(want.data(), q.data(), 3 * C, K.data(), V.data(), T, pos0, H, hd);
    auto dq = to_dev(q), dK = to_dev(K), dV = to_dev(V);
    gpu::DeviceArray<float> dout(want.size());
    gpu::attention(dout.get(), dq.get(), 3 * C, dK.get(), dV.get(), C, T, pos0, H, hd);
    report("attention cached T=" + std::to_string(T) + " pos0=" + std::to_string(pos0) + " H=" +
               std::to_string(H) + " hd=" + std::to_string(hd),
           to_host(dout), want, rel_bound(want));
}

int main() {
    if (!gpu::available()) {
        std::fprintf(stderr, "SKIP: no CUDA device\n");
        return 77;
    }
    try {
        std::printf("device: %s\n", gpu::device_name().c_str());

        std::printf("\nmatmul (naive, tiled, matvec)\n");
        const int shapes[][3] = {{1, 1, 1},  {2, 3, 4},   {16, 16, 16}, {17, 33, 15}, {3, 17, 33},
                                 {33, 65, 17}, {1, 768, 2304}, {11, 768, 3072}, {11, 3072, 768},
                                 {130, 768, 768}, {2, 768, 50257}, {1, 768, 50257},
                                 {1, 3072, 768}, {1, 5, 257}};
        for (auto& s : shapes) test_matmul(s[0], s[1], s[2], /*bias=*/true);
        test_matmul(5, 40, 23, /*bias=*/false);

        std::printf("\nlayernorm\n");
        for (auto mn : {std::pair<int, int>{1, 1}, {1, 5}, {3, 33}, {11, 768}, {4, 1000}}) test_layernorm(mn.first, mn.second);

        std::printf("\nsoftmax\n");
        for (auto mn : {std::pair<int, int>{1, 1}, {2, 7}, {12, 11}, {3, 1000}}) test_softmax(mn.first, mn.second, false);
        test_softmax(11, 11, true);
        test_softmax(5, 300, true);

        std::printf("\ngelu, residual_add, embed\n");
        for (int n : {1, 255, 257, 33792}) test_gelu(n);
        for (int n : {1, 1000, 8448}) test_residual(n);
        test_embed(1, 0, 8, 10, 16);
        test_embed(11, 0, 768, 1000, 1024);
        test_embed(1, 1023, 768, 50257, 1024);

        std::printf("\nattention\n");
        test_attention_full(1, 1, 1);
        test_attention_full(3, 2, 2);
        test_attention_full(5, 3, 4);
        test_attention_full(11, 12, 64);
        test_attention_full(200, 12, 64);  // more keys than threads per block
        test_attention_cached(1, 7, 3, 4);
        test_attention_cached(3, 10, 12, 64);
        test_attention_cached(1, 1023, 12, 64);  // last position: kMaxKeys keys
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("\n%s: %d of %d cases failed\n", g_failures ? "FAIL" : "PASS", g_failures, g_cases);
    return g_failures ? 1 : 0;
}
