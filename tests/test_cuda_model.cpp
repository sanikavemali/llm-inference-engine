// GPU forward-pass test: GPT2Cuda vs Hugging Face, for both matmul kernels (naive, tiled).
//
//   test_cuda_model <weights.bin> <acts.bin> <generate_ref.txt>
//
// For each matmul kernel:
//   1. forward(): every hooked stage vs HF's activations, in forward order (same stages and
//      tolerance as test_model). Prints the first stage that diverges.
//   2. The predicted next token equals HF's.
//   3. KV cache on the GPU: prefill + one-token decode steps give the same last-row logits
//      as forward() on the whole prefix.
//   4. Greedy generation through CudaDecoder reproduces HF's 40 greedy tokens exactly.
//
// Exit codes: 0 pass, 1 fail, 77 no CUDA device or a required file is missing (skipped).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "generate.h"
#include "gpu.h"
#include "gpu_model.h"
#include "loader.h"

constexpr double kTol = 2e-3;  // |got - ref| <= kTol * (1 + |ref|), as in test_model

struct Diff {
    double max_abs = 0, max_scaled = 0;
    size_t worst = 0;
    bool finite = true;
    bool ok() const { return finite && max_scaled <= kTol; }
};

static Diff compare(const float* got, const float* ref, size_t n) {
    Diff d;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i])) {
            d.finite = false;
            d.worst = i;
            break;
        }
        double e = std::fabs(double(got[i]) - double(ref[i]));
        double s = e / (1.0 + std::fabs(double(ref[i])));
        d.max_abs = std::max(d.max_abs, e);
        if (s > d.max_scaled) {
            d.max_scaled = s;
            d.worst = i;
        }
    }
    return d;
}

static std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    std::istringstream in(s);
    for (int x; in >> x;) v.push_back(x);
    return v;
}

static int argmax(const float* x, int n) { return int(std::max_element(x, x + n) - x); }

// Runs checks 1-4 for one matmul kernel; returns the number of failed checks.
static int run_checks(GPT2Cuda& model, const Weights& ref, const std::vector<int>& tokens,
                      const std::vector<int>& gen_prompt, const std::vector<int>& gen_want) {
    const Config& cfg = model.config();
    const int T = int(tokens.size()), V = int(cfg.vocab_size), L = int(cfg.n_layer);
    int failures = 0;

    // ---- 1. stages vs HF ----
    std::map<std::string, std::vector<float>> got;
    std::map<std::string, int> got_cols;
    std::vector<float> logits(size_t(T) * V);
    model.forward(tokens.data(), T, logits.data(),
                  [&](const std::string& name, const float* data, int rows, int cols) {
                      got[name].assign(data, data + size_t(rows) * cols);
                      got_cols[name] = cols;
                  });
    got["logits"] = logits;
    got_cols["logits"] = V;

    std::vector<std::string> stages = {"embed"};
    for (int i = 0; i < L; ++i)
        for (const char* s : {"ln_1", "qkv", "attn_heads", "attn", "ln_2", "mlp", "out"})
            stages.push_back("h." + std::to_string(i) + "." + s);
    stages.push_back("ln_f");
    stages.push_back("logits");

    std::string first_bad;
    int n_bad = 0;
    double worst_scaled = 0;
    for (const std::string& s : stages) {
        const Tensor& r = ref.get(s);
        auto it = got.find(s);
        bool ok;
        if (it == got.end() || got_cols[s] != int(r.shape.back()) || it->second.size() != r.numel()) {
            std::printf("    %-18s %s\n", s.c_str(), it == got.end() ? "MISSING" : "shape mismatch");
            ok = false;
        } else {
            Diff d = compare(it->second.data(), r.data, r.numel());
            worst_scaled = std::max(worst_scaled, d.max_scaled);
            ok = d.ok();
            if (!ok) {
                const int cols = got_cols[s];
                std::printf("    %-18s FAIL  max scaled %.3e at [%zu, %zu]: got %.6g, ref %.6g%s\n",
                            s.c_str(), d.max_scaled, d.worst / cols, d.worst % cols,
                            it->second[d.worst], r.data[d.worst], d.finite ? "" : " (non-finite)");
            }
        }
        if (!ok) {
            if (first_bad.empty()) first_bad = s;
            ++n_bad;
        }
    }
    if (n_bad) {
        std::printf("  [1] stages vs HF: FAIL, first divergence %s (%d of %zu stages)\n",
                    first_bad.c_str(), n_bad, stages.size());
        ++failures;
    } else {
        std::printf("  [1] stages vs HF: all %zu match (worst scaled error %.2e, tolerance %.0e)\n",
                    stages.size(), worst_scaled, kTol);
    }

    // ---- 2. next token ----
    {
        const int got_tok = argmax(&logits[size_t(T - 1) * V], V);
        const int want = int(ref.get("next_token").data[0]);
        std::printf("  [2] next token: got %d, HF %d  %s\n", got_tok, want, got_tok == want ? "ok" : "FAIL");
        if (got_tok != want) ++failures;
    }

    // ---- 3. KV cache vs full forward ----
    {
        const int P = std::max(1, T / 2);
        std::vector<float> step(V);
        double max_abs = 0;
        bool tok_ok = true;
        model.reset_cache();
        model.forward_cached(tokens.data(), P, step.data());  // prefill
        auto check_row = [&](int row) {
            const float* want = &logits[size_t(row) * V];
            for (int v = 0; v < V; ++v) max_abs = std::max(max_abs, double(std::fabs(step[v] - want[v])));
            tok_ok = tok_ok && argmax(step.data(), V) == argmax(want, V);
        };
        check_row(P - 1);
        for (int t = P; t < T; ++t) {
            model.forward_cached(&tokens[t], 1, step.data());
            check_row(t);
        }
        const bool ok = max_abs <= 1e-3 && tok_ok && model.cache_len() == T;
        std::printf("  [3] KV cache: prefill %d + decode %d vs full forward: max abs %.3e  %s\n", P,
                    T - P, max_abs, ok ? "ok" : "FAIL");
        if (!ok) ++failures;
    }

    // ---- 4. greedy generation vs HF ----
    {
        CudaDecoder dec(model);
        GenerateOptions opt;
        opt.max_new_tokens = int(gen_want.size());
        opt.temperature = 0.0f;
        opt.top_k = 0;
        GenerateStats st;
        std::vector<int> out = generate(dec, gen_prompt, opt, nullptr, &st);
        size_t match = 0;
        while (match < out.size() && match < gen_want.size() && out[match] == gen_want[match]) ++match;
        const bool ok = out == gen_want;
        std::printf("  [4] greedy %zu tokens vs HF: %s (%zu match)  decode %.1f tok/s\n", gen_want.size(),
                    ok ? "ok" : "FAIL", match,
                    st.decode_seconds > 0 ? (st.new_tokens - 1) / st.decode_seconds : 0.0);
        if (!ok) ++failures;
    }
    return failures;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <weights.bin> <acts.bin> <generate_ref.txt>\n", argv[0]);
        return 1;
    }
    if (!gpu::available()) {
        std::fprintf(stderr, "SKIP: no CUDA device\n");
        return 77;
    }
    for (int i = 1; i <= 2; ++i) {
        if (!std::ifstream(argv[i])) {
            std::fprintf(stderr, "SKIP: %s not found\n", argv[i]);
            return 77;
        }
    }

    std::map<std::string, std::string> gref;
    {
        std::ifstream f(argv[3]);
        if (!f) {
            std::fprintf(stderr, "cannot open %s\n", argv[3]);
            return 1;
        }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            size_t sp = line.find(' ');
            gref[line.substr(0, sp)] = sp == std::string::npos ? "" : line.substr(sp + 1);
        }
    }

    try {
        Weights w, ref;
        w.load(argv[1]);
        ref.load(argv[2]);
        std::vector<int> tokens;
        const Tensor& tk = ref.get("tokens");
        for (size_t i = 0; i < tk.numel(); ++i) tokens.push_back(int(tk.data[i]));

        std::printf("device: %s\n", gpu::device_name().c_str());
        GPT2Cuda model(w);
        int failures = 0;
        for (GpuMatmul mm : {GpuMatmul::Naive, GpuMatmul::Tiled}) {
            model.set_matmul(mm);
            std::printf("\nmatmul: %s\n", mm == GpuMatmul::Naive ? "naive" : "tiled");
            failures += run_checks(model, ref, tokens, parse_ids(gref["prompt_ids"]),
                                   parse_ids(gref["greedy_ids"]));
        }
        std::printf("\n%s (%d failed checks)\n", failures ? "FAIL" : "PASS", failures);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
