// Forward-pass test: compares the C++ GPT-2 against Hugging Face, stage by stage.
//
//   test_model <weights.bin> <acts.bin>
//
// acts.bin comes from scripts/gen_model_refs.py. It uses the same format as the
// weights, so it is read with the engine's own Weights loader.
//
// Checks, in order:
//   1. attention() alone: for every layer, feed it HF's qkv and compare with HF's
//      merged heads. This isolates attention from every other part of the model.
//   2. forward(): every hooked stage vs HF, in forward order. Prints the first
//      stage that diverges.
//   3. The predicted next token (argmax of the last logits row) equals HF's.
//   4. Causality: logits for a prefix equal the first rows of the full run.
//   5. KV cache: prefill + one-token decode steps give the same logits as forward().
//
// Tolerance (per element): |got - ref| <= kTol * (1 + |ref|). Measured float32-vs-float64
// noise in HF peaks at about 1.5e-4 on this scale (gen_model_refs.py --calibrate).
//
// Exit codes: 0 pass, 1 fail, 77 a required file is missing (CTest: skipped).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <map>
#include <string>
#include <vector>

#include "attention.h"
#include "loader.h"
#include "model.h"

constexpr double kTol = 2e-3;

struct Diff {
    double max_abs = 0;     // max |got - ref|
    double max_scaled = 0;  // max |got - ref| / (1 + |ref|)
    size_t worst = 0;       // index of max_scaled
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

static bool file_exists(const std::string& p) {
    if (std::FILE* f = std::fopen(p.c_str(), "rb")) {
        std::fclose(f);
        return true;
    }
    return false;
}

static void print_row(const std::string& name, int rows, int cols, const Diff& d,
                      const float* got, const float* ref) {
    if (!d.finite) {
        std::printf("  %-18s [%d x %d]  FAIL  non-finite value at [%zu, %zu]\n", name.c_str(),
                    rows, cols, d.worst / cols, d.worst % cols);
        return;
    }
    std::printf("  %-18s [%d x %d]  %-4s  max abs %.3e  max scaled %.3e", name.c_str(), rows,
                cols, d.ok() ? "ok" : "FAIL", d.max_abs, d.max_scaled);
    if (!d.ok()) {
        std::printf("  worst [%zu, %zu]: got %.6g, ref %.6g", d.worst / cols, d.worst % cols,
                    got[d.worst], ref[d.worst]);
    }
    std::printf("\n");
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <weights.bin> <acts.bin>\n", argv[0]);
        return 1;
    }
    for (int i = 1; i <= 2; ++i) {
        if (!file_exists(argv[i])) {
            std::fprintf(stderr,
                         "SKIP: %s not found (run scripts/export_weights.py and "
                         "scripts/gen_model_refs.py)\n",
                         argv[i]);
            return 77;
        }
    }

    Weights w, ref;
    std::vector<int> tokens;
    try {
        w.load(argv[1]);
        ref.load(argv[2]);
        const Tensor& tk = ref.get("tokens");
        for (size_t i = 0; i < tk.numel(); ++i) tokens.push_back(int(tk.data[i]));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: loading: %s\n", e.what());
        return 1;
    }

    const int T = int(tokens.size());
    const int C = int(w.config.n_embd), V = int(w.config.vocab_size);
    const int H = int(w.config.n_head), hd = C / H, L = int(w.config.n_layer);
    int failures = 0;

    std::printf("prompt tokens (%d):", T);
    for (int t : tokens) std::printf(" %d", t);
    std::printf("\n");

    // ---- 1. attention() in isolation, on HF's own inputs ----
    std::printf("\n[1] attention() alone: HF qkv -> your attention() vs HF merged heads\n");
    {
        std::vector<float> out(size_t(T) * C);
        int bad = 0;
        for (int i = 0; i < L; ++i) {
            const std::string p = "h." + std::to_string(i) + ".";
            const float* qkv = ref.get(p + "qkv").data;
            const float* want = ref.get(p + "attn_heads").data;
            std::fill(out.begin(), out.end(), NAN);
            attention(out.data(), qkv, T, H, hd);
            Diff d = compare(out.data(), want, out.size());
            if (!d.ok() || i == 0 || i == L - 1) print_row(p + "attn_heads", T, C, d, out.data(), want);
            if (!d.ok()) ++bad;
        }
        if (bad) {
            std::printf("  -> attention() wrong in %d of %d layers\n", bad, L);
            ++failures;
        } else {
            std::printf("  -> all %d layers ok\n", L);
        }
    }

    // ---- 2. full forward pass, stage by stage ----
    std::printf("\n[2] forward pass vs HF, stage by stage (tolerance %.0e scaled)\n", kTol);
    GPT2 model(w);
    std::vector<float> logits(size_t(T) * V);
    std::map<std::string, std::vector<float>> got;
    std::map<std::string, int> got_cols;
    model.forward(tokens.data(), T, logits.data(),
                  [&](const std::string& name, const float* data, int rows, int cols) {
                      got[name].assign(data, data + size_t(rows) * cols);
                      got_cols[name] = cols;
                  });
    got["logits"] = logits;
    got_cols["logits"] = V;

    std::vector<std::string> stages = {"embed"};
    for (int i = 0; i < L; ++i) {
        for (const char* s : {"ln_1", "qkv", "attn_heads", "attn", "ln_2", "mlp", "out"})
            stages.push_back("h." + std::to_string(i) + "." + s);
    }
    stages.push_back("ln_f");
    stages.push_back("logits");

    std::string first_bad;
    int n_bad = 0;
    for (const std::string& s : stages) {
        const Tensor& r = ref.get(s);
        const int cols = int(r.shape.back());
        auto it = got.find(s);
        if (it == got.end()) {
            std::printf("  %-18s MISSING (hook never called)\n", s.c_str());
            if (first_bad.empty()) first_bad = s;
            ++n_bad;
            continue;
        }
        if (got_cols[s] != cols || it->second.size() != r.numel()) {
            std::printf("  %-18s FAIL  shape mismatch\n", s.c_str());
            if (first_bad.empty()) first_bad = s;
            ++n_bad;
            continue;
        }
        Diff d = compare(it->second.data(), r.data, r.numel());
        print_row(s, T, cols, d, it->second.data(), r.data);
        if (!d.ok()) {
            if (first_bad.empty()) first_bad = s;
            ++n_bad;
        }
    }
    if (n_bad) {
        std::printf("  -> first divergence: %s  (%d of %zu stages fail)\n", first_bad.c_str(),
                    n_bad, stages.size());
        ++failures;
    } else {
        std::printf("  -> all %zu stages match\n", stages.size());
    }

    // ---- 3. next token ----
    {
        const float* last = logits.data() + size_t(T - 1) * V;
        int argmax = int(std::max_element(last, last + V) - last);
        int want = int(ref.get("next_token").data[0]);
        std::printf("\n[3] next token: got %d, HF %d  %s\n", argmax, want,
                    argmax == want ? "ok" : "FAIL");
        if (argmax != want) ++failures;
    }

    // ---- 4. causality ----
    {
        const int Tp = std::max(1, T - 3);
        std::vector<float> lp(size_t(Tp) * V);
        model.forward(tokens.data(), Tp, lp.data());
        Diff d = compare(lp.data(), logits.data(), lp.size());
        // Same ops on the same rows: should be (near) bit-identical.
        bool ok = d.finite && d.max_scaled <= 1e-5;
        std::printf("\n[4] causality: logits for first %d tokens alone vs full run: max abs %.3e  %s\n",
                    Tp, d.max_abs, ok ? "ok" : "FAIL (future tokens leak into earlier rows?)");
        if (!ok) ++failures;
    }

    // ---- 5. KV cache: prefill half the prompt, then decode one token at a time ----
    {
        KVCache cache = model.make_cache();
        std::vector<float> step(V);
        const int split = T / 2;
        double worst = 0;
        bool ok = true;
        model.forward_cached(tokens.data(), split, cache, step.data());
        auto check_row = [&](int row) {
            Diff d = compare(step.data(), logits.data() + size_t(row) * V, V);
            worst = std::max(worst, d.max_abs);
            if (!d.finite || d.max_scaled > 1e-5) {
                std::printf("  KV mismatch at position %d: max abs %.3e\n", row, d.max_abs);
                ok = false;
            }
        };
        check_row(split - 1);
        for (int t = split; t < T; ++t) {
            model.forward_cached(&tokens[t], 1, cache, step.data());
            check_row(t);
        }
        if (cache.len != T) {
            std::printf("  cache.len = %d after %d tokens\n", cache.len, T);
            ok = false;
        }
        std::printf("\n[5] KV cache: prefill %d + decode %d one at a time vs full forward: max abs %.3e  %s\n",
                    split, T - split, worst, ok ? "ok" : "FAIL");
        if (!ok) ++failures;
    }

    if (failures) {
        std::printf("\nmodel test: FAIL (%d check(s))\n", failures);
        return 1;
    }
    std::printf("\nmodel test: PASS\n");
    return 0;
}
