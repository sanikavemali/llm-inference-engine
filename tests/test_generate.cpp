// Generation test: greedy decoding must reproduce Hugging Face's greedy output exactly
// (tests/data/generate_ref.txt, from scripts/gen_generate_refs.py), with and
// without the KV cache. Also checks the tokenizer encodes the prompt to HF's ids,
// and reports tokens/sec for both modes.
//
//   test_generate <weights.bin> <gpt2-tokenizer.txt> <generate_ref.txt>
//
// Exit codes: 0 pass, 1 fail, 77 weights or tokenizer missing (CTest: skipped).

#include <algorithm>
#include <cstdio>
#include <exception>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "generate.h"
#include "loader.h"
#include "model.h"
#include "tokenizer.h"

static std::vector<int> parse_ids(const std::string& s) {
    std::vector<int> v;
    std::istringstream in(s);
    for (int x; in >> x;) v.push_back(x);
    return v;
}

static std::string from_hex(const std::string& h) {
    std::string s;
    for (size_t i = 0; i + 1 < h.size(); i += 2) s += char(std::stoi(h.substr(i, 2), nullptr, 16));
    return s;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s <weights.bin> <gpt2-tokenizer.txt> <generate_ref.txt>\n", argv[0]);
        return 1;
    }
    for (int i = 1; i <= 2; ++i) {
        if (!std::ifstream(argv[i])) {
            std::fprintf(stderr, "SKIP: %s not found\n", argv[i]);
            return 77;
        }
    }

    std::map<std::string, std::string> ref;
    {
        std::ifstream f(argv[3]);
        if (!f) { std::fprintf(stderr, "cannot open %s\n", argv[3]); return 1; }
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            size_t sp = line.find(' ');
            ref[line.substr(0, sp)] = sp == std::string::npos ? "" : line.substr(sp + 1);
        }
    }
    const std::string prompt = from_hex(ref["prompt_hex"]);
    const std::vector<int> prompt_ids = parse_ids(ref["prompt_ids"]);
    const std::vector<int> want = parse_ids(ref["greedy_ids"]);

    Weights w;
    Tokenizer tok;
    try {
        w.load(argv[1]);
        tok.load(argv[2]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: loading: %s\n", e.what());
        return 1;
    }
    GPT2 model(w);
    int failures = 0;

    std::printf("prompt: \"%s\" (%zu tokens), HF greedy: %zu tokens, min top-2 margin %s\n",
                prompt.c_str(), prompt_ids.size(), want.size(), ref["min_margin"].c_str());

    // 1. tokenizer agrees with HF on the prompt
    std::vector<int> enc = tok.encode(prompt);
    bool enc_ok = enc == prompt_ids;
    std::printf("[1] tokenizer encodes the prompt to HF's ids: %s\n", enc_ok ? "ok" : "FAIL");
    if (!enc_ok) ++failures;

    std::printf("kernels: fast, %d threads\n", model.threads());
    // 2-3. greedy generation, with and without the KV cache
    for (bool use_cache : {true, false}) {
        GenerateOptions opt;
        opt.max_new_tokens = int(want.size());
        opt.temperature = 0.0f;
        opt.top_k = 0;
        opt.use_cache = use_cache;
        opt.stop_token = tok.eot_id();
        GenerateStats st;
        std::vector<int> got = generate(model, prompt_ids, opt, nullptr, &st);

        size_t first_diff = 0;
        while (first_diff < got.size() && first_diff < want.size() && got[first_diff] == want[first_diff]) ++first_diff;
        bool ok = got == want;
        const int steps = st.new_tokens - 1;
        std::printf("[%d] greedy, KV cache %-3s: %s  (prefill %.3f s, %d decode steps at %.1f tok/s)\n",
                    use_cache ? 2 : 3, use_cache ? "on" : "off",
                    ok ? "matches HF exactly" : "FAIL", st.prefill_seconds, steps,
                    steps > 0 ? steps / st.decode_seconds : 0.0);
        if (!ok) {
            std::printf("    first difference at generated token %zu: got %d, HF %d\n", first_diff,
                        first_diff < got.size() ? got[first_diff] : -1,
                        first_diff < want.size() ? want[first_diff] : -1);
            std::printf("    got:  \"%s\"\n    want: \"%s\"\n", tok.decode(got).c_str(), tok.decode(want).c_str());
            ++failures;
        }
        if (use_cache) std::printf("    text: \"%s\"\n", tok.decode(got).c_str());
    }

    // 3b. the original naive kernels (--naive) must give the same greedy output
    {
        model.configure(ExecConfig{/*naive=*/true, 0});
        GenerateOptions opt;
        opt.max_new_tokens = int(want.size());
        opt.temperature = 0.0f;
        opt.stop_token = tok.eot_id();
        GenerateStats st;
        bool ok = generate(model, prompt_ids, opt, nullptr, &st) == want;
        std::printf("[3b] greedy, naive kernels: %s  (%.1f tok/s decode)\n", ok ? "matches HF exactly" : "FAIL",
                    (st.new_tokens - 1) / st.decode_seconds);
        if (!ok) ++failures;
        model.configure(ExecConfig{});
    }

    // 4. sampling is reproducible for a fixed seed, and top_k = 1 is greedy
    {
        GenerateOptions opt;
        opt.max_new_tokens = 8;
        opt.temperature = 0.8f;
        opt.top_k = 40;
        opt.seed = 42;
        auto a = generate(model, prompt_ids, opt);
        auto b = generate(model, prompt_ids, opt);
        opt.top_k = 1;
        auto c = generate(model, prompt_ids, opt);
        std::vector<int> greedy8(want.begin(), want.begin() + std::min<size_t>(8, want.size()));
        bool ok = a == b && c == greedy8;
        std::printf("[4] sampling: same seed -> same tokens, top-k 1 == greedy: %s\n", ok ? "ok" : "FAIL");
        if (!ok) ++failures;
    }

    if (failures) {
        std::printf("generate test: FAIL (%d check(s))\n", failures);
        return 1;
    }
    std::printf("generate test: PASS\n");
    return 0;
}
