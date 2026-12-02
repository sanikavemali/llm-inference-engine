// gpt2: generate text from a prompt, streaming tokens as they are produced.
//
//   ./build/gpt2 "Alan Turing was" --max-tokens 50 --temperature 0.8 --top-k 40
//   ./build/gpt2 "Alan Turing was" --greedy
//   ./build/gpt2 "Alan Turing was" --no-cache       # recompute everything each step
//   ./build/gpt2 --bench                            # prefill/decode tok/s + per-op breakdown
//
// Generated text goes to stdout; timing stats go to stderr.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <random>
#include <string>

#include "bench.h"
#include "generate.h"
#include "ops_fast.h"
#include "loader.h"
#include "model.h"
#include "tokenizer.h"

#ifndef GPT2_DEFAULT_WEIGHTS
#define GPT2_DEFAULT_WEIGHTS "weights/gpt2-124M.bin"
#endif
#ifndef GPT2_DEFAULT_TOKENIZER
#define GPT2_DEFAULT_TOKENIZER "weights/gpt2-tokenizer.txt"
#endif

static void usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s \"prompt\" [options]\n"
                 "  --max-tokens N     tokens to generate (default 50)\n"
                 "  --temperature T    sampling temperature (default 0.8); 0 = greedy\n"
                 "  --top-k K          sample from the K most likely tokens (default 40); 0 = all\n"
                 "  --greedy           always pick the most likely token (same as --temperature 0)\n"
                 "  --seed S           RNG seed (default: random, printed in the stats)\n"
                 "  --no-cache         disable the KV cache (re-run the full sequence every step)\n"
                 "  --no-stop          keep going after <|endoftext|>\n"
                 "benchmark (no prompt needed):\n"
                 "  --bench            measure prefill/decode tok/s and per-op time\n"
                 "  --runs N           measured runs (default 5, after 1 warmup)\n"
                 "  --prompt-tokens N  prefill length (default 128)\n"
                 "  --gen-tokens N     decode steps (default 64)\n"
                 "common:\n"
                 "  --naive            use the original single-threaded kernels (before/after)\n"
                 "  --threads N        threads for the optimized kernels (default: performance cores)\n"
                 "  --no-simd          optimized kernels without NEON (multithreading only)\n"
                 "  --weights PATH     (default %s)\n"
                 "  --tokenizer PATH   (default %s)\n",
                 argv0, GPT2_DEFAULT_WEIGHTS, GPT2_DEFAULT_TOKENIZER);
}

static std::string kernel_desc(const GPT2& m) {
    if (m.exec().naive) return "naive (single-threaded)";
    std::string d = "fast, " + std::to_string(m.threads()) + " threads";
    d += m.exec().simd && matmul_has_simd() ? ", NEON" : ", no SIMD";
    return d;
}

int main(int argc, char** argv) {
    using clock = std::chrono::steady_clock;
    std::string prompt, weights_path = GPT2_DEFAULT_WEIGHTS, tok_path = GPT2_DEFAULT_TOKENIZER;
    GenerateOptions opt;
    bool have_prompt = false, have_seed = false, stop_at_eot = true, bench = false;
    BenchOptions bopt;
    ExecConfig exec;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        try {
            if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
            else if (a == "--max-tokens") opt.max_new_tokens = std::stoi(value());
            else if (a == "--temperature") opt.temperature = std::stof(value());
            else if (a == "--top-k") opt.top_k = std::stoi(value());
            else if (a == "--greedy") opt.temperature = 0.0f;
            else if (a == "--seed") { opt.seed = std::stoull(value()); have_seed = true; }
            else if (a == "--no-cache") opt.use_cache = false;
            else if (a == "--no-stop") stop_at_eot = false;
            else if (a == "--bench") bench = true;
            else if (a == "--naive") exec.naive = true;
            else if (a == "--threads") exec.threads = std::stoi(value());
            else if (a == "--no-simd") exec.simd = false;
            else if (a == "--runs") bopt.runs = std::stoi(value());
            else if (a == "--prompt-tokens") bopt.prompt_tokens = std::stoi(value());
            else if (a == "--gen-tokens") bopt.gen_tokens = std::stoi(value());
            else if (a == "--weights") weights_path = value();
            else if (a == "--tokenizer") tok_path = value();
            else if (a.rfind("--", 0) == 0) { std::fprintf(stderr, "unknown option %s\n", a.c_str()); usage(argv[0]); return 2; }
            else if (!have_prompt) { prompt = a; have_prompt = true; }
            else { std::fprintf(stderr, "unexpected argument: %s\n", a.c_str()); return 2; }
        } catch (const std::exception&) {
            std::fprintf(stderr, "bad value for %s\n", a.c_str());
            return 2;
        }
    }
    if (!bench && (!have_prompt || prompt.empty())) { usage(argv[0]); return 2; }
    if (opt.max_new_tokens < 1) { std::fprintf(stderr, "--max-tokens must be >= 1\n"); return 2; }
    if (!have_seed) opt.seed = (uint64_t(std::random_device{}()) << 32) | std::random_device{}();

    try {
        auto t0 = clock::now();
        Weights w;
        w.load(weights_path);
        GPT2 model(w);
        model.configure(exec);
        Tokenizer tok;
        tok.load(tok_path);
        double load_s = std::chrono::duration<double>(clock::now() - t0).count();

        if (bench) {
            bopt.label = kernel_desc(model);
            return run_benchmark(model, tok, bopt);
        }

        if (stop_at_eot) opt.stop_token = tok.eot_id();
        std::vector<int> ids = tok.encode(prompt);
        if (ids.empty()) { std::fprintf(stderr, "prompt encodes to zero tokens\n"); return 2; }

        std::fwrite(prompt.data(), 1, prompt.size(), stdout);
        std::fflush(stdout);

        GenerateStats st;
        generate(model, ids, opt, [&](int id) {
            if (id == tok.eot_id()) return;  // don't print the literal "<|endoftext|>"
            const std::string& b = tok.token_bytes(id);
            std::fwrite(b.data(), 1, b.size(), stdout);
            std::fflush(stdout);
        }, &st);
        std::printf("\n");
        std::fflush(stdout);

        const int decode_steps = st.new_tokens - 1;
        std::fprintf(stderr, "\n--\n");
        std::fprintf(stderr, "load:     %.2f s (weights + tokenizer)\n", load_s);
        std::fprintf(stderr, "kernels:  %s\n", kernel_desc(model).c_str());
        std::fprintf(stderr, "prompt:   %d tokens in %.3f s (%.1f tok/s), = time to first token\n",
                     st.prompt_tokens, st.prefill_seconds, st.prompt_tokens / st.prefill_seconds);
        if (decode_steps > 0) {
            std::fprintf(stderr, "generate: %d tokens in %.3f s -> %.1f tok/s  [KV cache %s]\n",
                         decode_steps, st.decode_seconds, decode_steps / st.decode_seconds,
                         opt.use_cache ? "on" : "off");
        }
        if (opt.temperature <= 0) {
            std::fprintf(stderr, "sampling: greedy\n");
        } else {
            std::fprintf(stderr, "sampling: temperature %.2f, top-k %d, seed %llu\n", opt.temperature,
                         opt.top_k, (unsigned long long)opt.seed);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
