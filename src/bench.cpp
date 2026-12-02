#include "bench.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#include "profile.h"

namespace {

using clock_type = std::chrono::steady_clock;

const char* kPassage =
    "The history of computing is a story of people building machines to think faster than they "
    "could alone. Early mechanical calculators added and multiplied numbers with gears, while "
    "later electronic computers replaced the gears with vacuum tubes and then transistors. Each "
    "step made machines smaller, cheaper and far more capable, until a phone in your pocket "
    "could outperform the room-sized machines of the past. ";

double seconds_since(clock_type::time_point t0) {
    return std::chrono::duration<double>(clock_type::now() - t0).count();
}

struct Stat {
    double mean = 0, sd = 0;
};

Stat stats(const std::vector<double>& v) {
    Stat s;
    for (double x : v) s.mean += x;
    s.mean /= v.size();
    for (double x : v) s.sd += (x - s.mean) * (x - s.mean);
    s.sd = v.size() > 1 ? std::sqrt(s.sd / (v.size() - 1)) : 0.0;
    return s;
}

int argmax(const std::vector<float>& v) {
    return int(std::max_element(v.begin(), v.end()) - v.begin());
}

}  // namespace

int run_benchmark(GPT2& model, const Tokenizer& tok, const BenchOptions& opt) {
    const int V = int(model.config().vocab_size);
    const int P = opt.prompt_tokens, G = opt.gen_tokens;
    if (P < 1 || G < 1 || opt.runs < 1 || P + G > int(model.config().n_ctx)) {
        std::fprintf(stderr, "bench: need prompt >= 1, gen >= 1, runs >= 1, prompt + gen <= %u\n",
                     model.config().n_ctx);
        return 2;
    }

    // A fixed, realistic prompt of exactly P tokens.
    std::vector<int> prompt;
    const std::vector<int> passage = tok.encode(kPassage);
    while (int(prompt.size()) < P) prompt.insert(prompt.end(), passage.begin(), passage.end());
    prompt.resize(P);

    KVCache cache = model.make_cache();
    std::vector<float> logits(V);

    // One run: prefill the prompt, then decode G tokens greedily, one at a time.
    // If prof_pre/prof_dec are given, the per-op profiler is on and its totals
    // for each phase are added to them.
    auto one_run = [&](double& prefill_s, double& decode_s, double* prof_pre, double* prof_dec) {
        cache.reset();
        if (prof_pre) { prof::reset(); prof::enable(true); }
        auto t0 = clock_type::now();
        model.forward_cached(prompt.data(), P, cache, logits.data());
        prefill_s = seconds_since(t0);
        if (prof_pre) for (int i = 0; i < prof::kNumOps; ++i) prof_pre[i] += prof::g_seconds[i];

        int next = argmax(logits);
        if (prof_dec) prof::reset();
        t0 = clock_type::now();
        for (int g = 0; g < G; ++g) {
            model.forward_cached(&next, 1, cache, logits.data());
            next = argmax(logits);
        }
        decode_s = seconds_since(t0);
        if (prof_dec) for (int i = 0; i < prof::kNumOps; ++i) prof_dec[i] += prof::g_seconds[i];
        prof::enable(false);
    };

    std::printf("benchmark: GPT-2 124M | prompt %d tokens, then %d decode steps | %d runs + 1 warmup\n",
                P, G, opt.runs);
    std::printf("config:    %s\n\n", opt.label.c_str());

    double pre, dec;
    one_run(pre, dec, nullptr, nullptr);  // warmup: page in weights, size buffers

    std::vector<double> pre_tps, dec_tps;
    for (int r = 0; r < opt.runs; ++r) {
        one_run(pre, dec, nullptr, nullptr);
        pre_tps.push_back(P / pre);
        dec_tps.push_back(G / dec);
    }
    Stat sp = stats(pre_tps), sd = stats(dec_tps);
    std::printf("prefill: %8.1f tok/s  (+/- %.1f)   %8.2f ms per %d-token prompt\n", sp.mean, sp.sd,
                1000.0 * P / sp.mean, P);
    std::printf("decode:  %8.1f tok/s  (+/- %.1f)   %8.2f ms per token\n\n", sd.mean, sd.sd,
                1000.0 / sd.mean);

    // Per-op breakdown from separate profiled runs (timers never affect the numbers above).
    double prof_pre[prof::kNumOps] = {}, prof_dec[prof::kNumOps] = {};
    double wall_pre = 0, wall_dec = 0;
    const int pr = std::max(1, opt.profile_runs);
    for (int r = 0; r < pr; ++r) {
        one_run(pre, dec, prof_pre, prof_dec);
        wall_pre += pre;
        wall_dec += dec;
    }
    const double pre_ms = 1000.0 * wall_pre / pr;           // per prompt
    const double dec_ms = 1000.0 * wall_dec / pr / G;       // per token
    std::printf("per-op time (%d profiled runs; main-thread wall time)\n", pr);
    std::printf("  %-12s %12s %7s   %14s %7s\n", "op", "prefill ms", "%", "decode ms/tok", "%");
    double sum_pre = 0, sum_dec = 0;
    for (int i = 0; i < prof::kNumOps; ++i) {
        const double a = 1000.0 * prof_pre[i] / pr, b = 1000.0 * prof_dec[i] / pr / G;
        const bool subset = i == prof::Softmax;
        if (!subset) { sum_pre += a; sum_dec += b; }
        char name[32];
        std::snprintf(name, sizeof name, subset ? "  (%s)" : "%s", prof::kNames[i]);
        if (subset && a == 0 && b == 0) {
            std::printf("  %-12s %12s %7s   %14s %7s   in parallel attention, not timed separately\n",
                        name, "-", "", "-", "");
            continue;
        }
        std::printf("  %-12s %12.2f %6.1f%%   %14.3f %6.1f%%%s\n", name, a, 100 * a / pre_ms, b,
                    100 * b / dec_ms, subset ? "   part of attention" : "");
    }
    std::printf("  %-12s %12.2f %6.1f%%   %14.3f %6.1f%%   argmax, cache bookkeeping, timer overhead\n",
                "other", pre_ms - sum_pre, 100 * (pre_ms - sum_pre) / pre_ms, dec_ms - sum_dec,
                100 * (dec_ms - sum_dec) / dec_ms);
    std::printf("  %-12s %12.2f %6.1f%%   %14.3f %6.1f%%\n\n", "total", pre_ms, 100.0, dec_ms, 100.0);

    std::printf("RESULT | %s | prefill %.1f tok/s | decode %.1f tok/s\n", opt.label.c_str(), sp.mean,
                sd.mean);
    return 0;
}
