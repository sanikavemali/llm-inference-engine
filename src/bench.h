#pragma once

// Benchmark: prefill and decode throughput, plus a per-op time breakdown.

#include <string>

#include "decoder.h"
#include "tokenizer.h"

struct BenchOptions {
    int runs = 5;            // measured runs (after 1 warmup run)
    int prompt_tokens = 128;  // prefill length
    int gen_tokens = 64;      // decode steps, one token each, with the KV cache
    int profile_runs = 2;     // extra runs with the per-op profiler on
};

// Prints a report to stdout. Returns 0 on success.
int run_benchmark(Decoder& dec, const Tokenizer& tok, const BenchOptions& opt);
