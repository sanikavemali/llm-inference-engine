#pragma once

// Autoregressive text generation on top of GPT2::forward_cached().

#include <cstdint>
#include <functional>
#include <random>
#include <vector>

#include "decoder.h"
#include "model.h"

struct GenerateOptions {
    int max_new_tokens = 50;
    float temperature = 0.8f;  // <= 0 means greedy (argmax)
    int top_k = 40;            // 0 = no top-k filtering
    uint64_t seed = 0;
    bool use_cache = true;     // false: re-run the whole sequence every step (for comparison)
    int stop_token = -1;       // stop after generating this id (e.g. <|endoftext|>); -1 = never
};

struct GenerateStats {
    int prompt_tokens = 0;
    int new_tokens = 0;
    double prefill_seconds = 0;  // processing the prompt -> first token's logits
    double decode_seconds = 0;   // all later steps (one per generated token after the first)
};

// Pick the next token from one row of logits.
//   temperature <= 0: argmax (first index on ties, like torch.argmax)
//   otherwise: keep the top_k largest logits (all if top_k <= 0), softmax(logits / temperature),
//   and sample.
int sample_token(const float* logits, int vocab_size, float temperature, int top_k,
                 std::mt19937_64& rng);

// Generates up to max_new_tokens after `prompt` (which must be non-empty).
// on_token(id) is called as soon as each token is chosen (for streaming).
// Stops early at stop_token or when the context window (n_ctx) is full.
// Returns the generated ids (prompt not included).
std::vector<int> generate(Decoder& dec, const std::vector<int>& prompt, const GenerateOptions& opt,
                          const std::function<void(int)>& on_token = nullptr,
                          GenerateStats* stats = nullptr);

// Convenience: generate on the CPU model (wraps it in a CpuDecoder).
std::vector<int> generate(GPT2& model, const std::vector<int>& prompt, const GenerateOptions& opt,
                          const std::function<void(int)>& on_token = nullptr,
                          GenerateStats* stats = nullptr);
