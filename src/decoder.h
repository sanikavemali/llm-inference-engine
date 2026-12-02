#pragma once

// A model plus its KV cache behind one small interface, so text generation and the
// benchmark run unchanged on the CPU (GPT2 + KVCache) or the GPU (GPT2Cuda).

#include <string>

#include "model.h"

class Decoder {
public:
    virtual ~Decoder() = default;

    virtual const Config& config() const = 0;

    // Forget the sequence: empty the KV cache.
    virtual void reset() = 0;

    // Tokens processed so far (= absolute position of the next token).
    virtual int position() const = 0;

    // Process T new tokens at positions position() .. position()+T-1, append their keys
    // and values to the cache, and write the next-token logits for the LAST of them
    // into logits_last (vocab_size floats, host memory).
    virtual void step(const int* tokens, int T, float* logits_last) = 0;

    // Human-readable configuration for reports, e.g. "cpu: fast, 10 threads, NEON".
    virtual std::string describe() const = 0;
};

class CpuDecoder : public Decoder {
public:
    explicit CpuDecoder(GPT2& model) : model_(model), cache_(model.make_cache()) {}

    const Config& config() const override { return model_.config(); }
    void reset() override { cache_.reset(); }
    int position() const override { return cache_.len; }
    void step(const int* tokens, int T, float* logits_last) override {
        model_.forward_cached(tokens, T, cache_, logits_last);
    }
    std::string describe() const override;

private:
    GPT2& model_;
    KVCache cache_;
};
