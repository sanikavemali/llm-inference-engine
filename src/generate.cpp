#include "generate.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

int sample_token(const float* logits, int V, float temperature, int top_k, std::mt19937_64& rng) {
    if (temperature <= 0.0f) {
        return int(std::max_element(logits, logits + V) - logits);  // first max on ties
    }

    // Candidate ids, the top_k highest logits first.
    std::vector<int> ids(V);
    std::iota(ids.begin(), ids.end(), 0);
    int k = (top_k <= 0 || top_k > V) ? V : top_k;
    auto by_logit = [&](int a, int b) { return logits[a] > logits[b]; };
    if (k < V) std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), by_logit);
    ids.resize(k);

    // softmax(logit / T) over the candidates; subtract the max for stability.
    float mx = logits[ids[0]];
    for (int id : ids) mx = std::max(mx, logits[id]);
    std::vector<double> p(k);
    double sum = 0;
    for (int i = 0; i < k; ++i) {
        p[i] = std::exp(double(logits[ids[i]] - mx) / temperature);
        sum += p[i];
    }

    // Inverse-CDF sampling.
    double r = std::uniform_real_distribution<double>(0.0, sum)(rng);
    for (int i = 0; i < k; ++i) {
        r -= p[i];
        if (r < 0) return ids[i];
    }
    return ids[k - 1];  // floating-point leftovers
}

std::vector<int> generate(GPT2& model, const std::vector<int>& prompt, const GenerateOptions& opt,
                          const std::function<void(int)>& on_token, GenerateStats* stats) {
    CpuDecoder dec(model);
    return generate(dec, prompt, opt, on_token, stats);
}

std::vector<int> generate(Decoder& dec, const std::vector<int>& prompt, const GenerateOptions& opt,
                          const std::function<void(int)>& on_token, GenerateStats* stats) {
    using clock = std::chrono::steady_clock;
    if (prompt.empty()) throw std::runtime_error("generate: prompt must contain at least one token");

    const int V = int(dec.config().vocab_size);
    const int n_ctx = int(dec.config().n_ctx);
    if (int(prompt.size()) > n_ctx) throw std::runtime_error("generate: prompt longer than n_ctx");

    std::mt19937_64 rng(opt.seed);
    std::vector<int> seq = prompt;  // prompt + generated so far
    std::vector<int> out;
    std::vector<float> logits(V);
    dec.reset();
    GenerateStats st;
    st.prompt_tokens = int(prompt.size());

    for (int step = 0; step < opt.max_new_tokens; ++step) {
        auto t0 = clock::now();
        if (opt.use_cache) {
            if (step == 0) {
                dec.step(seq.data(), int(seq.size()), logits.data());  // prefill
            } else {
                dec.step(&seq.back(), 1, logits.data());  // just the new token
            }
        } else {
            dec.reset();  // no reuse: recompute keys/values for the whole sequence
            dec.step(seq.data(), int(seq.size()), logits.data());
        }
        double dt = std::chrono::duration<double>(clock::now() - t0).count();
        (step == 0 ? st.prefill_seconds : st.decode_seconds) += dt;

        int next = sample_token(logits.data(), V, opt.temperature, opt.top_k, rng);
        out.push_back(next);
        seq.push_back(next);
        ++st.new_tokens;
        if (on_token) on_token(next);
        if (next == opt.stop_token) break;
        if (int(seq.size()) > n_ctx) break;  // no position left to feed this token back in
    }
    if (stats) *stats = st;
    return out;
}
