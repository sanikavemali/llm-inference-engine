#include "attention.h"

#include "ops.h"     // your softmax
#include <cmath>
#include <vector>

// Causal multi-head self-attention.
// qkv: [T, 3C] laid out as [all Q | all K | all V], C = n_head * head_dim
// out: [T, C]  heads merged back into columns
void attention(float* out, const float* qkv, int T, int n_head, int head_dim) {
    const int C = n_head * head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> scores(T);

    for (int h = 0; h < n_head; ++h) {               // each head
        for (int i = 0; i < T; ++i) {                // each query token
            const float* q = qkv + i * 3 * C + h * head_dim;

            // 1. scores: q · k_j for j = 0..i only (causal mask)
            for (int j = 0; j <= i; ++j) {
                const float* k = qkv + j * 3 * C + C + h * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += q[d] * k[d];
                scores[j] = dot * scale;
            }

            // 2. softmax over those i+1 scores (one row of length i+1)
            softmax(scores.data(), scores.data(), 1, i + 1);

            // 3. output = weighted sum of value vectors
            float* o = out + i * C + h * head_dim;
            for (int d = 0; d < head_dim; ++d) o[d] = 0.0f;
            for (int j = 0; j <= i; ++j) {
                const float* v = qkv + j * 3 * C + 2 * C + h * head_dim;
                for (int d = 0; d < head_dim; ++d) o[d] += scores[j] * v[d];
            }
        }
    }
}
