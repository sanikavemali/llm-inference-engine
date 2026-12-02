#include "attention_kv.h"

#include <cmath>
#include <vector>

#include "ops.h"

void attention_kv(float* out, const float* q, int q_stride, const float* K, const float* V,
                  int T, int pos0, int n_head, int head_dim) {
    const int C = n_head * head_dim;
    const float scale = 1.0f / std::sqrt(float(head_dim));
    std::vector<float> scores(size_t(pos0) + T);

    for (int h = 0; h < n_head; ++h) {
        for (int i = 0; i < T; ++i) {
            const int p = pos0 + i;  // absolute position of this query
            const float* qi = q + size_t(i) * q_stride + h * head_dim;

            // scores against every cached key up to and including position p
            for (int j = 0; j <= p; ++j) {
                const float* kj = K + size_t(j) * C + h * head_dim;
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) dot += qi[d] * kj[d];
                scores[j] = dot * scale;
            }
            softmax(scores.data(), scores.data(), 1, p + 1);

            float* o = out + size_t(i) * C + h * head_dim;
            for (int d = 0; d < head_dim; ++d) o[d] = 0.0f;
            for (int j = 0; j <= p; ++j) {
                const float* vj = V + size_t(j) * C + h * head_dim;
                for (int d = 0; d < head_dim; ++d) o[d] += scores[j] * vj[d];
            }
        }
    }
}
