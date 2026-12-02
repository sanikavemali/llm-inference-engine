#include "attention.h"

#include "ops.h"

// Causal multi-head self-attention: YOU write this.
// See attention.h for the layout of qkv and out.
void attention(float* out, const float* qkv, int T, int n_head, int head_dim) {
    (void)out; (void)qkv; (void)T; (void)n_head; (void)head_dim;
}
