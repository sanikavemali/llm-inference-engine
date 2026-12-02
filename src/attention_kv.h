#pragma once

// Causal multi-head attention for T NEW tokens against a KV cache.
//
// The new tokens sit at absolute positions pos0 .. pos0+T-1. The cache already holds
// keys/values for positions 0 .. pos0+T-1 (the new tokens' K/V were appended first).
// Query at absolute position p attends to cached positions 0..p.
//
//   q:    [T, q_stride], head h at columns h*head_dim. Pass qkv with q_stride = 3*C
//         to read the q part of c_attn's output in place.
//   K, V: [pos0+T, C] row-major: the cache for this layer.
//   out:  [T, C], heads merged into columns (same layout as attention()).
//
// With pos0 = 0 and K/V holding the same rows as qkv, this computes exactly what
// attention(out, qkv, T, ...) does. Decoding one token is T = 1, pos0 = tokens so far.
void attention_kv(float* out, const float* q, int q_stride, const float* K, const float* V,
                  int T, int pos0, int n_head, int head_dim);
