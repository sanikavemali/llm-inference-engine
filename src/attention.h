#pragma once

// Causal multi-head self-attention: YOU write the body in src/attention.cpp.
//
//   qkv: [T, 3*C] row-major, the c_attn output (bias included), C = n_head * head_dim.
//        Row t is [ q (C) | k (C) | v (C) ]; head h uses columns h*head_dim .. (h+1)*head_dim-1
//        within each of the three parts.
//   out: [T, C] row-major, all heads' outputs merged back (head h -> the same columns).
//        This is the input to attn.c_proj; the residual add happens in model.cpp.
//
// For each head h and query position i:
//   score[j] = dot(q_i, k_j) / sqrt(head_dim)   for j <= i   (j > i is masked out)
//   p        = softmax(score[0..i])
//   out_i    = sum_j p[j] * v_j
//
// out must not alias qkv.
void attention(float* out, const float* qkv, int T, int n_head, int head_dim);
