#!/usr/bin/env python3
"""Generate reference inputs/outputs for the CPU math ops test.

Writes tests/data/ops_ref.h, a C++ header with one block of arrays per test case.
Outputs are computed with NumPy in float64 from the float32 inputs, then
cross-checked against the implementations GPT-2 actually uses in PyTorch /
Hugging Face (torch.addmm, F.layer_norm, transformers' NewGELUActivation,
torch.softmax). The script aborts if they disagree.

Usage:
  .venv/bin/python scripts/gen_ops_refs.py
"""

import argparse
import math
import os

import numpy as np
import torch
import torch.nn.functional as F
from transformers.activations import NewGELUActivation

LN_EPS = 1e-5  # GPT-2's layer_norm_epsilon


# ---- NumPy references (float64) ---------------------------------------------

def np_matmul(x, W, b):
    y = x.astype(np.float64) @ W.astype(np.float64)
    if b is not None:
        y = y + b.astype(np.float64)
    return y


def np_layernorm(x, g, b, eps=LN_EPS):
    x = x.astype(np.float64)
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)  # biased (divide by N)
    return (x - mean) / np.sqrt(var + eps) * g + b


def np_gelu(x):
    x = x.astype(np.float64)
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


def np_softmax(x):
    x = x.astype(np.float64)
    m = x.max(axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=-1, keepdims=True)


# ---- cross-check against torch / HF -----------------------------------------

def t(a):
    return torch.from_numpy(np.asarray(a, dtype=np.float64))


def agree(name, ours, theirs, atol=1e-9):
    theirs = theirs.detach().numpy()
    if not np.allclose(ours, theirs, atol=atol, rtol=1e-9, equal_nan=False):
        raise SystemExit(f"{name}: NumPy reference disagrees with torch/HF\n{ours}\n{theirs}")


# ---- C++ emission -----------------------------------------------------------

def lit(v: float) -> str:
    v = float(np.float32(v))
    if math.isinf(v):
        return "INFINITY" if v > 0 else "-INFINITY"
    s = f"{v:.9g}"  # round-trips float32 exactly
    if not any(c in s for c in ".en"):
        s += ".0"
    return s + "f"


class Header:
    def __init__(self):
        self.lines = []

    def array(self, name, a):
        flat = np.asarray(a, dtype=np.float32).reshape(-1)
        body = ", ".join(lit(v) for v in flat)
        self.lines.append(f"inline const float {name}[] = {{{body}}};")

    def ints(self, **kw):
        for k, v in kw.items():
            self.lines.append(f"constexpr int {k} = {v};")

    def comment(self, text):
        self.lines.append(f"\n// {text}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/data/ops_ref.h")
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    h = Header()

    # ---- matmul ----
    x = f32([[1, 2, 3], [4, 5, 6]])
    W = f32([[1, 0, -1, 2], [0, 1, 1, 0], [2, -1, 0, 1]])
    b = f32([0.5, -0.5, 1, 0])
    for name, bias in [("matmul_small", b), ("matmul_nobias", None)]:
        y = np_matmul(x, W, bias)
        ref = torch.addmm(t(bias), t(x), t(W)) if bias is not None else t(x) @ t(W)
        agree(name, y, ref)
        h.comment(f"{name}: x[2x3] @ W[3x4]" + (" + b[4]" if bias is not None else ", no bias"))
        h.ints(**{f"{name}_M": 2, f"{name}_K": 3, f"{name}_N": 4})
        h.array(f"{name}_x", x)
        h.array(f"{name}_W", W)
        if bias is not None:
            h.array(f"{name}_b", bias)
        h.array(f"{name}_y", y)

    M, K, N = 5, 7, 6
    x = f32(rng.standard_normal((M, K)))
    W = f32(rng.standard_normal((K, N)))
    b = f32(rng.standard_normal(N))
    y = np_matmul(x, W, b)
    agree("matmul_rand", y, torch.addmm(t(b), t(x), t(W)))
    h.comment("matmul_rand: random x[5x7] @ W[7x6] + b[6] (non-square, odd sizes)")
    h.ints(matmul_rand_M=M, matmul_rand_K=K, matmul_rand_N=N)
    h.array("matmul_rand_x", x)
    h.array("matmul_rand_W", W)
    h.array("matmul_rand_b", b)
    h.array("matmul_rand_y", y)

    # ---- layernorm ----
    cases = [
        ("layernorm_small", f32([[1, 2, 3, 4], [10, 10, 10, 10]]), f32([1, 1, 2, 0.5]), f32([0, 0, 1, -1])),
        (
            "layernorm_rand",
            f32(rng.standard_normal((3, 16)) * 3 + 1),
            f32(rng.standard_normal(16)),
            f32(rng.standard_normal(16)),
        ),
    ]
    for name, x, g, bb in cases:
        y = np_layernorm(x, g, bb)
        agree(name, y, F.layer_norm(t(x), (x.shape[-1],), t(g), t(bb), eps=LN_EPS))
        h.comment(f"{name}: x[{x.shape[0]}x{x.shape[1]}], eps={LN_EPS}"
                  + (" (row 1 is constant: variance 0)" if name == "layernorm_small" else ""))
        h.ints(**{f"{name}_M": x.shape[0], f"{name}_N": x.shape[1]})
        h.array(f"{name}_x", x)
        h.array(f"{name}_gamma", g)
        h.array(f"{name}_beta", bb)
        h.array(f"{name}_y", y)
    h.lines.append(f"constexpr float layernorm_eps = {lit(LN_EPS)};")

    # ---- GELU ----
    x = f32(np.concatenate([[-10, -3, -1, -0.5, 0, 0.5, 1, 3, 10], rng.standard_normal(7) * 2]))
    y = np_gelu(x)
    agree("gelu", y, NewGELUActivation()(t(x)))
    h.comment("gelu: tanh approximation (HF NewGELUActivation), incl. 0 and +-10")
    h.ints(gelu_n=len(x))
    h.array("gelu_x", x)
    h.array("gelu_y", y)

    # ---- softmax ----
    cases = [
        ("softmax_small", f32([[1, 2, 3, 4], [1000, 1001, 1002, 1003], [0, -np.inf, 1, -np.inf]]),
         "row 0 basic; row 1 large (overflows without max-subtraction); row 2 has -inf (masked)"),
        ("softmax_rand", f32(rng.standard_normal((3, 10)) * 4), "random 3x10"),
    ]
    for name, x, note in cases:
        y = np_softmax(x)
        agree(name, y, torch.softmax(t(x), dim=-1))
        h.comment(f"{name}: {note}")
        h.ints(**{f"{name}_M": x.shape[0], f"{name}_N": x.shape[1]})
        h.array(f"{name}_x", x)
        h.array(f"{name}_y", y)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("// GENERATED by scripts/gen_ops_refs.py - do not edit by hand.\n")
        f.write("// Inputs are float32; outputs computed in float64 with NumPy and\n")
        f.write("// cross-checked against torch / Hugging Face, then rounded to float32.\n")
        f.write("#pragma once\n#include <cmath>\n\nnamespace ref {\n")
        f.write("\n".join(h.lines))
        f.write("\n\n}  // namespace ref\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
