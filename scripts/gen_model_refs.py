#!/usr/bin/env python3
"""Dump Hugging Face GPT-2 activations for the layer-by-layer forward-pass test.

Runs GPT-2 on a fixed prompt and records every intermediate stage via forward
hooks. Writes them in the same binary format as the weights (see
scripts/export_weights.py), so the C++ test can read them with the engine's own
Weights loader.

Stages (each [T, cols], row-major float32):
  tokens                 [T]        token IDs stored as exact floats
  next_token             [1]        argmax of the last logits row
  embed                  [T, 768]   wte[tok] + wpe[pos]
  h.{i}.ln_1             [T, 768]
  h.{i}.qkv              [T, 2304]  c_attn output = input to attention()
  h.{i}.attn_heads       [T, 768]   merged heads = output of attention(), before c_proj
  h.{i}.attn             [T, 768]   attention c_proj output, before the residual add
  h.{i}.ln_2             [T, 768]
  h.{i}.mlp              [T, 768]   MLP output, before the residual add
  h.{i}.out              [T, 768]   block output (residual stream)
  ln_f                   [T, 768]
  logits                 [T, 50257]

Hooks are used instead of output_hidden_states because HF's last hidden_states
entry already has ln_f applied.

Usage:
  .venv/bin/python scripts/gen_model_refs.py [--calibrate]
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_weights import write_file  # noqa: E402

PROMPT = "The quick brown fox jumps over the lazy dog. It"


def first(o):
    return o[0] if isinstance(o, (tuple, list)) else o


def run(model, ids):
    """Run the model, returning (ordered dict of stage -> [T, cols] float64 array, logits)."""
    acts = {}
    handles = []

    def save(name):
        def hook(_mod, _inp, out):
            acts[name] = first(out).detach()[0].double().numpy()
        return hook

    def save_input(name):
        def pre_hook(_mod, inp):
            acts[name] = first(inp).detach()[0].double().numpy()
        return pre_hook

    tr = model.transformer
    handles.append(tr.h[0].register_forward_pre_hook(save_input("embed")))
    for i, blk in enumerate(tr.h):
        handles.append(blk.ln_1.register_forward_hook(save(f"h.{i}.ln_1")))
        handles.append(blk.attn.c_attn.register_forward_hook(save(f"h.{i}.qkv")))
        handles.append(blk.attn.c_proj.register_forward_pre_hook(save_input(f"h.{i}.attn_heads")))
        handles.append(blk.attn.register_forward_hook(save(f"h.{i}.attn")))
        handles.append(blk.ln_2.register_forward_hook(save(f"h.{i}.ln_2")))
        handles.append(blk.mlp.register_forward_hook(save(f"h.{i}.mlp")))
        handles.append(blk.register_forward_hook(save(f"h.{i}.out")))
    handles.append(tr.ln_f.register_forward_hook(save("ln_f")))

    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
    for h in handles:
        h.remove()

    logits = out.logits[0].double().numpy()
    # Sanity: hooks must agree with HF's own outputs.
    hs = [x[0].double().numpy() for x in out.hidden_states]
    assert np.array_equal(acts["embed"], hs[0]), "embed hook mismatch"
    for i in range(len(tr.h) - 1):
        assert np.array_equal(acts[f"h.{i}.out"], hs[i + 1]), f"h.{i}.out hook mismatch"
    assert np.array_equal(acts["ln_f"], hs[-1]), "ln_f hook mismatch (HF applies ln_f to the last entry)"

    n_layer = len(tr.h)
    order = ["embed"]
    for i in range(n_layer):
        order += [f"h.{i}.{s}" for s in ("ln_1", "qkv", "attn_heads", "attn", "ln_2", "mlp", "out")]
    order.append("ln_f")
    return {k: acts[k] for k in order}, logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--out", default="weights/gpt2-124M-acts.bin")
    ap.add_argument("--calibrate", action="store_true",
                    help="also run in float64 and print float32 noise per stage")
    args = ap.parse_args()

    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    tok = GPT2TokenizerFast.from_pretrained(args.model)
    model = GPT2LMHeadModel.from_pretrained(args.model, attn_implementation="eager").eval().float()
    ids = torch.tensor([tok.encode(args.prompt)])
    T = ids.shape[1]

    acts, logits = run(model, ids)
    next_token = int(np.argmax(logits[-1]))

    # Greedy generate must agree with our argmax.
    with torch.no_grad():
        gen = model.generate(ids, max_new_tokens=1, do_sample=False, pad_token_id=tok.eos_token_id)
    assert int(gen[0, -1]) == next_token, "argmax disagrees with generate()"

    c = model.config
    cfg = dict(n_layer=c.n_layer, n_head=c.n_head, n_embd=c.n_embd, n_ctx=c.n_positions,
               vocab_size=c.vocab_size)
    f32 = lambda a: np.ascontiguousarray(a, dtype="<f4")
    tensors = [("tokens", f32(ids[0].numpy())), ("next_token", f32([next_token]))]
    tensors += [(k, f32(v)) for k, v in acts.items()]
    tensors.append(("logits", f32(logits)))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    write_file(args.out, cfg, tensors)
    print(f"prompt: {args.prompt!r}")
    print(f"tokens ({T}): {ids[0].tolist()}")
    print(f"next token: {next_token} {tok.decode([next_token])!r}")
    print(f"wrote {len(tensors)} tensors, {os.path.getsize(args.out):,} bytes -> {args.out}")

    if args.calibrate:
        model64 = GPT2LMHeadModel.from_pretrained(args.model, attn_implementation="eager").eval().double()
        acts64, logits64 = run(model64, ids)
        acts64["logits"] = logits64
        acts["logits"] = logits
        print(f"\nfloat32 vs float64 noise per stage:\n{'stage':<18} {'max|ref|':>10} {'max abs diff':>13} {'max diff/(1+|ref|)':>19}")
        for k in acts:
            a32 = f32(acts[k]).astype(np.float64)
            a64 = acts64[k]
            d = np.abs(a32 - a64)
            print(f"{k:<18} {np.abs(a64).max():>10.3f} {d.max():>13.3e} {(d / (1 + np.abs(a64))).max():>19.3e}")


if __name__ == "__main__":
    main()
