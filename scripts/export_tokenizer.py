#!/usr/bin/env python3
"""Export GPT-2's BPE vocabulary and merges in a format that is trivial to parse in C++.

HF stores tokens as strings in GPT-2's "byte-to-unicode" alphabet (e.g. a leading
space shows up as 'Ġ'). This script maps them back to the RAW BYTES they stand for,
so the C++ side never needs that alphabet: a token is just a byte string, and
decoding is concatenation.

Output (text, one record per line, all byte strings hex-encoded):

    gpt2-bpe 1
    vocab <n>
    <id> <hex bytes>                  n lines, ids 0..n-1 in order
    merges <m>
    <left_id> <right_id> <merged_id>  m lines, in priority order (line 0 = merged first)
    special <s>
    <id> <hex bytes>                  s lines, e.g. 50256 <|endoftext|>

Usage:
  .venv/bin/python scripts/export_tokenizer.py [--out weights/gpt2-tokenizer.txt]
"""

import argparse
import json
import os

from huggingface_hub import hf_hub_download


def bytes_to_unicode():
    """GPT-2's reversible byte <-> printable-unicode-char mapping (from OpenAI's encoder.py)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--out", default="weights/gpt2-tokenizer.txt")
    args = ap.parse_args()

    vocab = json.load(open(hf_hub_download(args.model, "vocab.json"), encoding="utf-8"))
    merge_lines = open(hf_hub_download(args.model, "merges.txt"), encoding="utf-8").read().split("\n")
    merges = [tuple(l.split(" ")) for l in merge_lines[1:] if l]  # line 0 is "#version: 0.2"

    byte_decoder = {c: b for b, c in bytes_to_unicode().items()}
    to_bytes = lambda s: bytes(byte_decoder[c] for c in s)

    n = len(vocab)
    id_to_bytes = [None] * n
    for s, i in vocab.items():
        id_to_bytes[i] = to_bytes(s)
    assert all(b is not None for b in id_to_bytes), "vocab ids are not contiguous"
    bytes_to_id = {b: i for i, b in enumerate(id_to_bytes)}
    assert len(bytes_to_id) == n, "duplicate token byte strings"
    assert all(bytes([b]) in bytes_to_id for b in range(256)), "missing single-byte tokens"

    merge_ids = []
    for a, b in merges:
        merged = vocab.get(a + b)
        assert merged is not None, f"merge result {a + b!r} not in vocab"
        merge_ids.append((vocab[a], vocab[b], merged))

    specials = [(vocab["<|endoftext|>"], b"<|endoftext|>")]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="ascii") as f:
        f.write("gpt2-bpe 1\n")
        f.write(f"vocab {n}\n")
        for i, b in enumerate(id_to_bytes):
            f.write(f"{i} {b.hex()}\n")
        f.write(f"merges {len(merge_ids)}\n")
        for a, b, m in merge_ids:
            f.write(f"{a} {b} {m}\n")
        f.write(f"special {len(specials)}\n")
        for i, b in specials:
            f.write(f"{i} {b.hex()}\n")
    print(f"vocab {n}, merges {len(merge_ids)}, specials {len(specials)} -> {args.out} "
          f"({os.path.getsize(args.out):,} bytes)")


if __name__ == "__main__":
    main()
