#!/usr/bin/env python3
"""Export GPT-2 weights from Hugging Face into a single flat binary file.

File format (version 1). All integers are little-endian, all tensor data is
float32 in row-major (C) order.

  Fixed header, 48 bytes at offset 0:
    char[4] magic       = "GPT2"
    uint32  version     = 1
    uint32  n_layer
    uint32  n_head
    uint32  n_embd
    uint32  n_ctx
    uint32  vocab_size
    uint32  n_tensors
    uint32  dtype       = 0 (float32)
    uint32  reserved    = 0
    uint64  data_start  (absolute offset of the first tensor, 64-byte aligned)

  Tensor table, starting at byte 48, n_tensors entries:
    uint32  name_len
    char    name[name_len]      (ASCII, not null-terminated)
    uint32  ndim
    uint32  shape[ndim]
    uint64  offset              (absolute byte offset in file, 64-byte aligned)
    uint64  nbytes              (= 4 * prod(shape))

  Data section: zero padding up to data_start, then each tensor's raw float32
  bytes at its offset, in table order.

Linear weights keep HF's Conv1D layout [in_features, out_features], so
y = x @ W + b. The LM head is tied to wte.weight (logits = h @ wte^T).

Usage:
  .venv/bin/python scripts/export_weights.py --out weights/gpt2-124M.bin
"""

import argparse
import os
import struct
import sys

import numpy as np

MAGIC = b"GPT2"
VERSION = 1
DTYPE_F32 = 0
ALIGN = 64
HEADER_FMT = "<4s9IQ"  # magic, 9 x uint32, uint64 data_start
HEADER_SIZE = struct.calcsize(HEADER_FMT)
assert HEADER_SIZE == 48

PER_LAYER = [
    "ln_1.weight",
    "ln_1.bias",
    "attn.c_attn.weight",
    "attn.c_attn.bias",
    "attn.c_proj.weight",
    "attn.c_proj.bias",
    "ln_2.weight",
    "ln_2.bias",
    "mlp.c_fc.weight",
    "mlp.c_fc.bias",
    "mlp.c_proj.weight",
    "mlp.c_proj.bias",
]


def align_up(x: int, a: int = ALIGN) -> int:
    return (x + a - 1) // a * a


def expected_names(n_layer: int) -> list[str]:
    names = ["wte.weight", "wpe.weight"]
    for i in range(n_layer):
        names += [f"h.{i}.{p}" for p in PER_LAYER]
    names += ["ln_f.weight", "ln_f.bias"]
    return names


def is_mask_buffer(key: str) -> bool:
    # Causal-mask buffers that some transformers versions put in state_dict.
    return key.endswith(".attn.bias") or key.endswith(".attn.masked_bias")


def table_entry_size(name: str, ndim: int) -> int:
    return 4 + len(name.encode("ascii")) + 4 + 4 * ndim + 8 + 8


def write_file(path: str, cfg: dict, tensors: list[tuple[str, np.ndarray]]) -> list[int]:
    # Pass 1: lay out the table and the data offsets.
    table_size = sum(table_entry_size(n, a.ndim) for n, a in tensors)
    data_start = align_up(HEADER_SIZE + table_size)
    offsets = []
    cur = data_start
    for _, a in tensors:
        offsets.append(cur)
        cur = align_up(cur + a.nbytes)

    # Pass 2: write it out.
    with open(path, "wb") as f:
        f.write(
            struct.pack(
                HEADER_FMT,
                MAGIC,
                VERSION,
                cfg["n_layer"],
                cfg["n_head"],
                cfg["n_embd"],
                cfg["n_ctx"],
                cfg["vocab_size"],
                len(tensors),
                DTYPE_F32,
                0,
                data_start,
            )
        )
        for (name, a), off in zip(tensors, offsets):
            nb = name.encode("ascii")
            f.write(struct.pack("<I", len(nb)))
            f.write(nb)
            f.write(struct.pack("<I", a.ndim))
            f.write(struct.pack(f"<{a.ndim}I", *a.shape))
            f.write(struct.pack("<QQ", off, a.nbytes))
        assert f.tell() == HEADER_SIZE + table_size
        for (_, a), off in zip(tensors, offsets):
            f.write(b"\0" * (off - f.tell()))
            f.write(a.tobytes(order="C"))
    return offsets


def read_file(path: str):
    """Reference reader. It mirrors what the C++ loader needs to do."""
    with open(path, "rb") as f:
        buf = f.read()
    magic, version, n_layer, n_head, n_embd, n_ctx, vocab, n_tensors, dtype, _, data_start = (
        struct.unpack_from(HEADER_FMT, buf, 0)
    )
    if magic != MAGIC:
        raise ValueError(f"bad magic {magic!r}")
    if version != VERSION or dtype != DTYPE_F32:
        raise ValueError(f"unsupported version={version} dtype={dtype}")
    cfg = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, n_ctx=n_ctx, vocab_size=vocab)

    pos = HEADER_SIZE
    tensors = {}
    for _ in range(n_tensors):
        (name_len,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        name = buf[pos : pos + name_len].decode("ascii")
        pos += name_len
        (ndim,) = struct.unpack_from("<I", buf, pos)
        pos += 4
        shape = struct.unpack_from(f"<{ndim}I", buf, pos)
        pos += 4 * ndim
        offset, nbytes = struct.unpack_from("<QQ", buf, pos)
        pos += 16
        assert offset % ALIGN == 0 and offset >= data_start
        assert nbytes == 4 * int(np.prod(shape))
        arr = np.frombuffer(buf, dtype="<f4", count=nbytes // 4, offset=offset).reshape(shape)
        tensors[name] = arr
    return cfg, tensors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gpt2", help="HF model id (default: gpt2 = 124M)")
    ap.add_argument("--out", default="weights/gpt2-124M.bin")
    ap.add_argument("--no-verify", dest="verify", action="store_false", help="skip the round-trip check")
    args = ap.parse_args()

    from transformers import GPT2Model  # imported here so --help works without torch

    model = GPT2Model.from_pretrained(args.model)
    model.eval()
    c = model.config
    cfg = dict(n_layer=c.n_layer, n_head=c.n_head, n_embd=c.n_embd, n_ctx=c.n_positions, vocab_size=c.vocab_size)

    sd = {k: v for k, v in model.state_dict().items() if not is_mask_buffer(k)}
    names = expected_names(cfg["n_layer"])
    missing = set(names) - set(sd)
    extra = set(sd) - set(names)
    if missing or extra:
        raise RuntimeError(f"state_dict mismatch. missing={sorted(missing)} extra={sorted(extra)}")

    tensors = []
    for n in names:
        a = np.ascontiguousarray(sd[n].detach().cpu().float().numpy(), dtype="<f4")
        tensors.append((n, a))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    offsets = write_file(args.out, cfg, tensors)

    total = 0
    print(f"{'name':<28} {'shape':<16} {'offset':>12}")
    for (n, a), off in zip(tensors, offsets):
        print(f"{n:<28} {str(list(a.shape)):<16} {off:>12}")
        total += a.size
    print(f"\nconfig: {cfg}")
    print(f"tensors: {len(tensors)}  params: {total:,}  file: {os.path.getsize(args.out):,} bytes -> {args.out}")

    if args.verify:
        rcfg, rt = read_file(args.out)
        assert rcfg == cfg, f"config mismatch {rcfg} != {cfg}"
        assert list(rt) == names, "tensor order mismatch"
        for n, a in tensors:
            if not np.array_equal(rt[n], a):
                raise RuntimeError(f"round-trip mismatch in {n}")
        if args.model == "gpt2":
            assert total == 124_439_808, f"unexpected param count {total}"
        print("verify: OK (all tensors round-trip bit-exact)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
