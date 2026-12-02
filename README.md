# GPT-2 inference engine from scratch (C++17 → CUDA)

A from-scratch inference engine for GPT-2 small (124M parameters), written in C++17 with no ML
libraries, plus a CUDA backend. It loads Hugging Face's weights from a custom binary format,
tokenizes with its own byte-level BPE, and runs the full transformer forward pass with a KV cache.
It then samples text (greedy, temperature, top-k) and streams it token by token. Every component is
checked against Hugging Face: each of the 87 intermediate activations of the forward pass, the
tokenizer on 343 tricky strings, and 40 tokens of greedy output, which must match exactly. On an
Apple M4 the optimized CPU path (thread pool + NEON) runs **9.6× faster on prefill** than the naive
baseline. On an NVIDIA T4 the CUDA backend runs **2.8× faster on prefill and 1.7× faster on
decode** than that optimized CPU path.

![Throughput: M4 CPU vs T4 GPU](docs/throughput.png)

## Architecture

```mermaid
flowchart LR
    W[("gpt2-124M.bin<br/>(exported from HF)")] -->|mmap, zero-copy| L[Loader<br/>148 tensors]
    P["prompt text"] --> TK[BPE tokenizer<br/>encode]
    TK -->|token ids| E

    subgraph F["Forward pass (CPU: GPT2 · GPU: GPT2Cuda)"]
        direction TB
        E["embed<br/>wte[token] + wpe[pos]"] --> B
        subgraph B["× 12 transformer blocks"]
            direction TB
            LN1[layernorm] --> QKV["matmul → q, k, v"]
            QKV --> ATT["causal multi-head attention"]
            KV[("KV cache<br/>[layer][pos][C]")] <-->|append k, v · read all past| ATT
            ATT --> PR["matmul proj + residual"]
            PR --> LN2[layernorm] --> MLP["matmul → GELU → matmul<br/>+ residual"]
        end
        B --> LNF["final layernorm"] --> HEAD["LM head<br/>logits = h · wteᵀ"]
    end

    L --> F
    HEAD -->|"logits (50257)"| S["Sampling<br/>greedy / temperature / top-k"]
    S -->|next token| D[BPE decode] --> O["streamed text"]
    S -.->|"feed back: 1 new position per step"| E
```

Generation runs in two phases. **Prefill** pushes the whole prompt through in one pass (M = prompt
length rows) and fills the KV cache. **Decode** then feeds one new token per step (M = 1). Each step
reuses the cached keys and values instead of recomputing the whole sequence. The `Decoder`
interface (`src/decoder.h`) hides the device, so generation and the benchmark run the same code on
the CPU or the GPU.

| Layer | Files |
|---|---|
| Weight export + reference data (Python) | `scripts/` |
| Loader (mmap) | `src/loader.*` |
| Tokenizer (byte-level BPE, GPT-2 pre-tokenizer regex by hand) | `src/tokenizer.*`, `src/unicode_tables.h` |
| CPU ops: naive reference | `src/ops.*`, `src/attention.*`, `src/attention_kv.*` |
| CPU ops: optimized (thread pool, NEON) | `src/ops_fast.*`, `src/threadpool.*` |
| Model, KV cache | `src/model.*` |
| CUDA kernels + GPU model | `src/cuda/` |
| Generation, sampling, benchmark, CLI | `src/generate.*`, `src/bench.*`, `src/cli.cpp` |
| Tests | `tests/` |

## Build and run

### macOS / Linux (CPU)

Requirements: CMake ≥ 3.20, a C++17 compiler, and Python 3.12 (only for exporting the weights).

```bash
# 1. Export weights, tokenizer and HF reference activations (downloads GPT-2 small once)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/export_weights.py      # weights/gpt2-124M.bin       (~475 MB)
python scripts/export_tokenizer.py    # weights/gpt2-tokenizer.txt
python scripts/gen_model_refs.py      # weights/gpt2-124M-acts.bin  (test references)

# 2. Build and test
cmake -B build && cmake --build build -j
ctest --test-dir build                # 7 tests

# 3. Generate
./build/gpt2 "Alan Turing was a British mathematician who" --max-tokens 50
./build/gpt2 "Alan Turing was a British mathematician who" --greedy
./build/gpt2 --bench                  # prefill/decode tok/s + per-op time breakdown
./build/gpt2 --bench --naive          # the unoptimized baseline, for before/after
```

Options: `--temperature T`, `--top-k K`, `--seed S`, `--no-cache` (recompute the whole sequence
every step), `--threads N`, `--no-simd`. Run `./build/gpt2 --help` for the full list.

### CUDA (Kaggle or any Linux machine with an NVIDIA GPU)

**Kaggle:** open [`kaggle/run.ipynb`](kaggle/run.ipynb) in a Kaggle notebook. In the settings panel
choose **Accelerator: GPU T4** (or P100) and **Internet: On**, then *Run All*. The notebook clones
this repo, exports the weights, builds with CUDA, and runs all 9 tests. It then benchmarks CPU vs
GPU naive vs tiled vs auto, and generates sample text on the GPU.

**Locally**, with the CUDA toolkit installed:

```bash
cmake -B build -DGPT2_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75   # 75 = T4, 60 = P100, 86 = RTX 30xx
cmake --build build -j && ctest --test-dir build              # 9 tests
./build/gpt2 "Alan Turing was" --device cuda
./build/gpt2 --bench --device cuda --gpu-matmul auto          # or naive / tiled
```

`GPT2_CUDA` is off by default, so machines without CUDA (e.g. a Mac) build exactly as before. On
such a build, `--device cuda` exits with a clear error.

## Results

The benchmark is the same everywhere: `./build/gpt2 --bench` runs a 128-token prompt (prefill),
then 64 decode steps with the KV cache. Numbers are means over 5 runs after a warmup. All runs use
float32. The CPU before/after pair is the median of interleaved runs, to cancel thermal drift.
The full log with per-op profiles is in [`bench/RESULTS.md`](bench/RESULTS.md).

### CPU: Apple M4 (4 performance + 6 efficiency cores, 16 GB)

| | prefill tok/s | decode tok/s |
|---|---:|---:|
| naive (single-threaded reference ops) | 163.6 | 91.4 |
| optimized (thread pool + NEON, 10 threads) | **1578.2** | **144.3** |
| speedup | 9.6× | 1.6× |

![CPU optimization steps](docs/cpu_steps.png)

| Step | Change | Prefill | Decode |
|---|---|---:|---:|
| 0 | Baseline: naive, single-threaded | 172 | 96 |
| 1 | Persistent thread pool: multithreaded matmul and attention | 337 | 107 |
| 2 | NEON 4×16 register-blocked matmul; K-split GEMV for decode | 926 | 102 |
| 3 | Parallel NEON LM head (was 42% of decode) | 998 | 129 |
| 4 | Parallel GELU (was 28% of prefill) | 1248 | 127 |
| 5 | Use all 10 cores (measured sweep) | 1578 | 144 |

### GPU: NVIDIA Tesla T4 (Kaggle)

| `--gpu-matmul` | prefill tok/s | decode tok/s |
|---|---:|---:|
| naive: one thread per output, 16×16 blocks | 2726 | 238 |
| tiled: 16×16 shared-memory tiles | 3811 | 140 |
| **auto** (default): tiled when M > 1, matvec when M = 1 | **4345** | **241** |

**Compared with the optimized M4 CPU** (not Kaggle's small host CPU, which would flatter the GPU):
the T4 is **2.8× faster on prefill** (4345 vs 1578) and **1.7× faster on decode** (241 vs 144).
Both are fp32 with straightforward kernels. The decode number is still well below what the T4's
memory bandwidth allows (see below).

## How it's verified

Every component is tested against Hugging Face `transformers` (float32). The Python scripts dump
the references, and the C++ tests read them with the engine's own loader. `ctest` runs everything.

- **Layer-by-layer forward pass** (`test_model`). The forward pass exposes 87 named activations:
  the embedding, then for each of the 12 blocks `ln_1, qkv, attn_heads, attn, ln_2, mlp, out`,
  then `ln_f` and the logits. Each is compared with HF's to within 2e-3 × (1 + |ref|). The
  measured float32 noise in HF itself is about 1.5e-4. The test reports the **first** stage that
  diverges, which points at the broken op directly. Attention is also tested in isolation on HF's
  own q/k/v.
- **Causality check.** The logits for the first k tokens alone must match the first k rows of the
  full run (to 1e-5), so no position can see the future.
- **KV cache.** Prefill followed by one-token decode steps must match a full forward pass's logits
  to 1e-5. They measure bit-identical.
- **Greedy generation.** 40 greedy tokens must match HF's exactly: with the cache, without it, and
  with the naive kernels. (The smallest top-1/top-2 logit margin along the way is 0.034, so float
  noise can't flip a token.)
- **Tokenizer.** Encoding matches HF on 343 tricky strings (contractions, whitespace runs, digits,
  accents, CJK, emoji, control characters). In a one-off check it also matched on 8.3 M characters
  of real code and docs.
- **Optimized CPU kernels vs reference ops** (`test_ops_fast`, 273 cases). Covers odd shapes, 1–10
  threads, and SIMD on and off. Matmul error is bounded by 1e-5 × Σ|xᵢ·wᵢ| (the float rounding
  bound), and GELU is bit-exact.
- **CUDA kernels vs CPU ops** (`test_cuda_kernels`, 79 cases). Every GPU kernel (naive, tiled and
  matvec matmul, layernorm, softmax, GELU, residual, embedding, attention) is checked on random data.
  Shapes are chosen to break tiling assumptions: sizes not a multiple of 16, M = 1, rows longer than
  a thread block, softmax rows with −∞ entries, and attention at the full 1024-key context.
- **CUDA forward pass vs HF** (`test_cuda_model`). For each of naive, tiled and auto: all 87 stages,
  the next token, KV cache vs full forward, and 40 greedy tokens.

Mutation testing was used along the way to confirm the tests catch real bugs. For example, breaking
the KV-cache write offset fails both the cache check and greedy generation.

## Design decisions and lessons

**mmap the weights.** The exporter writes one file: a 48-byte header, a tensor table, then
64-byte-aligned float32 data. The loader `mmap`s it and hands out pointers straight into the
mapping, with no parsing or copying. Startup is near-instant, and the OS pages the 475 MB in lazily
and can share it between processes. On the GPU, the weights are uploaded once with `cudaMemcpy` and
stay resident.

**KV cache.** Without it, generating token n reruns all n positions: O(n²) work per sequence. With
it, each step computes q, k and v for the one new position only. It appends k and v to a
`[layer][position][C]` cache and attends over everything cached. Cost: 2 × 12 layers × 1024
positions × 768 × 4 B = 72 MiB. On the GPU the cache lives in device memory, and new rows are
appended with a strided `cudaMemcpy2D` straight out of the qkv buffer.

**Prefill is compute-bound; decode is memory-bound.**
- Prefill multiplies a 128-row matrix by each weight matrix. Each weight is reused 128 times, so
  the limit is FLOPs. Multithreading and NEON gave 9.6× on the CPU.
- Decode multiplies **one** row by every weight matrix. Each token must stream all 498 MB of fp32
  weights from memory, and does only 2 FLOPs per weight. The M4's ~120 GB/s caps fp32 decode near
  240 tok/s, however good the arithmetic is. That's why the CPU decode gain was only 1.6×. NEON
  changed decode by nothing. The gain came from moving more bytes per second: a K-split GEMV that
  streams contiguous weight rows, a parallel LM head, and enough cores to keep the memory system
  busy.

**Why tiling hurt decode on the GPU.** Tiled matmul assigns a 16×16 block of threads to a 16×16
tile of the output, stages 16×16 tiles of the inputs in shared memory, and reuses each loaded value
16 times. That's a 1.4× prefill win. At M = 1, though, only 1 of the 16 rows in each tile exists:
- 15/16 of the threads have no output.
- They still load zero padding.
- Every block stops at two `__syncthreads()` per k-tile, for one row of work.

Decode fell from 238 (naive) to 140 tok/s. **Data reuse is worthless when there's nothing to
reuse.**

**Auto dispatch.** `--gpu-matmul auto` (the default) picks the kernel by shape: tiled when M > 1, and
a matrix-vector launch when M = 1 (1-D blocks of 256 threads, one thread per output column). It
gives the best of both on every metric. Prefill also gains 14% over pure tiled: prefill only needs
the **last** row's logits, so the 50257-wide LM head is an M = 1 matmul too. The honest caveat:
auto's decode (241) is no faster than naive (238). The idle threads weren't the bottleneck, which
leads to the next point.

**Where GPU decode loses time.** One token reads 498 MB, which takes ~1.6 ms at the T4's 320 GB/s,
a ceiling of ~640 tok/s. Measured is 4.1 ms/token, about 38% of peak bandwidth. The likely culprit
(not yet confirmed with Nsight) is parallelism. With one thread per output column, a 768-wide output
is only 768 threads (3 blocks on a 40-SM GPU), each walking K serially. On top of that come about
150 kernel launches per token.

## Future work

- **Split-K GEMV for decode.** Use a warp per group of output columns, spread K across the lanes,
  and reduce with shuffles, so every SM streams weights. This is the direct fix for GPU decode.
- **fp16 / int8 weights.** Decode is bandwidth-bound, so halving or quartering the bytes per token
  raises the ceiling proportionally on both CPU and GPU (fp16 ≈ 2×). Tensor cores would speed up
  prefill too.
- **Fused kernels and CUDA Graphs.** Fuse layernorm into the next matmul, bias + GELU, residual
  into the projection, and q/k/v + attention for decode. Capture the per-token kernel sequence in a
  CUDA Graph. Together these cut ~150 launches and several activation round-trips per token.
- **Batching.** Decode several sequences per step. The weights are read once for all of them, so
  throughput scales almost linearly until the step becomes compute-bound.
- **Flash-style attention** for long contexts: tile over keys with an online softmax, instead of
  keeping a full score row in shared memory.
