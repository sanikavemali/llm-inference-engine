# Benchmark log

CPU (Apple M4) first, then GPU (Kaggle T4) at the end.

## CPU optimization

Machine: Apple M4 (4 performance + 6 efficiency cores), 16 GB. Build: `-O2`, float32.
Command: `./build/gpt2 --bench` = 128-token prompt (prefill) + 64 decode steps with the
KV cache, mean of 5 runs after 1 warmup. Per-op breakdown from 2 separate profiled runs.

| step | change | prefill tok/s | decode tok/s |
|---|---|---:|---:|
| 0 | baseline (naive, single-threaded) | 172.1 | 96.4 |
| 1 | multithreaded matmul + attention (4 P-cores) | 336.6 | 106.9 |
| 2 | NEON register-blocked matmul | 925.8 | 102.4 |
| 3 | parallel NEON LM head (logits) | 998.4 | 128.8 |
| 4 | parallel GELU | 1247.5 | 127.4 |
| 5 | default threads 4 -> all 10 cores | 1578.2 | 144.3 |

Final before/after, interleaved runs under the same thermal conditions (median of 3):
naive **163.6 / 91.4** vs optimized **1578.2 / 144.3** tok/s, i.e. **9.6x prefill, 1.6x decode**.
Steps 0-4 were measured one after another during the session; step 5 is the interleaved median.

## Step 0: baseline

```
prefill:    172.1 tok/s  (+/- 0.3)     743.70 ms per 128-token prompt
decode:      96.4 tok/s  (+/- 0.7)      10.38 ms per token

  op             prefill ms       %    decode ms/tok       %
  embed                0.02    0.0%            0.000    0.0%
  layernorm            2.93    0.4%            0.023    0.2%
  matmul             687.29   92.0%            5.498   52.9%
  attention           21.32    2.9%            0.752    7.2%
    (softmax)          2.06    0.3%            0.039    0.4%   part of attention
  gelu                31.01    4.2%            0.235    2.3%
  residual             0.24    0.0%            0.001    0.0%
  logits               3.83    0.5%            3.850   37.0%
  other                0.25    0.0%            0.034    0.3%
  total              746.90  100.0%           10.393  100.0%
```
- Prefill: matmul is 92%. ~21.8 GFLOP in 0.69 s = ~32 GFLOP/s on one core (compute-bound).
- Decode: every token streams all 498 MB of weights. Matmul reads 340 MB in 5.5 ms (~62 GB/s),
  logits read wte (154 MB) in 3.85 ms (~40 GB/s). M4 memory bandwidth is ~120 GB/s, so
  fp32 decode is capped near 120 / 0.498 = ~240 tok/s.

## Step 1: multithreading (thread pool, 4 threads = performance cores)

```
prefill:    336.6 tok/s  (+/- 7.2)     380.23 ms per 128-token prompt
decode:     106.9 tok/s  (+/- 0.5)       9.35 ms per token

  op             prefill ms       %    decode ms/tok       %
  layernorm            3.51    0.9%            0.024    0.3%
  matmul             340.17   86.3%            4.763   50.6%
  attention            6.85    1.7%            0.338    3.6%
  gelu                38.19    9.7%            0.250    2.7%
  logits               4.71    1.2%            3.993   42.5%
```
Thread scaling (`--runs 3 --threads N`), before the K-split fix for 1 thread:

| threads | prefill | decode |
|---:|---:|---:|
| 1 | 116.7 | 36.6 (96.5 after fix) |
| 2 | 212.8 | 105.3 |
| 3 | 282.0 | 107.1 |
| 4 | 333.3 | 106.2 |
| 6 | 381.5 | 119.0 |
| 10 | 465.5 | 116.4 |

- First attempt split every matmul into 64-column blocks: decode got SLOWER (96 -> 71 tok/s).
  With one token, each thread read a 256-byte piece of every W row and then jumped
  3-12 KB: a strided pattern the prefetcher cannot stream. Fix: for M <= 4 split K instead,
  so each task streams a contiguous slab of W rows into a private partial sum, then reduce.
- Decode plateaus at ~107 tok/s from 2 threads: logits (single-threaded) are now 42% of
  each token (Amdahl), and the matmuls run at ~72 GB/s.
- Prefill scales with cores, but the 1-thread fast kernel (117 tok/s) is slower than naive
  (172): a 64-column block of W is re-read from L2 for every one of the 128 rows.
  Next: a register-blocked SIMD kernel.

## Step 2: NEON matmul (4x16 register-blocked micro-kernel; 4-row K-split for decode)

```
prefill:    925.8 tok/s  (+/- 16.0)     138.26 ms per 128-token prompt
decode:     102.4 tok/s  (+/- 2.0)       9.77 ms per token

  op             prefill ms       %    decode ms/tok       %
  layernorm            3.26    2.4%            0.025    0.3%
  matmul              87.16   63.1%            4.837   50.1%
  attention            7.25    5.2%            0.397    4.1%
  gelu                35.39   25.6%            0.254    2.6%
  logits               4.53    3.3%            4.081   42.2%
```
- Prefill matmul 340 -> 87 ms (3.9x): ~250 GFLOP/s on 4 cores. The compiler already
  vectorized the scalar loop; the win is register blocking: a 4x16 output tile stays in
  16 NEON registers for the whole K loop, so each W vector loaded feeds 4 FMAs and the
  output is never loaded/stored inside the loop.
- Decode unchanged (within noise): it is memory-bound, and SIMD does not reduce the
  340 MB of weights each token must read.
- Now hot: decode -> logits (42%, still single-threaded); prefill -> gelu (26%, single-threaded).

## Step 3: logits (profile: 42% of decode, still single-threaded)

```
prefill:    998.4 tok/s  (+/- 5.9)     128.20 ms per 128-token prompt
decode:     128.8 tok/s  (+/- 4.7)       7.76 ms per token

  op             prefill ms       %    decode ms/tok       %
  layernorm            3.30    2.6%            0.024    0.3%
  matmul              80.65   62.6%            4.784   63.2%
  attention            6.39    5.0%            0.362    4.8%
  gelu                35.86   27.8%            0.249    3.3%
  logits               2.12    1.6%            2.109   27.9%
```
- LM head = 50257 dot products against contiguous wte rows (154 MB). Split into chunks of
  512 contiguous rows (no reduction needed), NEON dot products 4 rows at a time.
- 4.08 -> 2.11 ms/token. Logits now stream ~73 GB/s and matmul ~71 GB/s: both sit at
  the same ceiling, i.e. what 4 P-cores can pull from memory.
- Now hot: prefill -> gelu (28%, single-threaded scalar tanh).

## Step 4: GELU (profile: 28% of prefill, single-threaded)

```
prefill:   1247.5 tok/s  (+/- 12.3)     102.61 ms per 128-token prompt
decode:     127.4 tok/s  (+/- 5.3)       7.85 ms per token
  gelu                 8.24    7.9%            0.227    3.0%    (was 35.86 ms prefill)
```
- 4.7M scalar tanh calls per prefill. Elementwise, so split into 16K-element chunks;
  same std::tanh, results bit-identical. Decode (3072 values) is one chunk, run inline.

## Step 5: thread count (data-driven)

Interleaved rounds (4, 6, 10, 4, 6, 10, ...), medians of 3:

| threads | prefill | decode |
|---:|---:|---:|
| 4 (P-cores) | 1050 | 130.6 |
| 6 | 1277 | 149.3 |
| 10 (all) | 1504 | 143.1 |

- Prefill (compute-bound) scales with every core, efficiency cores included.
- Decode (memory-bound) needs more than the 4 P-cores to saturate DRAM: per-core
  outstanding-miss limits cap each core's bandwidth. Past ~6 threads it flattens: each of
  ~100 parallel ops per token waits for its slowest participant.
- Default is now all cores (best prefill, within 4% of best decode, portable).

Final profile (10 threads):
```
prefill:   1507.3 tok/s  (+/- 17.1)      84.92 ms per 128-token prompt
decode:     145.1 tok/s  (+/- 1.9)       6.89 ms per token
  op             prefill ms       %    decode ms/tok       %
  layernorm            4.35    5.2%            0.028    0.4%
  matmul              66.31   79.1%            4.699   67.8%
  attention            5.42    6.5%            0.450    6.5%
  gelu                 5.43    6.5%            0.245    3.5%
  logits               1.47    1.8%            1.462   21.1%
```
- Logits now stream 154 MB in 1.46 ms = ~105 GB/s, near the M4's ~120 GB/s peak.
- Decode matmuls reach only ~72 GB/s: 48 small ops per token (2.4-9.4 MB each), each with
  two barriers (K-split + reduce). That per-op overhead is the next target.

## Next ideas (not done)
- Fewer barriers per decode matmul (fuse the reduction, or fuse q/k/v + MLP ops).
- Smaller weights: fp16 or int8 halves/quarters the bytes per token, the real decode limit
  (fp32 ceiling ~240 tok/s at 120 GB/s; fp16 ~480).
- Batching several sequences per decode step: same weight reads, more tokens.

# GPU (CUDA) results: Kaggle Tesla T4

Same benchmark (128-token prompt, then 64 decode steps with the KV cache), `./build/gpt2 --bench --device cuda`.

| matmul kernel (`--gpu-matmul`) | prefill tok/s | decode tok/s |
|---|---:|---:|
| naive (16x16 blocks, one thread per output, no reuse) | 2726 | 238 |
| tiled (16x16 shared-memory tiles) | 3811 | 140 |
| **auto** (tiled if M>1, matvec if M=1) - default | **4345** | **241** |

Run with all three modes, all 9 tests passing. An earlier run (before auto existed) gave
naive 2816 / 240 and tiled 3896 / 143, so run-to-run spread is roughly 2-3%.

- Prefill (M = 128): tiling reuses each loaded value 16 times, so tiled is 1.4x faster than naive.
- Decode (M = 1): a 16x16 block has one useful row. Tiled is worst: the idle threads still load
  zero-padded tiles, and every block waits at two `__syncthreads()` per k-tile for one row of work.
- `auto` (the default): tiled for prefill, and for M = 1 a matrix-vector launch of the naive kernel
  with 1-D blocks of 256 threads along N (every thread owns one output column).
  - Decode: 1.7x faster than tiled, but **no faster than naive** (241 vs 238, within noise). So
    idle threads were not what limited naive decode.
  - Prefill: 14% faster than tiled, because prefill only needs the LAST row's logits. That LM head
    (M = 1, N = 50257, 154 MB of weights) now goes to matvec instead of the tiled kernel.

vs the optimized M4 CPU (1578 / 144): the T4 is **2.8x on prefill and 1.7x on decode**.

### Why GPU decode is still far from its limit
- One token reads all 498 MB of fp32 weights. At the T4's 320 GB/s that is ~1.6 ms, a ceiling
  of ~640 tok/s. We measure 4.1 ms/token (~120 GB/s effective, 38% of peak).
- Likely cause (not yet profiled with Nsight): too little parallelism per matmul at M = 1.
  - With one thread per output column, a 768-wide output (attention c_proj, MLP c_proj) is 768
    threads = 3 blocks on a 40-SM GPU.
  - Each of those threads walks all of K (768 or 3072) serially.
  - ~150 small kernel launches per token add fixed overhead on top.
- Fix: a split-K GEMV, with a warp (or block) per group of output columns, the K range split
  across lanes, and a shuffle reduction. Then every SM streams weights, plus fused kernels / CUDA
  Graphs to cut launches.
