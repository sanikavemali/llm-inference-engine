# CPU optimization log

Machine: Apple M4 (4 performance + 6 efficiency cores), 16 GB. Build: `-O2`, float32.
Command: `./build/gpt2 --bench` = 128-token prompt (prefill) + 64 decode steps with the
KV cache, mean of 5 runs after 1 warmup. Per-op breakdown from 2 separate profiled runs.

| step | change | prefill tok/s | decode tok/s |
|---|---|---:|---:|
| 0 | baseline (naive, single-threaded) | 172.1 | 96.4 |
| 1 | multithreaded matmul + attention (4 P-cores) | 336.6 | 106.9 |
| 2 | NEON register-blocked matmul | 925.8 | 102.4 |
| 3 | parallel NEON LM head (logits) | 998.4 | 128.8 |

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
