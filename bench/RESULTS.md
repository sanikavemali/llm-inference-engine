# CPU optimization log

Machine: Apple M4 (4 performance + 6 efficiency cores), 16 GB. Build: `-O2`, float32.
Command: `./build/gpt2 --bench` = 128-token prompt (prefill) + 64 decode steps with the
KV cache, mean of 5 runs after 1 warmup. Per-op breakdown from 2 separate profiled runs.

| step | change | prefill tok/s | decode tok/s |
|---|---|---:|---:|
| 0 | baseline (naive, single-threaded) | 172.1 | 96.4 |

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
