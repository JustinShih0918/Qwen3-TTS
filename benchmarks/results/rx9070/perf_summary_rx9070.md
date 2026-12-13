# Performance summary: AMD RX 9070 (ROCm, WSL2) vs RTX 4090

- AMD GPU: AMD Radeon RX 9070, torch 2.14.0+rocm10.1.0, HIP 7.16.26385
- weights streamed per frame: **3.31 GB** (talker 0.89 + code predictor x15 2.42)
- measured D2D bandwidth: RX 9070 **558 GB/s**, RTX 4090 921 GB/s (recorded)
- memory-bound lower bound at bs=1: RX 9070 **5.93 ms/frame**, RTX 4090 3.59 ms/frame

## Ablation (bs=1, medium text, talker ms per audio frame)

AMD attention: `sdpa` = torch SDPA over the static cache, `triton` = our split-K decode kernel.
(The 4090 runs use flash-attn.)

| step | RTX 4090 ms | 4090 speedup | RX 9070 ms (sdpa attn) | RX 9070 ms (triton attn) | 9070 speedup (best) | 9070 roofline eff. (best) |
|---|---|---|---|---|---|---|
| hf (original) | 68.04 | 1.0x | 111.72 | - | 1.0x | 5% |
| fast-eager | 30.37 | 2.2x | 104.01 | - | 1.1x | 6% |
| fast-eager-triton | 17.92 | 3.8x | 53.58 | 56.91 | 2.1x | 11% |
| fast-graph | 11.63 | 5.8x | 33.78 | 26.58 | 4.2x | 22% |
| fast | 6.37 | 10.7x | 19.68 | 12.49 | 8.9x | 47% |
| fast + Triton GEMV + fused SiLU GEMV + fused KV append (AMD only; ROCm default) | - | - | - | 9.39 | 11.9x | 63% |
| fast + fused sampler (4090 only) | 5.89 | 11.6x | - | - | - | - |

## End-to-end RTF (bs=1, medium text; generation time / audio length, lower is better)

| config | RTX 4090 | RX 9070 |
|---|---|---|
| original, default settings | 0.854 | 1.660 (decoder 2.77 s) |
| original + MIOpen FAST find | - | 1.461 (decoder 0.24 s) |
| fast path | 0.077 | 0.131 (decoder 0.09 s) |

## Batch scaling on RX 9070 (medium text)

| mode | batch | ms/step | frames/s | audio sec / wall sec | peak mem GiB |
|---|---|---|---|---|---|
| fast@triton | 1 | 12.75 | 78 | 5.2 | 3.31 |
| fast@triton | 2 | 12.34 | 157 | 10.4 | 3.89 |
| fast@triton | 4 | 12.59 | 304 | 19.0 | 5.03 |
| fast@triton | 8 | 13.41 | 556 | 31.2 | 7.32 |
| fast@triton | 16 | 14.90 | 977 | 30.4 | 11.91 |
| hf | 1 | 117.50 | 9 | 0.7 | 2.89 |
| hf | 2 | 118.93 | 17 | 1.3 | 3.21 |
| hf | 4 | 120.76 | 32 | 2.4 | 3.86 |
| hf | 8 | 118.78 | 59 | 4.4 | 5.15 |
| hf | 16 | 120.39 | 122 | 8.9 | 7.73 |
