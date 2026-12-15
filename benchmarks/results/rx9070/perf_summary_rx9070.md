# Performance summary: AMD RX 9070 (ROCm, WSL2) vs RTX 4090

- AMD GPU: AMD Radeon RX 9070, torch 2.14.0+rocm10.1.0, HIP 7.16.26385
- weights streamed per frame: **3.31 GB** (talker 0.89 + code predictor x15 2.42)
- measured D2D bandwidth: RX 9070 **555 GB/s**, RTX 4090 921 GB/s (recorded)
- memory-bound lower bound at bs=1: RX 9070 **5.96 ms/frame**, RTX 4090 3.59 ms/frame

## Ablation (bs=1, medium text, talker ms per audio frame)

AMD attention: `sdpa` = torch SDPA over the static cache, `triton` = our split-K decode kernel.
(The 4090 runs use flash-attn.)

| step | RTX 4090 ms | 4090 speedup | RX 9070 ms (sdpa attn) | RX 9070 ms (triton attn) | 9070 speedup (best) | 9070 roofline eff. (best) |
|---|---|---|---|---|---|---|
| hf (original) | 68.04 | 1.0x | 111.72 | - | 1.0x | 5% |
| fast-eager | 30.37 | 2.2x | 104.01 | - | 1.1x | 6% |
| fast-eager-triton | 17.92 | 3.8x | 53.58 | 56.91 | 2.1x | 11% |
| fast-graph | 11.63 | 5.8x | 33.78 | 26.58 | 4.2x | 22% |
| fast | 6.37 | 10.7x | 19.68 | 12.49 | 8.9x | 48% |
| fast + Triton GEMV + fused SiLU GEMV + fused KV append (AMD only; ROCm default) | - | - | - | 9.39 | 11.9x | 64% |
| fast + fused sampler (4090 only) | 5.89 | 11.6x | - | - | - | - |

## End-to-end RTF (bs=1, medium text; generation time / audio length, lower is better)

| config | RTX 4090 | RX 9070 |
|---|---|---|
| original, default settings | 0.854 | 1.660 (decoder 2.77 s) |
| original + MIOpen FAST find | - | 1.461 (decoder 0.24 s) |
| fast path | 0.077 | 0.131 (decoder 0.09 s) |

## Weight-only quantization on RX 9070 (bs=1, idle GPU, 2026-12-15)

ms/frame = median over runs (each run: median of 5 iterations); [min, max] over runs.

| config | runs | ms/frame medium | ms/frame long | vs original (medium) | RTF medium |
|---|---|---|---|---|---|
| original model (HF, sdpa) | 1 | 114.85 [114.85, 114.85] | 112.56 [112.56, 112.56] | 1.0x | 1.456 |
| fast path, BF16 | 4 | 9.47 [9.46, 9.50] | 9.36 [9.35, 9.39] | 12.1x | 0.127 |
| fast path + CP W4 QAD, heads W8, Talker W8 RTN (default quant) | 4 | 5.82 [5.77, 5.87] | 5.64 [5.63, 5.68] | 19.7x | 0.089 |
| fast path + CP W4 QAD, heads W8, Talker W4 QAD (speed option) | 4 | 5.56 [5.52, 6.13] | 5.35 [5.31, 5.50] | 20.7x | 0.087 |

Quality at batch 1 (96 utterances, paired vs the BF16 fast path): results/rx9070/quality_quant_dot2_bs1_20261215/quality_report.txt; runaway rate (2 x 256 samples): results/rx9070/runaway_rate_bs1_quant_rx9070_20261215.json. Quantized GEMVs run at batch 1 only; batch > 1 reads the BF16 weights.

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
