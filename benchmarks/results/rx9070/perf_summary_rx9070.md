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
| fast + Triton GEMV + fused SiLU GEMV + fused KV append (AMD only; ROCm default) | - | - | - | 9.39 | 11.9x | 63% |
| fast + fused sampler (4090 only) | 5.89 | 11.6x | - | - | - | - |

## End-to-end RTF (bs=1, medium text; generation time / audio length, lower is better)

| config | RTX 4090 | RX 9070 |
|---|---|---|
| original, default settings | 0.854 | 1.660 (decoder 2.77 s) |
| original + MIOpen FAST find | - | 1.461 (decoder 0.24 s) |
| fast path | 0.077 | 0.131 (decoder 0.09 s) |

## Weight-only quantization on RX 9070 (bs=1, idle GPU, 2026-12-16)

ms/frame = median over runs (each run: median of 5 iterations); [min, max] over runs.

| config | runs | ms/frame medium | ms/frame long | vs original (medium) | RTF medium |
|---|---|---|---|---|---|
| original model (HF, sdpa) | 1 | 112.43 [112.43, 112.43] | 112.24 [112.24, 112.24] | 1.0x | 1.426 |
| fast path, BF16 | 4 | 9.00 [8.95, 9.16] | 8.83 [8.83, 8.84] | 12.5x | 0.122 |
| fast path + CP W4 QAD, heads W8, Talker W8 RTN (default quant) | 4 | 5.75 [5.73, 5.76] | 5.09 [5.08, 5.12] | 19.6x | 0.079 |
| fast path + CP W4 QAD, heads W8, Talker W4 QAD (speed option) | 4 | 4.98 [4.89, 5.73] | 4.73 [4.70, 5.61] | 22.6x | 0.078 |

Quality at batch 1 (96 utterances, paired vs the BF16 fast path): results/rx9070/quality_quant_dot2_bs1_20261215/quality_report.txt; runaway rate (2 x 256 samples): results/rx9070/runaway_rate_bs1_quant_rx9070_20261215.json. Quantized GEMVs run at batch 1 only; batch > 1 reads the BF16 weights.

## Per-frame kernel work on RX 9070 (bs=1, 2026-12-16)

Per-call GPU time under graph replay (`benchmarks/microbench_fused_kernels.py`, `benchmarks/sweep_attn_config.py`). An empty graph node costs 1.5-2.6 us, so removing a kernel only pays off when the work it moves is not slower.

| change | us per call | kept? | switch |
|---|---|---|---|
| add + RMSNorm in the prologue of plain W4 dot2 GEMVs | 14.4 -> 12.1 | yes (default) | `QWEN_TTS_FUSE_NORM=auto` |
| add + RMSNorm in every packed GEMV prologue | W8 qkv 14.4 -> 17.9, W8 gate_up 20.4 -> 26.6 | no | `QWEN_TTS_FUSE_NORM=all` |
| q/k RMSNorm + RoPE inside decode attention (code predictor) | +18.7 in attention vs 3.4 as its own kernel | no | `QWEN_TTS_FUSE_QK=1` |
| code-predictor RoPE rows gathered once per generation | -30 gather kernels per frame | yes | `QWEN_TTS_CP_ROPE_CACHE=0` turns it off |
| attention launch config by cache capacity | code predictor 16.0 -> 7.3; talker 23.5 -> 18.4 (300 keys), 32.3 -> 20.4 (1500 keys) | yes | `QWEN_TTS_ATTN_TUNED=0` turns it off |

The q/k norm inside attention is slower because the kernel runs only B x 8 programs, each doing the q norm, the new-key norm and the cache write as serial chains of dependent loads, and that variant needs 256 VGPRs with spills. Kernels per frame (default quant): 951 -> 846.

End-to-end, talker ms/frame, median of interleaved runs (5 iterations each), idle GPU:

| config | runs | short | medium | long |
|---|---|---|---|---|
| default quant, original path | 3 | 7.13 | 5.87 | 5.69 |
| default quant, W4 norm fold + CP RoPE rows | 3 | 7.25 | 5.60 | 5.49 |
| default quant, + attention config | 3 | 6.66 | 5.65 | 5.08 |
| speed quant (Talker W4 QAD), original path | 3 | 7.50 | 5.57 | 5.34 |
| speed quant, all three | 3 | 7.05 | 4.94 | 4.72 |
| BF16, original path | 3 | 10.85 | 9.47 | 9.36 |
| BF16, CP RoPE rows + attention config | 3 | 10.32 | 8.96 | 8.83 |

Medium medians are inflated by a warm-up transient: the benchmark warms up on the short clip only, so the first medium iteration rebuilds the state and re-captures the graph, and with sampling the next one or two are still slow (results/rx9070/per_iteration_T8r_rx9070_20261216.txt). In steady state (iterations 4-5) the default quant runs medium at 5.2 ms/frame with the attention config and 5.6 without. The method is unchanged to stay comparable with all earlier numbers. Files: `kernelwork_<quant>_<variant>_*.json`, variants nofusion, normfold-all, qknorm-in-attn, normfold-w4, roperows, attncfg. Teacher-forced TV is unchanged by every variant (`teacher_forced_<variant>_rx9070_20261216.json`).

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
