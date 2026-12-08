# Performance summary

- weights streamed per frame: talker 0.89 GB + code predictor (x15) 2.42 GB = **3.31 GB**
- measured achievable DRAM bandwidth (D2D copy): **921 GB/s**
- memory-bound lower bound at bs=1: **3.60 ms/frame**

## Ablation (bs=1, medium text)

| mode | ms/frame | speedup | RTF | achieved BW (GB/s) | roofline eff. |
|---|---|---|---|---|---|
| hf | 68.04 | 1.0x | 0.854 | 49 | 5% |
| fast-eager | 30.37 | 2.2x | 0.383 | 109 | 12% |
| fast-eager-triton | 17.92 | 3.8x | 0.227 | 185 | 20% |
| fast-graph | 11.63 | 5.8x | 0.148 | 284 | 31% |
| fast | 6.37 | 10.7x | 0.083 | 520 | 56% |
| fast + fused sampler | 5.89 | 11.6x | 0.077 | 562 | 61% |

## Batch scaling (medium text)

| mode | batch | ms/step | frames/s | audio sec / wall sec | peak mem GiB |
|---|---|---|---|---|---|
| hf | 1 | 65.07 | 15 | 1.2 | 2.26 |
| hf | 2 | 66.92 | 29 | 2.3 | 2.54 |
| hf | 4 | 62.49 | 62 | 4.9 | 3.06 |
| hf | 8 | 66.40 | 110 | 8.6 | 4.12 |
| hf | 16 | 67.14 | 210 | 16.1 | 6.53 |
| fast | 1 | 6.39 | 156 | 12.1 | 2.55 |
| fast | 2 | 7.31 | 266 | 20.1 | 3.07 |
| fast | 4 | 7.42 | 517 | 37.6 | 4.08 |
| fast | 8 | 7.70 | 940 | 63.3 | 6.21 |
| fast | 16 | 9.00 | 1654 | 100.5 | 10.34 |
