> 圖例：**↓** 越低越好、**↑** 越高越好；▼/▲ 為相對基準的變化；🟢/🔴 只在 95% CI 不含 0 且 |變化| ≥ 1.0% 時標示，否則 **≈**（量測不出差異）。

# Benchmark 結果（NVIDIA GeForce RTX 5070 Ti，torch 2.8.0+cu128，driver 610.88）

- 方法：每個 (round, config) 一個新 process；round 內 config 順序隨機（seed 記錄於 run_meta.json）；固定長度 50 / 200 frames（EOS 封鎖並檢查 frame 數），每 block 7 對 trials、warmup 3；文本 `medium`，batch 1，取樣開啟。
- **marginal ms/frame** = (t(F_long) − t(F_short)) / (F_long − F_short)，扣掉 prefill 與每次呼叫的固定成本，是穩態 decode 速度；**amortized** = t(F_long) / F_long，與舊 `real_bench.py` 定義相同（但舊數字的 frame 數並不固定）。
- 被測程式：repo rev `ba6dbb57b34849a06cb60e437ae6b184a942c108`、fingerprint `b335f0df59bdda0c`；harness `ba6dbb57b34849a06cb60e437ae6b184a942c108`。

## 1　Decode 速度

| 配置 | marginal ms/frame ↓ | Δ vs bf16（95% CI） | 加速 ↑ | amortized ms/frame ↓ | 固定開銷 ms ↓ | rounds | round 間 CV ↓ | round 內 CV ↓ | SM MHz | 最高溫 °C | throttle |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 6.574 ±0.005 | — | 1.00× | 6.612 | 8.3 | 5 | 0.07% | 0.17% | 2905 | 48 | 0% |
| cp4qad+h8+T8 | 3.259 ±0.026 | ▼50.4%🟢 [-50.8, -50.0] | 2.02× | 3.306 | 9.3 | 5 | 0.64% | 0.42% | 2903 | 45 | 0% |
| cp4qad+h8+T8+fused | 2.996 ±0.051 | ▼54.4%🟢 [-55.2, -53.6] | 2.19× | 3.043 | 8.9 | 5 | 1.38% | 0.28% | 2902 | 48 | 0% |
| cp4qad+h8+T8+fusedT | 2.951 ±0.025 | ▼55.1%🟢 [-55.5, -54.7] | 2.23× | 2.974 | 4.8 | 5 | 0.68% | 0.18% | 2897 | 49 | 0% |
| cp4qad+h8+T8+koptT | 2.377 ±0.064 | ▼63.9%🟢 [-64.8, -62.9] | 2.77× | 2.400 | 4.6 | 5 | 2.16% | 0.31% | 2909 | 46 | 0% |

### 指定配對比較（同 round 配對）

| A | B | Δ marginal A vs B（95% CI） | Δ amortized A vs B（95% CI） | rounds |
|---|---|---|---|---:|
| cp4qad+h8+T8+fusedT | cp4qad+h8+T8 | ▼9.4%🟢 [-10.9, -8.0] | ▼10.0%🟢 [-11.5, -8.5] | 5 |
| cp4qad+h8+T8+koptT | cp4qad+h8+T8+fusedT | ▼19.5%🟢 [-21.9, -17.0] | ▼19.3%🟢 [-21.8, -16.7] | 5 |

## 2　End-to-end（自然 EOS；frames 各配置不同，RTF 已按音訊秒數正規化；TTFA 為 proxy，非串流 API）

| 配置 | 文本 | frames（自然 EOS） | talker ms ↓ | decoder ms ↓ | RTF ↓ | Δ RTF vs 基準 | TTFA proxy ms ↓ |
|---|---|---:|---:|---:|---:|---|---:|
| bf16 | short | 37 | 253 | 29 | 0.0946 | — | 49 |
| bf16 | medium | 144 | 965 | 48 | 0.0878 | — | 48 |
| bf16 | long | 316 | 2119 | 97 | 0.0875 | — | 49 |
| cp4qad+h8+T8 | short | 37 | 132 | 29 | 0.0540 | ▼42.9%🟢 [-44.0, -41.9] | 35 |
| cp4qad+h8+T8 | medium | 149 | 508 | 47 | 0.0466 | ▼47.0%🟢 [-47.3, -46.7] | 35 |
| cp4qad+h8+T8 | long | 293 | 1000 | 83 | 0.0462 | ▼47.2%🟢 [-47.6, -46.8] | 36 |
| cp4qad+h8+T8+fused | short | 37 | 124 | 30 | 0.0503 | ▼46.8%🟢 [-48.5, -45.0] | 34 |
| cp4qad+h8+T8+fused | medium | 148 | 462 | 48 | 0.0431 | ▼50.9%🟢 [-51.7, -50.1] | 34 |
| cp4qad+h8+T8+fused | long | 309 | 966 | 98 | 0.0428 | ▼51.1%🟢 [-51.7, -50.5] | 34 |
| cp4qad+h8+T8+fusedT | short | 41 | 131 | 28 | 0.0459 | ▼51.4%🟢 [-52.0, -50.9] | 33 |
| cp4qad+h8+T8+fusedT | medium | 144 | 428 | 48 | 0.0412 | ▼53.1%🟢 [-53.5, -52.6] | 33 |
| cp4qad+h8+T8+fusedT | long | 312 | 946 | 95 | 0.0416 | ▼52.4%🟢 [-52.9, -52.0] | 34 |
| cp4qad+h8+T8+koptT | short | 42 | 105 | 28 | 0.0390 | ▼58.8%🟢 [-59.7, -57.9] | 31 |
| cp4qad+h8+T8+koptT | medium | 146 | 349 | 48 | 0.0340 | ▼61.3%🟢 [-62.2, -60.3] | 31 |
| cp4qad+h8+T8+koptT | long | 300 | 735 | 83 | 0.0342 | ▼60.9%🟢 [-61.9, -60.0] | 31 |
