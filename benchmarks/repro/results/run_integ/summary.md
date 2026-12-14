> 圖例：**↓** 越低越好、**↑** 越高越好；▼/▲ 為相對基準的變化；🟢/🔴 只在 95% CI 不含 0 且 |變化| ≥ 1.0% 時標示，否則 **≈**（量測不出差異）。

# Benchmark 結果（NVIDIA GeForce RTX 5070 Ti，torch 2.8.0+cu128，driver 610.88）

- 方法：每個 (round, config) 一個新 process；round 內 config 順序隨機（seed 記錄於 run_meta.json）；固定長度 50 / 200 frames（EOS 封鎖並檢查 frame 數），每 block 7 對 trials、warmup 3；文本 `medium`，batch 1，取樣開啟。
- **marginal ms/frame** = (t(F_long) − t(F_short)) / (F_long − F_short)，扣掉 prefill 與每次呼叫的固定成本，是穩態 decode 速度；**amortized** = t(F_long) / F_long，與舊 `real_bench.py` 定義相同（但舊數字的 frame 數並不固定）。
- 被測程式：repo rev `6a0c44e4733ea56a8e1fb36dba96f63aa0e22741-dirty`、fingerprint `b335f0df59bdda0c`；harness `6a0c44e4733ea56a8e1fb36dba96f63aa0e22741-dirty`。

## 1　Decode 速度

| 配置 | marginal ms/frame ↓ | Δ vs bf16（95% CI） | 加速 ↑ | amortized ms/frame ↓ | 固定開銷 ms ↓ | rounds | round 間 CV ↓ | round 內 CV ↓ | SM MHz | 最高溫 °C | throttle |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 6.447 ±0.015 | — | 1.00× | 6.490 | 8.3 | 3 | 0.09% | 0.29% | 2902 | 51 | 0% |
| cp4qad+h8+T8 | 3.190 ±0.018 | ▼50.5%🟢 [-50.8, -50.2] | 2.02× | 3.235 | 9.4 | 3 | 0.23% | 0.70% | 2902 | 46 | 0% |
| cp4qad+h8+T8+koptT | 2.358 ±0.006 | ▼63.4%🟢 [-63.5, -63.3] | 2.73× | 2.383 | 4.7 | 3 | 0.09% | 0.82% | 2908 | 48 | 0% |

### 指定配對比較（同 round 配對）

| A | B | Δ marginal A vs B（95% CI） | Δ amortized A vs B（95% CI） | rounds |
|---|---|---|---|---:|
| cp4qad+h8+T8+koptT | cp4qad+h8+T8 | ▼26.1%🟢 [-26.7, -25.5] | ▼26.3%🟢 [-26.8, -25.9] | 3 |

## 2　End-to-end（自然 EOS；frames 各配置不同，RTF 已按音訊秒數正規化；TTFA 為 proxy，非串流 API）

| 配置 | 文本 | frames（自然 EOS） | talker ms ↓ | decoder ms ↓ | RTF ↓ | Δ RTF vs 基準 | TTFA proxy ms ↓ |
|---|---|---:|---:|---:|---:|---|---:|
| bf16 | short | 37 | 249 | 28 | 0.0931 | — | 52 |
| bf16 | medium | 144 | 948 | 47 | 0.0864 | — | 50 |
| bf16 | long | 316 | 2079 | 96 | 0.0859 | — | 50 |
| cp4qad+h8+T8 | short | 37 | 130 | 29 | 0.0532 | ▼42.9%🟢 [-44.0, -41.7] | 36 |
| cp4qad+h8+T8 | medium | 149 | 494 | 47 | 0.0455 | ▼47.4%🟢 [-47.5, -47.2] | 37 |
| cp4qad+h8+T8 | long | 293 | 972 | 80 | 0.0449 | ▼47.7%🟢 [-48.0, -47.4] | 37 |
| cp4qad+h8+T8+koptT | short | 42 | 106 | 29 | 0.0391 | ▼58.0%🟢 [-60.1, -55.8] | 32 |
| cp4qad+h8+T8+koptT | medium | 146 | 347 | 48 | 0.0337 | ▼60.9%🟢 [-61.1, -60.8] | 32 |
| cp4qad+h8+T8+koptT | long | 300 | 727 | 82 | 0.0338 | ▼60.7%🟢 [-60.8, -60.6] | 33 |
