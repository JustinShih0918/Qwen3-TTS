> 圖例：**↓** 越低越好、**↑** 越高越好；▼/▲ 為相對基準的變化；🟢/🔴 只在 95% CI 不含 0 且 |變化| ≥ 1.0% 時標示，否則 **≈**（量測不出差異）。

# Benchmark 結果（NVIDIA GeForce RTX 4090，torch 2.8.0+cu128，driver 580.196.07）

- 方法：每個 (round, config) 一個新 process；round 內 config 順序隨機（seed 記錄於 run_meta.json）；固定長度 50 / 200 frames（EOS 封鎖並檢查 frame 數），每 block 5 對 trials、warmup 3；文本 `medium`，batch 1，取樣開啟。
- **marginal ms/frame** = (t(F_long) − t(F_short)) / (F_long − F_short)，扣掉 prefill 與每次呼叫的固定成本，是穩態 decode 速度；**amortized** = t(F_long) / F_long，與舊 `real_bench.py` 定義相同（但舊數字的 frame 數並不固定）。
- 被測程式：repo rev `5eec0542659e9971699d2decd76ba6cdcb217803-dirty`、fingerprint `b335f0df59bdda0c`；harness `5eec0542659e9971699d2decd76ba6cdcb217803-dirty`。

## 1　Decode 速度

| 配置 | marginal ms/frame ↓ | Δ vs bf16（95% CI） | 加速 ↑ | amortized ms/frame ↓ | 固定開銷 ms ↓ | rounds | round 間 CV ↓ | round 內 CV ↓ | SM MHz | 最高溫 °C | throttle |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 5.773 ±0.022 | — | 1.00× | 5.811 | 7.9 | 2 | 0.04% | 0.04% | 2730 | 57 | 0% |
| bf16+c2w | 5.774 ±0.006 | ▲0.0%≈ [-0.5, +0.5] | 1.00× | 5.811 | 7.5 | 2 | 0.01% | 0.03% | 2730 | 58 | 0% |
| cp4qad+h8+T8+koptT | 2.178 ±0.002 | ▼62.3%🟢 [-62.4, -62.1] | 2.65× | 2.199 | 4.4 | 2 | 0.01% | 0.06% | 2730 | 56 | 0% |
| cp4qad+h8+T8+koptT+c2w | 2.177 ±0.007 | ▼62.3%🟢 [-62.3, -62.3] | 2.65× | 2.201 | 4.8 | 2 | 0.04% | 0.13% | 2730 | 56 | 0% |

### 指定配對比較（同 round 配對）

| A | B | Δ marginal A vs B（95% CI） | Δ amortized A vs B（95% CI） | rounds |
|---|---|---|---|---:|
| bf16+c2w | bf16 | ▲0.0%≈ [-0.5, +0.5] | ▼0.0%≈ [-0.3, +0.3] | 2 |
| cp4qad+h8+T8+koptT+c2w | cp4qad+h8+T8+koptT | ▼0.0%≈ [-0.4, +0.4] | ▲0.1%≈ [-1.0, +1.2] | 2 |
| cp4qad+h8+T8+koptT | bf16 | ▼62.3%🟢 [-62.4, -62.1] | ▼62.1%🟢 [-62.3, -62.0] | 2 |
| cp4qad+h8+T8+koptT+c2w | bf16 | ▼62.3%🟢 [-62.3, -62.3] | ▼62.1%🟢 [-62.4, -61.8] | 2 |

## 2　End-to-end（自然 EOS；frames 各配置不同，RTF 已按音訊秒數正規化；TTFA 為 proxy，非串流 API）

| 配置 | 文本 | frames（自然 EOS） | talker ms ↓ | decoder ms ↓ | RTF ↓ | Δ RTF vs 基準 | TTFA proxy ms ↓ |
|---|---|---:|---:|---:|---:|---|---:|
| bf16 | short | 44 | 264 | 27 | 0.0825 | — | 42 |
| bf16 | medium | 147 | 865 | 37 | 0.0765 | — | 42 |
| bf16 | long | 327 | 1914 | 65 | 0.0757 | — | 42 |
| bf16+c2w | short | 44 | 264 | 4 | 0.0766 | ▼7.1%🟢 [-11.2, -2.8] | 33 |
| bf16+c2w | medium | 147 | 865 | 9 | 0.0743 | ▼2.8%🟢 [-4.1, -1.5] | 33 |
| bf16+c2w | long | 327 | 1917 | 21 | 0.0741 | ▼2.1%🟢 [-2.7, -1.5] | 33 |
| cp4qad+h8+T8+koptT | short | 38 | 87 | 25 | 0.0373 | ▼54.7%🟢 [-56.6, -52.7] | 26 |
| cp4qad+h8+T8+koptT | medium | 147 | 323 | 34 | 0.0304 | ▼60.3%🟢 [-61.3, -59.3] | 26 |
| cp4qad+h8+T8+koptT | long | 307 | 687 | 63 | 0.0305 | ▼59.7%🟢 [-59.7, -59.6] | 26 |
| cp4qad+h8+T8+koptT+c2w | short | 38 | 88 | 3 | 0.0302 | ▼63.4%🟢 [-65.6, -61.0] | 18 |
| cp4qad+h8+T8+koptT+c2w | medium | 147 | 324 | 9 | 0.0283 | ▼63.0%🟢 [-63.2, -62.8] | 18 |
| cp4qad+h8+T8+koptT+c2w | long | 307 | 688 | 20 | 0.0288 | ▼62.0%🟢 [-62.3, -61.7] | 18 |
