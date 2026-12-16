> 圖例：**↓** 越低越好、**↑** 越高越好；▼/▲ 為相對基準的變化；🟢/🔴 只在 95% CI 不含 0 且 |變化| ≥ 1.0% 時標示，否則 **≈**（量測不出差異）。

# Benchmark 結果（NVIDIA GeForce RTX 4090，torch 2.8.0+cu128，driver 580.196.07）

- 方法：每個 (round, config) 一個新 process；round 內 config 順序隨機（seed 記錄於 run_meta.json）；固定長度 50 / 200 frames（EOS 封鎖並檢查 frame 數），每 block 7 對 trials、warmup 3；文本 `medium`，batch 1，取樣開啟。
- **marginal ms/frame** = (t(F_long) − t(F_short)) / (F_long − F_short)，扣掉 prefill 與每次呼叫的固定成本，是穩態 decode 速度；**amortized** = t(F_long) / F_long，與舊 `real_bench.py` 定義相同（但舊數字的 frame 數並不固定）。
- 被測程式：repo rev `636fc0f4ecf45e8d5ac37065e2a0f1e1135b64cf`、fingerprint `b335f0df59bdda0c`；harness `636fc0f4ecf45e8d5ac37065e2a0f1e1135b64cf`。

## 1　Decode 速度

| 配置 | marginal ms/frame ↓ | Δ vs bf16（95% CI） | 加速 ↑ | amortized ms/frame ↓ | 固定開銷 ms ↓ | rounds | round 間 CV ↓ | round 內 CV ↓ | SM MHz | 最高溫 °C | throttle |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 5.770 ±0.002 | — | 1.00× | 5.805 | 7.0 | 3 | 0.01% | 0.02% | 2730 | 58 | 0% |
| cp4qad+h8+T8 | 2.990 ±0.003 | ▼48.2%🟢 [-48.2, -48.1] | 1.93× | 3.025 | 7.1 | 3 | 0.03% | 0.04% | 2730 | 57 | 0% |
| cp4qad+h8+T8+fusedT | 2.495 ±0.006 | ▼56.8%🟢 [-56.9, -56.7] | 2.31× | 2.518 | 4.7 | 3 | 0.10% | 0.05% | 2726 | 60 | 0% |
| cp4qad+h8+T8+koptT | 2.193 ±0.001 | ▼62.0%🟢 [-62.0, -62.0] | 2.63× | 2.215 | 4.3 | 3 | 0.02% | 0.05% | 2730 | 57 | 0% |

### 指定配對比較（同 round 配對）

| A | B | Δ marginal A vs B（95% CI） | Δ amortized A vs B（95% CI） | rounds |
|---|---|---|---|---:|
| cp4qad+h8+T8+fusedT | cp4qad+h8+T8 | ▼16.6%🟢 [-16.8, -16.3] | ▼16.8%🟢 [-17.1, -16.5] | 3 |
| cp4qad+h8+T8+koptT | cp4qad+h8+T8+fusedT | ▼12.1%🟢 [-12.3, -11.9] | ▼12.1%🟢 [-12.3, -11.8] | 3 |
| cp4qad+h8+T8+koptT | cp4qad+h8+T8 | ▼26.7%🟢 [-26.7, -26.6] | ▼26.8%🟢 [-26.9, -26.7] | 3 |

## 2　End-to-end（自然 EOS；frames 各配置不同，RTF 已按音訊秒數正規化；TTFA 為 proxy，非串流 API）

| 配置 | 文本 | frames（自然 EOS） | talker ms ↓ | decoder ms ↓ | RTF ↓ | Δ RTF vs 基準 | TTFA proxy ms ↓ |
|---|---|---:|---:|---:|---:|---|---:|
| bf16 | short | 36 | 217 | 27 | 0.0844 | — | 41 |
| bf16 | medium | 147 | 864 | 35 | 0.0764 | — | 41 |
| bf16 | long | 316 | 1849 | 64 | 0.0757 | — | 41 |
| cp4qad+h8+T8 | short | 40 | 128 | 26 | 0.0491 | ▼41.9%🟢 [-42.9, -40.8] | 30 |
| cp4qad+h8+T8 | medium | 150 | 462 | 35 | 0.0414 | ▼45.8%🟢 [-46.1, -45.4] | 29 |
| cp4qad+h8+T8 | long | 315 | 964 | 63 | 0.0409 | ▼46.0%🟢 [-46.1, -45.9] | 29 |
| cp4qad+h8+T8+fusedT | short | 42 | 109 | 27 | 0.0407 | ▼51.9%🟢 [-53.5, -50.2] | 28 |
| cp4qad+h8+T8+fusedT | medium | 152 | 383 | 36 | 0.0344 | ▼55.0%🟢 [-55.2, -54.7] | 28 |
| cp4qad+h8+T8+fusedT | long | 295 | 753 | 60 | 0.0344 | ▼54.5%🟢 [-54.5, -54.4] | 28 |
| cp4qad+h8+T8+koptT | short | 38 | 88 | 25 | 0.0378 | ▼55.3%🟢 [-55.7, -54.8] | 26 |
| cp4qad+h8+T8+koptT | medium | 147 | 326 | 35 | 0.0306 | ▼59.9%🟢 [-60.0, -59.9] | 26 |
| cp4qad+h8+T8+koptT | long | 310 | 699 | 64 | 0.0307 | ▼59.4%🟢 [-59.5, -59.3] | 26 |
