> 圖例：**↓** 越低越好、**↑** 越高越好；▼/▲ 為相對基準的變化；🟢/🔴 只在 95% CI 不含 0 且 |變化| ≥ 1.0% 時標示，否則 **≈**（量測不出差異）。

# Benchmark 結果（NVIDIA GeForce RTX 5070 Ti，torch 2.8.0+cu128，driver 610.88）

- 方法：每個 (round, config) 一個新 process；round 內 config 順序隨機（seed 記錄於 run_meta.json）；固定長度 50 / 200 frames（EOS 封鎖並檢查 frame 數），每 block 7 對 trials、warmup 3；文本 `medium`，batch 1，取樣開啟。
- **marginal ms/frame** = (t(F_long) − t(F_short)) / (F_long − F_short)，扣掉 prefill 與每次呼叫的固定成本，是穩態 decode 速度；**amortized** = t(F_long) / F_long，與舊 `real_bench.py` 定義相同（但舊數字的 frame 數並不固定）。
- 被測程式：repo rev `c574150c8bdf7b56c3ecca1917b921b235fbd1a5`、fingerprint `c0dc8c91e7d70ca8`；harness `c574150c8bdf7b56c3ecca1917b921b235fbd1a5`。

## 1　Decode 速度

| 配置 | marginal ms/frame ↓ | Δ vs bf16（95% CI） | 加速 ↑ | amortized ms/frame ↓ | 固定開銷 ms ↓ | rounds | round 間 CV ↓ | round 內 CV ↓ | SM MHz | 最高溫 °C | throttle |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 6.441 | — | 1.00× | 6.484 | 8.4 | 1 | —% | 0.09% | 2903 | 50 | 0% |
| cp4+h8+T8 | 3.296 | ▼48.8%（1 round，無 CI） | 1.95× | 3.338 | 8.8 | 1 | —% | 0.43% | 2902 | 46 | 0% |

## 2　End-to-end（自然 EOS；frames 各配置不同，RTF 已按音訊秒數正規化；TTFA 為 proxy，非串流 API）

| 配置 | 文本 | frames（自然 EOS） | talker ms ↓ | decoder ms ↓ | RTF ↓ | Δ RTF vs 基準 | TTFA proxy ms ↓ |
|---|---|---:|---:|---:|---:|---|---:|
| bf16 | short | 37 | 248 | 28 | 0.0930 | — | 49 |
| bf16 | medium | 144 | 946 | 47 | 0.0862 | — | 47 |
| bf16 | long | 316 | 2090 | 95 | 0.0865 | — | 49 |
| cp4+h8+T8 | short | 38 | 134 | 28 | 0.0522 | ▼43.8%（1 round，無 CI） | 35 |
| cp4+h8+T8 | medium | 153 | 522 | 47 | 0.0466 | ▼46.0%（1 round，無 CI） | 36 |
| cp4+h8+T8 | long | 304 | 1037 | 95 | 0.0466 | ▼46.1%（1 round，無 CI） | 35 |
