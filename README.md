# Qwen3-TTS 推論優化（`cp-opt` 分支）

> 平行程式期末專題：Qwen3-TTS-12Hz-0.6B-CustomVoice 的推論加速（RTX 5070 Ti，batch 1 為主）。本分支只放**我們的優化**，基準是團隊的 BF16 fast path（`docker-dev-env` @ `100ee98`）；原 Qwen3-TTS README 見 [`docker-dev-env` 分支](https://github.com/JustinShih0918/Qwen3-TTS/tree/docker-dev-env)。
> 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢 = 95% CI 不含 0 且 |變化| ≥ 1%，≈ = 量不出差異。跨 session 約有 2% 漂移，小於約 2% 的差異不視為顯著。

**接手請先讀 [`docs/dev-log/HANDOFF.md`](docs/dev-log/HANDOFF.md)**（怎麼跑、開關、推薦配置、已知限制、下一步）；所有實驗紀錄在 [`docs/dev-log/`](docs/dev-log/README.md)。

## 結果（全部實測，RTX 5070 Ti）

| 配置 | ms/frame ↓ | 相對 BF16 ↑ | 品質（96 句 × 3 seed，對同 seed BF16） |
|---|---:|---:|---|
| BF16（團隊 fast path） | 6.57 | 1.00× | 參考 |
| 量化：CP W4 g64 QAD + CP heads W8 + Talker W8 | 3.26 | 2.02× | ≈ |
| **+ kopt kernels（PDL、Tensor Core W4 GEMV、CUDA sampler…）：預設推薦** | **2.38** | **2.77×** | **≈** |
| + Talker W4 + CP tail heads（速度選項） | 1.81 | 3.57× | ≈ |

| 延遲／吞吐 | 結果 |
|---|---|
| 首包 TTFA（首包 1 frame，GPU 時間軸，medium） | 28.8 → **7.4 ms**（streaming Code2Wav 11.1 ms，再加 prefill CUDA Graph） |
| 多請求（batch ≤ 8 continuous batching，生成部分） | Bmax 8 飽和 **1581 frames/s（126× realtime）**，B = 1 與 kopt 逐 bit 相同 |
| RTF（medium，含 Code2Wav） | 0.0878 → **0.0340**（▼61%） |

1 frame = 80 ms 音訊；ms/frame 是固定 50／200 frames 的 marginal decode 時間（統一 harness `benchmarks/repro/`）。所有新功能**預設關閉**，不設開關時行為與團隊版本相同。

## 程式在哪裡

| 目錄 | 內容 | 開關 |
|---|---|---|
| `benchmarks/quant_lab/` | 量化（GPTQ → QAD）、packed GEMV shim、品質評分 | `real.install` |
| `benchmarks/cp_reuse_lab/`、`benchmarks/kopt_lab/` | fused CP／Talker、kopt P1–P6 | `FUSED_*`、`KOPT_*` |
| `benchmarks/arch_lab/`、`benchmarks/prefill_lab/` | streaming Code2Wav、prefill graph（TTFA） | `StreamingRunner`、`prefill_graph.install` |
| `benchmarks/batch_lab/` | batch ≤ 8 kernels 與 engine | `bserve.install`、`BS_*` |
| `benchmarks/speed_lab/` | 速度旋鈕（Talker W4、CP tail heads） | `KOPT_TTC`、`SPEED_*` |
| `benchmarks/repro/`、`benchmarks/review_lab/`、`tests/review/` | 統一 benchmark harness、正確性審查 | — |

## 快速開始

```bash
# 需要 Docker（GPU）、image qwen3-tts-bench-bench、HF cache volume；QAD 權重見 HANDOFF §2
(cd benchmarks/kopt_lab && ./run.sh python kopt_test.py all)                     # 正確性
benchmarks/repro/run_all.sh --only cp4qad+h8+T8,cp4qad+h8+T8+koptT --rounds 3 \
  --out benchmarks/repro/results/run_mine                                         # 速度（含 BF16 基準）
./benchmarks/speed_lab/run_speed.sh quality kopt,kopt+T4tc_qg+K12h                # 品質（96 句 × 3 seed）
```

完整指令見 [`docs/dev-log/reproduce.md`](docs/dev-log/reproduce.md)。
