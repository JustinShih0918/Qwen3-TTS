# Qwen3-TTS 推論優化（`cp-opt` 分支）

> 平行程式期末專題：Qwen3-TTS-12Hz-0.6B-CustomVoice 的推論加速（RTX 5070 Ti，batch 1 為主）。本分支只放**我們的優化**，基準是團隊的 BF16 fast path（`docker-dev-env` @ `100ee98`：自寫 decode 迴圈、static KV cache、CUDA Graph、Triton 融合 kernel）；原 Qwen3-TTS README 見 [`docker-dev-env` 分支](https://github.com/JustinShih0918/Qwen3-TTS/tree/docker-dev-env)。
> 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢 = 95% CI 不含 0 且 |變化| ≥ 1%，≈ = 量不出差異。跨 session 約有 2% 漂移，小於約 2% 的差異不視為顯著。

**接手請先讀 [`docs/dev-log/HANDOFF.md`](docs/dev-log/HANDOFF.md)**（怎麼跑、開關、推薦配置、已知限制、下一步）；所有實驗紀錄在 [`docs/dev-log/`](docs/dev-log/README.md)。

**做期末報告請讀 [`docs/REPORT_zh-TW.md`](docs/REPORT_zh-TW.md)**：每項優化的原理與效益、量測與品質評估方法、從原生 HF `generate()` 到最終版本的完整數字（RTX 4090：生成 68.6 → 2.2 ms/frame，RTF 0.861 → 0.0285，約 30×）。

## 我們的貢獻（2026-12-13／14）

### 瓶頸分析：latency-bound，不是頻寬

在團隊的 BF16 fast path 上，每個 frame（80 ms 音訊）要跑 Talker 一步加上 Code Predictor（CP）15 步。我們先量化權重、再用 Nsight 拆解，關鍵發現是：

- **一個 frame 約 1128 個 kernel，其中 CP 約 810 個**，大多是 µs 級的小 GEMV、attention、sampling，依序串接。
- **不是權重重讀**：冷／暖 cache 對照下 CP 每次呼叫都約 2.0 ms；L2 persisting window 反而讓 DRAM 流量 ▲186%、CP 變慢 3%。
- **頻寬已經閒置**：每 frame 流量下限約 0.80 ms（600 MB @ 768 GB/s），實測 2.94 ms；小 kernel 的 occupancy 只有 8–27%。差距是 kernel 之間的 latency。

所以量化之後「再少讀幾個 bit」（W3／W2、NF4）幾乎不會變快；**之後的工作都以減少依序執行的 kernel 與等待為目標**。

### 做了什麼

| 工作 | 內容 | 位置 |
|---|---|---|
| 量化 | CP W4 g64 + heads W8 + Talker W8；**QAD**（以 BF16 為 teacher 的 KL 蒸餾）把 CP TV 從 0.265 降到 0.158，格式與速度不變 | `benchmarks/quant_lab/` |
| fused + kopt kernels | NVRTC 融合 CP／Talker（1128 → 約 700 kernels）；kopt P1–P6：128-bit GEMV、**PDL**（▼7.5%，最大單項）、CUDA sampler、step 0 融合、Tensor Core W4 GEMV（kernels 降到 586／frame） | `benchmarks/cp_reuse_lab/`、`benchmarks/kopt_lab/` |
| streaming Code2Wav | exact stateful streaming ＋ CUDA Graph（與整句解碼的差異在 BF16 噪音底，SNR 33.5 dB），首包 1 frame、side stream 優先權 | `benchmarks/arch_lab/` |
| prefill | prefill CUDA Graph（bucket 16）＋ prompt cache，bit-identical | `benchmarks/prefill_lab/` |
| batch ≤ 8 | batch GEMV／attention kernels ＋ continuous batching engine；B = 1 與 kopt 逐 bit 相同 | `benchmarks/batch_lab/` |
| 速度選項 | Talker W4（Tensor Core）＋ CP 只跑前 12 個 pass、其餘 codebook 用 tail heads 補 | `benchmarks/speed_lab/` |
| 方法與正確性 | 統一 benchmark harness（每 round 新 process、配對 CI）；正確性審查修掉一個 graph 重建後的懸空指標（F1），sanitizer 全部 0 errors | `benchmarks/repro/`、`benchmarks/review_lab/` |

### 主要數字（全部實測，RTX 5070 Ti）

| 配置 | ms/frame ↓ | 相對 BF16 ↑ | 品質（96 句 × 3 seed，對同 seed BF16） |
|---|---:|---:|---|
| BF16（團隊 fast path） | 6.57 | 1.00× | 參考 |
| 量化：CP W4 g64 QAD + CP heads W8 + Talker W8 | 3.26 | 2.02× | ≈ |
| **+ kopt kernels：預設推薦** | **2.38** | **2.77×** | **≈** |
| + Talker W4 + CP tail heads（速度選項） | 1.81 | 3.57× | ≈ |

| 延遲／吞吐 | 前 ↓／↑ | 後 | 變化 |
|---|---:|---:|---|
| 首包 TTFA ↓（首包 1 frame，GPU 時間軸，medium） | 28.8 ms | **7.4 ms** | ▼74%（streaming 11.1 ms，再加 prefill graph） |
| RTF ↓（medium，含 Code2Wav） | 0.0878 | **0.0340** | ▼61% |
| 多請求吞吐 ↑（Bmax 8，生成部分） | 425 frames/s（B = 1） | **1581 frames/s** | 126× realtime |

**與 HF 原版的對照**（同一台 5070 Ti，e2e RTF ↓，medium）：HF 原版 1.39 → team fast path 0.086 → **預設推薦 0.033（約 42×）** → 速度選項 0.027（約 52×）。各項優化的消融、bottleneck 轉移與 roofline 見 [`docs/dev-log/15-ablation-5070ti.md`](docs/dev-log/15-ablation-5070ti.md)、[`docs/dev-log/14-bottleneck-roofline.md`](docs/dev-log/14-bottleneck-roofline.md)。

1 frame = 80 ms 音訊；ms/frame 是固定 50／200 frames 的 marginal decode 時間（統一 harness `benchmarks/repro/`）。品質用 Whisper-large-v3-turbo（WER／CER）與 WavLM-sv（SIM）評分、Holm 校正；另以 teacher-forced TV 比對每個 codebook 的分布。所有新功能**預設關閉**，不設開關時行為與團隊版本相同。

### 建議的下一步

1. **Code2Wav 本體**：整句約 47 ms，在 kopt 之後已占 e2e 約 12%（短句 21%），是最大的未優化區塊；方向是融合 SnakeBeta＋conv、減少 graph node。
2. **batch engine 接 Code2Wav**：engine 目前只輸出 codes；模擬顯示所有列每 4 步對齊一次 Code2Wav，Bmax 8 可從 1055 提升到 1310 frames/s。
3. **prefill W8 dequant-GEMM**：prefill graph 後剩 2.35 ms，接近讀一遍 BF16 權重的下限；直接讀 W8 預估再省 0.5–1 ms。
4. **Talker W4 與 tail heads 蒸餾**：速度選項目前直接套用原本的 head（tail TV 0.45–0.53）；用 QAD 同一套流程蒸餾，速度不變、誤差下降，再補 UTMOS／聽測後可升為推薦。

已證實沒用、不要重做的方向（L2 駐留、persistent megakernel、CP speculative、NF4、split-K、early exit 等）見 [`docs/dev-log/10-negative-results.md`](docs/dev-log/10-negative-results.md)。

## 快速開始

```bash
# 環境：Docker（GPU）。從 repo 根目錄建 benchmark image 與 HF cache volume（第一次會下載模型）
docker compose -f docker/compose.benchmark.yaml run --rm --build bench
# QAD 權重不在 git：可從 Google Drive 下載（https://drive.google.com/drive/folders/1dpnexl7-g6VRy8L2n5Jh8SkdYbrGaHxz?usp=sharing），放在 repo 上一層的 quant_lab/results/，或跑 benchmarks/quant_lab/qad_repro.sh（約 40 分鐘）

(cd benchmarks/kopt_lab && ./run.sh python kopt_test.py all)                     # 正確性
benchmarks/repro/run_all.sh --only cp4qad+h8+T8,cp4qad+h8+T8+koptT --rounds 3 \
  --out benchmarks/repro/results/run_mine                                         # 速度（含 BF16 基準）
./benchmarks/speed_lab/run_speed.sh quality kopt,kopt+T4tc_qg+K12h                # 品質（96 句 × 3 seed）
```

開關總表見 [`HANDOFF.md`](docs/dev-log/HANDOFF.md) §3，完整指令見 [`docs/dev-log/reproduce.md`](docs/dev-log/reproduce.md)。

## 程式在哪裡

| 目錄 | 內容 | 開關 |
|---|---|---|
| `benchmarks/quant_lab/` | 量化（GPTQ → QAD）、packed GEMV shim、品質評分 | `real.install` |
| `benchmarks/cp_reuse_lab/`、`benchmarks/kopt_lab/` | fused CP／Talker、kopt P1–P6 | `FUSED_*`、`KOPT_*` |
| `benchmarks/arch_lab/`、`benchmarks/prefill_lab/` | streaming Code2Wav、prefill graph（TTFA） | `StreamingRunner`、`prefill_graph.install` |
| `benchmarks/batch_lab/` | batch ≤ 8 kernels 與 engine | `bserve.install`、`BS_*` |
| `benchmarks/speed_lab/` | 速度旋鈕（Talker W4、CP tail heads） | `KOPT_TTC`、`SPEED_*` |
| `benchmarks/repro/`、`benchmarks/review_lab/`、`tests/review/` | 統一 benchmark harness、正確性審查 | — |
