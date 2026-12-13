# Qwen3-TTS 優化（`cp-opt` 分支）

> 平行程式期末專題：針對 Qwen3-TTS-12Hz-0.6B-CustomVoice 的推論，降低 memory I/O 與延遲。
> 本分支（`cp-opt`）是 **Code Predictor（CP）與量化相關優化的總分支**，基準為 `docker-dev-env` @ `100ee98`；每一組優化是分支上的一個版本（commit 前綴 `quant:`、`docs:` 等）。
> 圖例：**↓** = 越低越好、**↑** = 越高越好；▼/▲ = 相對基準列的降/升；🟢 = 變好、🔴 = 變差。
> 原 Qwen3-TTS README 見 [`docker-dev-env` 分支](https://github.com/JustinShih0918/Qwen3-TTS/tree/docker-dev-env)。

細節入口：
- 量化實驗室（程式、重現、交接）：[`benchmarks/quant_lab/README.md`](benchmarks/quant_lab/README.md)
- 完整優化日誌（所有表格與出處）：[`benchmarks/QUANT_OPTLOG_zh-TW.md`](benchmarks/QUANT_OPTLOG_zh-TW.md)
- CP 瓶頸分析：[`benchmarks/quant_lab/docs/CP_BOTTLENECK_PROFILING_zh-TW.md`](benchmarks/quant_lab/docs/CP_BOTTLENECK_PROFILING_zh-TW.md) · 權重分布分析：[`benchmarks/quant_lab/docs/WEIGHT_DISTRIBUTION_zh-TW.md`](benchmarks/quant_lab/docs/WEIGHT_DISTRIBUTION_zh-TW.md)
- CP + Talker fused decode kernels（`FUSED_*` 開關，預設關閉）：[`benchmarks/cp_reuse_lab/README.md`](benchmarks/cp_reuse_lab/README.md)
- **Benchmark 方法審查**（已知量測問題、對既有結論的影響）：[`benchmarks/BENCHMARK_METHODOLOGY_REVIEW_zh-TW.md`](benchmarks/BENCHMARK_METHODOLOGY_REVIEW_zh-TW.md) · 統一可重現 harness（一條指令重跑全部配置）：[`benchmarks/repro/README.md`](benchmarks/repro/README.md)

---

## 1. TL;DR

**推薦配置**：Code Predictor 的 5 層 stack 用 **INT4 g64 + QAD**，CP 15 個 heads 用 W8，CP 的 2-token prefill 改走 GEMV，Talker 28 層與 codec_head 用 W8。QAD 產生的權重與一般 INT4 clip-GPTQ **格式完全相同**，不需要新 kernel，也不增加成本。

| 配置（RTX 5070 Ti、batch 1、medium、7 trials 中位數） | ms/frame ↓ | 加速 ↑ | RTF ↓ | TTFA@4f ms ↓ | DRAM 讀取 MB/frame ↓ |
|---|---:|---:|---:|---:|---:|
| BF16 基準（`100ee98`） | 6.516 — | 1.00× — | 0.0858 — | 44 — | 3286 — |
| INT4 clip-GPTQ + Talker W8 | 3.288 ▼50%🟢 | 1.98× ▲98%🟢 | 0.0448 ▼48%🟢 | 32 ▼27%🟢 | 694 ▼79%🟢 |
| **CP QAD + Talker W8（推薦）** | **3.245 ▼50%🟢** | **2.01× ▲101%🟢** | **0.0459 ▼47%🟢** | **34 ▼23%🟢** | **694 ▼79%🟢** |
| CP QAD + Talker W4 QAD（可選） | 3.053 ▼53%🟢 | 2.13× ▲113%🟢 | 0.0423 ▼51%🟢 | 31 ▼30%🟢 | 554 ▼83%🟢 |

- **誤差（teacher-forced TV vs BF16，↓）**：CP INT4 clip-GPTQ **0.265 → QAD 0.158（▼40%🟢）**；Talker W4 0.075 → 0.060（▼20%🟢）。
- **品質**（96 句雙語 × 3 組 seed，Whisper-large-v3-turbo + WavLM-sv）：推薦配置的 WER/CER 與 HF/BF16 無可偵測差異，SIM 差異 ≤ ±0.005。
- 數字出處：乾淨的 `100ee98` 副本；DRAM 為 Nsight Compute graph 模式 12 frames 中位數。

---

## 2. 我們做了什麼

1. **獨立的量化實驗室**（`benchmarks/quant_lab/`）：不修改 repo 既有檔案，用 `F.linear` shim 把量化權重掛進 `100ee98`，涵蓋 RTN → clip → GPTQ → clip-GPTQ → GPTAQ → **QAD**，以及 SINQ、NVFP4（+ Four Over Six）、NF4 格點、keep-k（massive channel 保留 BF16）、FP8 KV 的評估。
2. **各元件敏感度**（teacher-forced TV）：CP stack W4 g64 clip-GPTQ 0.265；CP heads W8 0.014（無損）；Talker W8 0.014、W4 0.075；codec_head W8 0.007。
3. **QAD**（以 BF16 為 teacher 的 KL 蒸餾，STE + 可學 scale）套用在 CP 與 Talker：訓練數分鐘到約 10 分鐘，輸出格式不變。
4. **完整驗證**：batch-1 ms/frame、e2e（RTF/TTFA）、torch.profiler kernel 分佈、Nsight Compute DRAM、96 句 × 3 seed 品質、逐句異常（runaway / 亂碼）掃描。
5. **CP 瓶頸與權重分布分析**，指出後續優化方向（見下）。
6. **CP + Talker fused decode kernels**（`benchmarks/cp_reuse_lab/`，已進分支，`FUSED_CP` / `FUSED_TALKER` 預設關閉）：ms/frame 3.292 → 2.935（▼10.8%🟢），品質無退化，見第 6 節。

## 3. 觀察到的結果

| 發現 | 證據 |
|---|---|
| **QAD 在格式不變下降低約 40% 誤差**，速度與 clip-GPTQ 相同 | CP TV 0.265 → 0.158；ms/frame 3.245 vs 3.288 |
| **推薦配置已不是頻寬瓶頸**：DRAM 3286 → 694 MB/frame，只用實測可達頻寬（768 GB/s）約 27% | Nsight graph 模式 |
| **CP 的瓶頸是小 kernel 串接，不是權重重讀**：W4 stack 42 MiB 放得進 48 MiB L2，冷 vs 暖 CP graph 2.018 vs 1.995 ms（▼1%）；L2 evict hint ±2%；persisting window 讓 CP DRAM 84 → 240 MB（▲186%🔴） | [`benchmarks/cp_reuse_lab/`](benchmarks/cp_reuse_lab/README.md) → CP 瓶頸分析 |
| 每 frame 約 1128 個 kernel；packed GEMV 約 54%、attention 約 25%、norm/RoPE/SiLU 等小 kernel 約 13% | torch.profiler |
| **BF16 本身也有罕見 runaway**（一句 38.7 s、WER 1715%）；推薦配置 576 clips 中有 2 句異常，與 BF16 同量級，無法區分發生率 | 品質報告 §9.4 |
| **Talker W4 的中文亂碼**：非 QAD 在 seed C 有 1 句（CER 130%）；QAD 後 288 句中 0 句。樣本太少，**不能說已消除**，故列為可選 | 品質報告 |
| **權重分布**：2:4 稀疏、低秩、heads/embeddings 共享基底皆不可行；所有 down_proj 輸入有 massive channel；NF4 weight-only 誤差比 INT4 低約 8–15% | 權重分布分析 |
| **NF4 + QAD 的 TV 最佳**（CP 0.132、Talker 0.057），但沒有 LUT GEMV，**速度未量** | 前沿方法評估 |
| SINQ、NVFP4、keep-k、FP8 KV 增益小或沒有 kernel，未採用 | 優化日誌 §8、§11 |

## 4. 如何重現

環境：Docker image `qwen3-tts-bench-bench`、checkpoint `85e237c12c027371202489a0ec509ded67b5e4b5`；乾淨基準用 `git archive origin/docker-dev-env` 的副本（`REPO_HOST`）。

```bash
cd benchmarks/quant_lab
./run.sh python real_bench.py bf16 cp4+h8+T8 cp4qad+h8+T8 cp4+h8+T4g64 cp4qad+h8+T4qad   # ms/frame
./run.sh python e2e_lab.py   bf16 cp4qad+h8+T8                                           # RTF / TTFA
./qad_repro.sh                                                                           # 重生 QAD 權重(約 40 分鐘,不入版控)
```

完整指令（sweep、品質評分、profiling、報告重建）與 GPU 鎖（`gpulock.sh`，共用 GPU 時避免計時互相干擾）見 [`benchmarks/quant_lab/README.md`](benchmarks/quant_lab/README.md) §4。

## 5. 交接說明

- **進度與決策**：[`benchmarks/quant_lab/STATUS.md`](benchmarks/quant_lab/STATUS.md)（簡短）、[`benchmarks/QUANT_OPTLOG_zh-TW.md`](benchmarks/QUANT_OPTLOG_zh-TW.md)（完整，含決策表與負面結果）。
- **檔案地圖**：見 `benchmarks/quant_lab/README.md` §5。
- **已知限制 / 未驗證**：單一 GPU（RTX 5070 Ti）；品質樣本有限（3 seed × 192 clips），未做 UTMOS 與人耳聽測；Talker W4 + QAD 未升為推薦；NF4/NVFP4 速度未量；QAD 權重未入版控；早期 e2e 的 RTF/TTFA 數字與乾淨副本重測不一致，以本表為準。
- 分支慣例：優化以 `cp-opt` 上的 commit 版本累積（`quant:`、`fused:`、`docs:` 前綴），不另開獨立分支。

## 6. 接續研究方向

1. **CP + Talker kernel fusion**（最大的剩餘空間）：瓶頸是每 frame 約 1128 個小 kernel。CP fused 原型已驗證 ms/frame 3.32 → 3.04（▼8.4%🟢）、kernels/frame 1128 → 820、品質無差異、memcheck/racecheck/synccheck 0 錯誤；**最新結果：CP + Talker fused 3.292 → 2.935 ms/frame（▼10.8%🟢），品質無退化**。**已進分支**：[`benchmarks/cp_reuse_lab/`](benchmarks/cp_reuse_lab/README.md)，以 `FUSED_CP=1 FUSED_TALKER=1` 開啟（預設關閉）。下一步是 GEMV 調校、PDL（programmatic dependent launch）與剩餘小 kernel 改寫成 CUDA。
2. **NF4 LUT GEMV（batch 1）**：NF4 + QAD 的 TV 最低，需實測速度後決定是否取代 INT4。
3. **Talker W4 + QAD 的更多樣本驗證**（更多 seed、UTMOS、聽測）；若持續 0 亂碼，可升為推薦並再省約 0.2 ms/frame。
4. 其他：CP 專用 decode attention（KV ≤ 17 token）、K=1024 GEMV 的 split-K / 多 row 調校（預估收益，未實測）。
