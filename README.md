# Qwen3-TTS 優化（`cp-opt` 分支）

> 平行程式期末專題：針對 Qwen3-TTS-12Hz-0.6B-CustomVoice 的推論，降低 memory I/O 與延遲。
> 本分支（`cp-opt`）是 **Code Predictor（CP）與量化相關優化的總分支**，基準為 `docker-dev-env` @ `100ee98`；每一組優化是分支上的一個版本（commit 前綴 `quant:`、`docs:` 等）。
> 圖例：**↓** = 越低越好、**↑** = 越高越好；▼/▲ = 相對基準列的降/升；🟢 = 變好、🔴 = 變差。
> 原 Qwen3-TTS README 見 [`docker-dev-env` 分支](https://github.com/JustinShih0918/Qwen3-TTS/tree/docker-dev-env)。

細節入口：
- 量化實驗室（程式、重現、交接）：[`benchmarks/quant_lab/README.md`](benchmarks/quant_lab/README.md)
- 完整優化日誌（所有表格與出處）：[`benchmarks/QUANT_OPTLOG_zh-TW.md`](benchmarks/QUANT_OPTLOG_zh-TW.md)
- CP 瓶頸分析：[`benchmarks/quant_lab/docs/CP_BOTTLENECK_PROFILING_zh-TW.md`](benchmarks/quant_lab/docs/CP_BOTTLENECK_PROFILING_zh-TW.md) · 權重分布分析：[`benchmarks/quant_lab/docs/WEIGHT_DISTRIBUTION_zh-TW.md`](benchmarks/quant_lab/docs/WEIGHT_DISTRIBUTION_zh-TW.md)
- **開發與實驗紀錄（按工作線分檔，含指標說明、正確性審查、streaming／TTFA、陷阱、重現、備份還原）**：[`docs/dev-log/README.md`](docs/dev-log/README.md)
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

### 指標與 benchmark 說明

**frame**：模型名稱的「12Hz」是 codec token 速率（`decode_upsample_rate = 1920`、輸出 24 kHz），**1 frame = 1920 samples = 80 ms 音訊（12.5 frames/s）**，由 16 個 codebook 組成：Talker 跑 1 步產生第 0 個，Code Predictor（CP）依序跑 15 個 pass 產生第 1–15 個，再由 Code2Wav 解成波形。生成成本幾乎與 frame 數成正比，所以主要指標用「每 frame 的時間」；即時合成的上限是每 frame 80 ms。

- **ms/frame ↓**（marginal）：(t(200 frames) − t(50 frames)) ÷ 150，扣掉 prefill 與每次呼叫的固定開銷；EOS 被封鎖以固定 frame 數，不含 Code2Wav。
- **RTF ↓**（real-time factor）：（Talker 生成 + Code2Wav 解碼）÷ 音訊秒數，自然 EOS，取 7 trials 中位數；RTF < 1 才能即時。
- **TTFA ↓**（time to first audio）有兩種，不可混用：`e2e_lab` 的 **TTFA@4f** 是生成前 4 frames 加解碼的 proxy（非串流 API）；`arch_lab` 的 **streaming TTFA** 是 GPU 時間軸上到首包音訊就緒，不含 tokenizer 與 API 層，需同時註明首包 frame 數。**last_audio ↓** 是串流下最後一段音訊就緒的時間。
- **TV ↓**（teacher-forced total variation）：同一條 token 軌跡餵給 BF16 與被測模型，比較每個位置的下一 token 分佈差（temperature 0.9、top-k 50）；0 = 相同、1 = 不重疊，是數值誤差而非實際聽感。noise floor（只換 kernel 的 BF16 差異）：CP 0.037、Talker 0.010，低於它視為等價。`dev6` 曾用來選 QAD 超參數，`test12`（4 位 speaker）從未參與決策，優先看後者。
- **WER ↓／CER ↓／SIM ↑**：Whisper-large-v3-turbo 轉寫後的錯誤率（英文 WER、中文 CER），以及 WavLM-sv 的 speaker cosine（centroid 用 `loto`，排除同一句話的所有參考 clip）；品質集為 48 項 × 2 seeds × 3 組 seed set，同 seed 配對比較。
- **peak memory ↓**：`torch.cuda.max_memory_allocated()`（GiB）。

**統計與標示規則**：重複單位是 round（每個 round 開新 process、順序隨機），不是 trial；差異用同 round 配對的 log ratio 與 95% CI。**跨 session 約有 2% 漂移**，所以小於 2% 的差異不視為顯著；🟢／🔴 只在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則標 ≈（量不出差異）。主要 benchmark：`benchmarks/quant_lab/`（`real_bench.py` 的 ms/frame、`e2e_lab.py` 的 RTF／TTFA proxy、品質評分）與 `benchmarks/kopt_lab/`、`benchmarks/cp_reuse_lab/`（kernel 正確性）；固定 frame 數 marginal timing 的 harness（`repro/`）、TV `dev6`／`test12` 與 streaming（`arch_lab/`）位於已刪除的研究分支，存於 `backup/*` 備份 bundle，還原方式見 [`docs/dev-log/branches-and-backups.md`](docs/dev-log/branches-and-backups.md)。完整定義與數據見 [`docs/dev-log/00-metrics.md`](docs/dev-log/00-metrics.md)。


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
