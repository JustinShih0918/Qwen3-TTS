# quant_lab — Qwen3-TTS-12Hz-0.6B 量化實驗與交接說明

> 分支 `cp-opt`（Code Predictor / 推論優化的總分支；量化是其中的 `quant:` 版本）· 基準 `origin/docker-dev-env` @ `100ee98` · GPU RTX 5070 Ti（16 GB）· 日期 2026-12-13 ~ 14
>
> 圖例：**↓** = 越低越好、**↑** = 越高越好（標在欄名）；▼/▲ = 相對基準列的降/升；🟢 = 變好、🔴 = 變差。
> 詳細報告：[`../QUANT_OPTLOG_zh-TW.md`](../QUANT_OPTLOG_zh-TW.md)（所有表格與出處）· 敏感度明細：[`RESULTS_zh-TW.md`](RESULTS_zh-TW.md) · 簡短交接：[`STATUS.md`](STATUS.md)

這個目錄是**獨立的量化實驗室**：程式全在 `benchmarks/quant_lab/`，不修改 repo 既有檔案，以 `F.linear` shim 把量化權重掛進 `100ee98`，所有對照都以它為基準。

---

## 1. TL;DR

**推薦配置**：Code Predictor（CP）5 層 stack 用 **INT4 g64 + QAD**，CP 15 個 heads 用 W8，CP 的 2-token prefill 改走 GEMV，Talker 28 層與 codec_head 用 W8。QAD 產生的權重與一般 INT4 clip-GPTQ **格式完全相同**（nibble + fp32 group scale），所以不需要新 kernel，也不增加成本。

| 配置（batch 1、medium） | ms/frame ↓ | 加速 ↑ | RTF ↓ | TTFA@4f ms ↓ | DRAM 讀取 MB/frame ↓ |
|---|---:|---:|---:|---:|---:|
| BF16 基準（`100ee98`） | 6.516 — | 1.00× — | 0.0858 — | 44 — | 3286 — |
| INT4 clip-GPTQ + Talker W8（前版推薦） | 3.288 ▼50%🟢 | 1.98× ▲98%🟢 | 0.0448 ▼48%🟢 | 32 ▼27%🟢 | 694 ▼79%🟢 |
| **CP QAD + Talker W8（推薦）** | **3.245 ▼50%🟢** | **2.01× ▲101%🟢** | **0.0459 ▼47%🟢** | **34 ▼23%🟢** | **694 ▼79%🟢** |
| CP QAD + Talker W4 QAD（可選，較激進） | 3.053 ▼53%🟢 | 2.13× ▲113%🟢 | 0.0423 ▼51%🟢 | 31 ▼30%🟢 | 554 ▼83%🟢 |

> 數字出處：乾淨的 `100ee98` 副本、7 trials 中位數（`results/real_bench_qad.json`、`results/e2e_lab_qad.json`）；DRAM 為 Nsight Compute graph 模式 12 frames 中位數（`results/ncu/summary_graph.json`，QAD 與非 QAD 流量相同）。

**誤差（teacher-forced TV vs BF16，↓）**：CP INT4 clip-GPTQ **0.265 → QAD 0.158（▼40%🟢）**；Talker W4 0.075 → 0.060（▼20%🟢）。

**品質**（96 句雙語 × 3 組 seed，Whisper-large-v3-turbo + WavLM-sv）：推薦配置的 WER/CER 與 HF/BF16 無可偵測差異（95% CI 含 0），SIM 差異 ≤ ±0.005。

---

## 2. 我們做了什麼

### 2.1 基準更正

所有數字的基準是 `origin/docker-dev-env` @ `100ee98`。先前本機工作樹上的 `perf/cp-precision-cache` 變更是 GPT Codex 的實驗半成品，**不是組員基準**；本目錄所有正式數字都在乾淨的 `100ee98` 副本重測（`REPO_HOST` 指向 `git archive origin/docker-dev-env` 的結果）。Codex 的 GEMV kernel 原始碼被 vendored 進來（`cp_gemv.cu`、`cp_load.cuh`，`VENDORED.sha256` 可核對），但 lab 不依賴 Codex 對其他檔案的修改。

### 2.2 方法時間線（研究文件的穩健主線 → 前沿主線）

| 階段 | 方法 | 結果（CP stack W4 g64，TV ↓） | 結論 |
|---|---|---:|---|
| 1 | absmax RTN | 0.417 | baseline，太粗 |
| 2 | clip（activation 加權的 scale 搜尋） | 0.366 ▼12%🟢 | 有幫助 |
| 3 | GPTQ | 0.304 ▼27%🟢 | 有幫助 |
| 4 | **clip + GPTQ** | **0.265 ▼36%🟢** | 前版推薦 |
| 5 | GPTAQ（asymmetric 項，α 縮放） | α=0.5：0.229 ▼45%🟢 | CP 小幅有益；α=1 會弄壞 Talker（TV≈1） |
| 6 | **QAD**（KL 蒸餾 BF16 teacher） | **0.158 ▼40%🟢（對 clip-GPTQ）** | **採用**，同格式 |
| — | SINQ（免校準 dual scale） | 0.391；+ clip-GPTQ 0.257 | 增益小，需 activation 端 column scale |
| — | NVFP4 + Four Over Six + GPTQ | 0.229 | 無 kernel，未採用 |
| — | NF4 格點 + GPTQ | 0.218；**+ QAD 0.132** | 最佳 TV，需 LUT GEMV（未實作） |
| — | keep-k（massive input channel 保留 BF16） | k=8：0.253 | 小幅改善，未採用 |
| — | FP8 KV（Talker） | TV +0.02 | ≤200 token context 省不到 2%，未採用 |

其他決定：CP heads 用 W8（TV 0.014，無損；W4 heads TV 0.05）；CP prefill 改走 GEMV（避免每 frame 讀 150 MiB BF16 stack）；**Talker 用 W8 為推薦，W4 為可選**（見 3.2）。

### 2.3 各元件敏感度（fake-quant，TV ↓；完整表見 `RESULTS_zh-TW.md`）

| 元件 | W8 | W4 g64（clip-GPTQ） | W4 + QAD | 備註 |
|---|---:|---:|---:|---|
| CP stack（5 層） | 0.055 | 0.265 | **0.158** | 15× 重複讀取，佔每 frame 權重 I/O 大宗 |
| CP 15 個 heads | **0.014** | 0.050 | — | W8 無損 |
| Talker 28 層 | **0.014** | 0.075 | 0.060 | CP 下游：0.185 → 0.151（QAD） |
| codec_head | 0.007 | — | — | W8 |

---

## 3. 我們觀察到的結果

### 3.1 QAD 不增加成本卻降低約 40% 誤差
QAD 只改變「哪些整數 code 與 scale」，不改變格式，所以 ms/frame 與 clip-GPTQ 相同（3.245 vs 3.288，差 <1.5%，在量測雜訊內）。訓練很便宜：CP 數分鐘以內（3000 步）、Talker 約 10 分鐘（2500 步）（13.5 GiB 峰值）。要點：lr 3e-5 最佳（1e-4 變差甚至發散、1e-5 欠擬合）；從 GPTQ 解初始化優於從原權重；需要足夠 on-policy 資料（CP 約 3 萬 frame、Talker 400 句）以免過擬合。訓練句與評測句不重疊（`qad_data.py` 模板組合 vs `labbase_eval.py`）。

### 3.2 Talker W4 的中文亂碼與 QAD
非 QAD 的 Talker W4 g64 在 seed C 有 1 句中文亂碼（CER 130%）。**CP QAD + Talker W4 QAD 在 3 組 seed 的 288 句中文中 0 句亂碼**。但 1/288 對 0/288 的樣本太少，不能說「已消除」；所以 Talker W4 + QAD 只列為「可選」，要更多 seed / UTMOS / 聽測才升為推薦。

### 3.3 BF16 本身也有 runaway
repo 的 BF16 `fast` 在取樣下偶爾失控（seed A 一句 38.7 s、WER 1715%；seed B 一句 14.5 s）。推薦配置在 576 clips 中也有 2 句異常（一句多 4 s 的停頓、一句 39.9 s runaway）。**每組 1–2 句，無法區分發生率差異**，評估量化品質時請把 BF16 當作同樣會有 runaway 的對照，不要把單一異常句直接歸咎於量化。

### 3.4 推薦配置不再是頻寬瓶頸
Nsight：DRAM 讀取 3286 → 694 MB/frame（▼79%🟢），只用實測可達頻寬（D2D 768 GB/s）的約 27%。torch.profiler（每 frame）：packed GEMV 約 54%、attention 約 25%、norm / RoPE / SiLU 等小 kernel 約 13%、sampling 約 4%；kernels/frame 約 1128。

### 3.5 CP 的瓶頸是小 kernel 串接，不是權重重讀（`docs/CP_BOTTLENECK_PROFILING_zh-TW.md`）
| 項目 | 結果 |
|---|---|
| 真實 CP graph：冷（先串流 450 MB）vs 暖 | 2.018 vs 1.995 ms（▼1%），DRAM 讀取皆約 235 MB、L2 hit 73% |
| W4 stack vs L2 | 42.2 MiB vs 48 MiB，15 次重讀已被 L2 自然吸收 |
| `evict_first/last` hint | ±2%，無收益 |
| `cudaAccessPolicyWindow` persisting 30 MiB | CP ms ▲3%🔴；CP DRAM 84 → 240 MB ▲186%🔴（反效果） |
| 每 frame 的 CP kernel | 約 448 次 packed GEMV，平均 3.6 µs；GPU kernel 合計 2.98 ms vs wall 3.25 ms（間隙約 8%） |

→ **L2 駐留 / persisting 不值得做**；成本來自單 kernel 1–4 MB 工作量被 ramp/tail 吃掉的固定成本，應該用 kernel fusion 減少 kernel 數。

### 3.6 權重分布（`docs/WEIGHT_DISTRIBUTION_zh-TW.md`）
- **不可行**：2:4 稀疏（相對誤差 0.35–0.37 ≈ INT3 的 1.7×）、低秩（rank-64 只保留 20–50% 能量）、15 heads / codec embeddings 共享基底（兩兩 cos ≈ 0.02）。
- **massive channel**：所有 down_proj 的輸入都有極端 channel（kurtosis 3e4–1e5；CP L2 down 的 ch 2016 rms 為中位數 17 萬倍；Talker 28 層中 13 層前 10 channel 佔 ≥ 86% 誤差權重）。keep-k 實測有益但小（GPTQ 已補償大部分）。
- **NF4 有潛力**：weight-only 誤差比 INT4 clip 低約 8–15%，TV 上 NF4 + QAD 最好（CP 0.132、Talker 0.057）——但需要 LUT GEMV。

### 3.7 CP fused kernel 原型（另一條 thread；程式碼不在本版，數字引用其驗證結果）
針對 3.5 的發現，把 norm / SiLU 併入 GEMV prologue、q/k norm + RoPE + KV append + attention 併成單 kernel：

| 項目 | 未融合 | 融合 |
|---|---:|---:|
| kernels / frame ↓ | 1128 | 820 ▼27%🟢 |
| ms/frame ↓（e2e，推薦配置） | 3.32 | 3.04 ▼8.4%🟢 |

正確性：逐層輸出 cosine ≥ 0.9999；96 句品質與未融合無差異；`compute-sanitizer` memcheck / racecheck / synccheck 0 錯誤。（2026-12-14 review 更正）這裡原本把兩件事混為一談：stress 測試在小輸入 scale 的離群值（cosine 最低約 0.984）與「未融合路徑加 1 ulp 輸入雜訊」的底噪同量級，可歸為 bf16 敏感度；但早先 `test_fused.py` 的「全面不吻合」是 cosine ≈ 0，比底噪低兩個數量級，**不能**用 bf16 敏感度解釋，根因仍未確認。Review 找到一個會造成同類症狀的潛在 bug（CP attention 的 seqlen 指標在 graph state 重建後懸空）並已修正，詳見 [`../../docs/REVIEW_CP_OPT_CORRECTNESS_zh-TW.md`](../../docs/REVIEW_CP_OPT_CORRECTNESS_zh-TW.md)。

---

## 4. 如何重現

**環境**：Docker image `qwen3-tts-bench-bench`（PyTorch 2.8.0+cu128、Nsight Compute 2025.1.1）、volume `qwen3-tts-bench_hf-cache`、checkpoint `85e237c12c027371202489a0ec509ded67b5e4b5`（Qwen3-TTS-12Hz-0.6B-CustomVoice）；品質評分用 `openai/whisper-large-v3-turbo`（`41f01f3f…`）與 `microsoft/wavlm-base-plus-sv`（`feb593a6…`），需 `--offline` 並傳 snapshot 路徑、`--asr-batch-size 1`。`run.sh` 內的 `D:/Projects/...` 路徑是作者機器的 mount，換機器請改。

```bash
cd benchmarks/quant_lab
# 乾淨 repo 副本(official 數字用):git archive origin/docker-dev-env | tar -x -C <dir>;REPO_HOST=<dir>
./run.sh python sweep2.py                  # RTN / clip / GPTQ 敏感度(TV)
./run.sh python sweep5.py ; ./run.sh python sweep6.py   # SINQ / NVFP4 / NF4 / keep-k
./qad_repro.sh                             # QAD(CP、Talker、NF4 變體),約 40 分鐘,產生 results/*_qstore.pt(不 commit)
./run.sh python real_bench.py bf16 cp4+h8+T8 cp4qad+h8+T8 cp4+h8+T4g64 cp4qad+h8+T4qad   # ms/frame
./run.sh python e2e_lab.py <同上配置>      # RTF / TTFA(自然 EOS,7 trials)
./run.sh python prof_lab.py <同上配置>     # torch.profiler kernel 分佈
SEEDSET=A ./run.sh python qual_gen.py results/quality_a cp4qad+h8+T8 cp4qad+h8+T4qad   # 另跑 B、C
./run.sh python eval_score.py score ...    # Whisper + WavLM(參數見 OPTLOG §12 與 qad_quality_runs.sh)
python anomalies.py                        # 逐句異常(runaway / 亂碼)掃描
python build_optlog.py                     # 由 results/ 重建優化日誌表格
```

**共用 GPU 的鎖**：多個實驗共用同一張卡時，用 `./gpulock.sh <command…>`（`mkdir D:/Projects/PP/final/.gpu_lock` 的原子鎖，`owner` 檔記錄持有者，3 小時視為過期）；**計時實驗請不要與其他 GPU 工作同時跑**。`qad_runs*.sh`、`qad_eval_runs.sh`、`qad_final_runs.sh`、`qad_quality_runs.sh` 是這次實際使用的佇列腳本，可當作命令範例。

---

## 5. 交接說明

### 5.1 檔案地圖
| 檔案 | 角色 |
|---|---|
| `run.sh`、`gpulock.sh` | 在團隊 image 內執行（`REPO_HOST` 選 repo 副本；`QAD_*`/`E2E_*`/`PROF_*` 環境變數會傳入容器）、GPU 鎖 |
| `gptq_core.py`、`gptaq.py`、`frontier.py` | 量化器：RTN / clip / GPTQ / GPTAQ；SINQ、NVFP4（+4/6）、NF4、keep-k |
| `gemv.py`、`cp_gemv.cu`、`cp_load.cuh` | batch-1 packed GEMV（NVRTC；W8 per-row、W4 grouped），vendored 自 Codex，sha256 在 `VENDORED.sha256` |
| `real.py`、`configs.py`、`best_config.py` | `F.linear` shim 與配置表（`cp4qad+h8+T8` 等會從 `results/*_qstore.pt` 載入 QAD codes） |
| `qlab.py`、`labbase.py`、`labbase_eval.py`、`teacher_metrics.py` | teacher-forced TV 測試台、模型載入、評測句與 seed、指標 |
| `sweep1..6.py`、`kvq.py` | 敏感度與前沿方法掃描、FP8 KV |
| `qad_cp.py`、`qad_talker.py`、`qad_data.py`、`qad_repro.sh` | QAD；`QAD_GRID=int4|nf4`；訓練句子生成 |
| `real_bench.py`、`e2e_lab.py`、`prof_lab.py`、`profile_ncu.py` | ms/frame、e2e、profiler、Nsight 的目標程式 |
| `qual_gen.py`、`eval_score.py`、`anomalies.py` | 品質 WAV 產生、評分（團隊 pipeline 的拷貝，WavLM batch 改 2）、異常句 |
| `build_report.py`、`build_optlog.py` | 由 `results/` 重建 markdown 表格 |
| `results/` | 小型 JSON、評分報告、逐句 transcript（WAV、Nsight node CSV、`*_qstore.pt` 不入版控） |
| `docs/` | CP 瓶頸分析、權重分布分析 |

### 5.2 已知限制與未驗證項目
- **單一 GPU / 單一機器**（RTX 5070 Ti）；計時為 7 trials 中位數。歷史 4090 的數字不可直接比較。
- **品質樣本有限**：3 組 seed × 192 clips；runaway 與亂碼是罕見事件，各配置差異無法統計區分。**未做 UTMOS**（需下載 torch.hub 程式碼）、**沒有人耳聽測**。
- **Talker W4 + QAD 未升為推薦**（見 3.2）。
- **NF4 / NVFP4 的速度完全未量**（沒有 LUT / FP4 解碼 GEMV）；相關 TV 只代表品質潛力。
- QAD 的 TV 仍遠高於 W8（CP 0.158 vs 0.055；Talker 0.060 vs 0.015），在更嚴格的指標下（例如長文本、其他語者）是否仍無差異未驗證。
- e2e 的 RTF / TTFA 早期版本在 Codex 工作樹上量到的數字（RTF 0.100、TTFA ≈ 213 ms）與乾淨副本重測不一致（原因未查明），**以本版為準**；ms/frame 兩次一致。
- QAD 權重未入版控（約 1 GB），需用 `qad_repro.sh` 重生；訓練與資料取樣有固定 seed，但不同 GPU/driver 的位元級結果可能略異。
- 峰值顯存（約 6–7 GiB）包含校準 Gram 與保留的 BF16 權重，本方案**沒有降低顯存容量**。

---

## 6. 接續研究方向

1. **CP / Talker kernel fusion**（最大的剩餘空間）：見 3.7，CP 原型已驗證（ms/frame ▼8.4%🟢），正在擴展到 Talker，並把剩餘的小 kernel 改寫成 CUDA。程式碼會作為 `cp-opt` 上的後續 commit，不在本版。
2. **NF4 LUT GEMV（batch 1）**：NF4 + GPTQ 已有 TV 優勢（CP 0.218 vs 0.265），NF4 + QAD 最低（CP 0.132、Talker 0.057）；需要 16-entry LUT 解碼並實測速度，再決定是否取代 INT4。
3. **Talker W4 + QAD 的更多樣本驗證**：更多 seed、UTMOS、聽測；若 0 亂碼持續成立，可升為推薦並再省約 0.2 ms/frame。
4. 其他：CP 專用 decode attention（KV ≤ 17 token）、GEMV 對 K=1024 的 split-K / 多 row 調校（預估收益，未實測）。
