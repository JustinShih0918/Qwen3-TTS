# 指標與 benchmark 說明（所有數字都依此）

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 12/14 起所有研究線（除 NF4）都已併入 `cp-opt`，程式在 `benchmarks/<lab>/`；分支對照見 [branches-and-backups.md](branches-and-backups.md)。

## 最新總表（2026-12-16，RTX 5070 Ti；詳見 [15](15-ablation-5070ti.md)、[14](14-bottleneck-roofline.md)）

| 配置 | marginal ms/frame ↓ | 相對 BF16 ↑ | e2e RTF（medium）↓ | TTFA proxy ms ↓ | 備註 |
|---|---:|---:|---:|---:|---|
| HF 原版（eager，bf16） | —（110.7 ms/step，自然 EOS） | — | 1.388 | — | `bench_e2e.py --mode hf`；不在 harness 內 |
| team fast path（Graph + Triton） | 6.46 | 1.00× | 0.086 | 48 | 基準 |
| ＋量化（CP W4 QAD + heads W8 + Talker W8） | 3.23 | 2.00× | 0.046 | 35 | |
| ＋fused CP／Talker | 2.93 | 2.20× | 0.041 | 33 | |
| **＋kopt P1–P6（預設推薦）** | **2.33** | **2.78×** | **0.033** | 31 | |
| ＋速度選項（Talker W4 + K12h） | 1.82 | 3.55× | 0.027 | 29 | 品質見 [08](08-speed-tradeoff.md) |

數字為 5 rounds 的 round 中位數（有離群 round，見 [15](15-ablation-5070ti.md) §1）；與下方 12/14 的舊 run 差 ≤ 2%（漂移範圍內）。

## frame 是什麼

模型名稱的「12Hz」指 codec 的 token 速率：tokenizer 的 `decode_upsample_rate = 1920`、輸出取樣率 24 kHz，所以 **1 frame = 1920 samples = 80 ms 音訊（12.5 frames/s）**。每個 frame 由 16 個 codebook 組成：Talker 跑 1 步產生第 0 個 codebook，Code Predictor（CP）再依序跑 15 個 pass 產生第 1–15 個，然後 Code2Wav 把 codes 解成波形。**生成一句話的成本幾乎與 frame 數成正比**，所以我們用「每 frame 的時間」當主要指標。即時合成的上限是每 frame 80 ms（超過就追不上播放）；目前最佳配置約 2.4 ms/frame，單看生成約快 33 倍。

## 指標定義

> 每項標出方向：**↓** 越低越好、**↑** 越高越好。數字以 repo 的實際定義為準（`benchmarks/repro/`、`quant_lab/e2e_lab.py`、`arch_lab/`）。

| 指標 | 方向 | 定義 | 注意事項 |
|---|---|---|---|
| **ms/frame**（marginal，主要指標） | ↓ | (t(200 frames) − t(50 frames)) ÷ 150：穩態 decode 速度，扣掉 prefill 與每次呼叫的固定成本。EOS 被封鎖，固定產生 50／200 frames 並檢查 frame 數 | 不含 Code2Wav 與 tokenizer；wall time（前後 `synchronize`），含 host 端成本。即時上限 80 ms |
| ms/frame（amortized） | ↓ | t(200) ÷ 200，等同舊 `real_bench.py` 的定義（但舊數字 frame 數不固定） | 與 marginal 不可直接比；差別就是固定開銷 |
| 固定開銷 | ↓ | t(50) − 50 × marginal：prompt embedding、prefill、每次呼叫的 host 開銷 | 約 5–9 ms |
| **RTF**（real-time factor） | ↓ | 生成時間 ÷ 音訊長度，e2e（自然 EOS）：（Talker 生成 + Code2Wav 解碼）÷ 音訊秒數；取中位數 | RTF < 1 才能即時；約等於 （ms/frame × frames + decoder + 固定開銷）÷（frames × 80 ms），所以 ms/frame 降多少，RTF 大致降多少，decoder 與固定開銷是下限 |
| **TTFA**（time to first audio） | ↓ | 從呼叫到第一段音訊可播放 | **兩種定義，不可混用**：(a) *proxy*（`e2e_lab`）：生成前 4 frames 加 Code2Wav 解碼的時間，非串流 API，只是估計；(b) *streaming*（`arch_lab`）：從 `generate` 進入到首包音訊就緒，GPU 時間軸，**不含 tokenizer 與 API 層**，首包 frame 數（1 或 4）要一起報 |
| **last_audio** | ↓ | streaming 下，從 `generate` 進入到「最後一段音訊」就緒的時間（time-to-last-audio） | 衡量整句完成時間；對照組是「生成完再整段 decode」。streaming 讓它更早，但生成 ms/frame 會因搶 SM 略慢 |
| **TV**（teacher-forced total variation） | ↓ | 用同一條 token 軌跡餵給 BF16 與被測模型，比較每個位置的下一 token 分佈（temperature 0.9、top-k 50，與實際取樣同）的 total variation；0 = 完全相同、1 = 完全不重疊。CP TV 對 15 個 head 平均；Talker TV 是第 0 個 codebook | **teacher-forced**（餵固定軌跡，量分佈差，不受取樣隨機影響）≠ 實際生成的差異；軌跡有兩種：`greedy`（不典型）與 `sampled`（使用者實際聽到的路徑，優先看）。**noise floor**：同一數學、只換 kernel（Triton vs torch ops）的 BF16 差異，CP 0.037、Talker 0.010，低於它就等價。CI 為以 prompt 為 cluster 的 bootstrap |
| **WER**（英文）／**CER**（中文） | ↓ | Whisper-large-v3-turbo 轉寫後，與原文比的錯誤率（jiwer，%） | 衡量可懂度；需附 MDE（最小可偵測差異），「無差異」≠「等價」 |
| **SIM** | ↑ | WavLM-base-plus-sv 的 speaker embedding 與 BF16 參考 centroid 的 cosine，衡量音色保持 | **centroid 用 `loto`（leave-one-text-out）**：對每個實作都排除同一句話的所有參考 clip，避免自己對自己的偏差 |
| dur/char | 看偏離 | 每個字元的音訊秒數 | 偵測截斷或語速改變 |
| 異常率 | ↓ | 亂碼、超長 runaway（例如曾出現 82 s）的句數 | BF16 本身也有，不可單句歸因 |
| **peak memory** | ↓ | `torch.cuda.max_memory_allocated()`（GiB），每個 block 先 `reset_peak_memory_stats` | 部署路徑的數字，不含校準用的 Gram；量化配置為 prefill 仍保留 BF16 權重，所以 2.08 → 2.55 GiB（▲23%） |
| kernels／frame | ↓ | `torch.profiler` 計數 | 要用實際 frame 數相除，不可除以固定值 |

## 重複單位、噪音與標示規則

- **統計單位是 round（一個新 process），不是 trial**：每個（round, config）開新 process、round 內順序隨機、warmup 3、每 block 7 對 trials；預設 5 rounds。表格的 ± 與 CI 是 round 間的 t 區間；與基準的差異用「同 round 配對的 log ratio」。session 內 CV 約 0.05–0.66%，round 間 CV 0.07–2.2%。
- **跨 session 漂移約 2%**：同一個 BF16 配置在不同 session 差 +2.1%，而 session 內 CI 只有 ±0.08%。所以絕對 ms/frame 要附 session 範圍，跨 session 比較用同一個 run 內的比值；**小於 2% 的差異不寫成顯著**。
- **標示**：▼／▲ 是相對基準的變化方向；**🟢／🔴 只在 95% CI 不含 0 且 |Δ| ≥ 1%（`suite.json` 的 `min_effect_pct`）時標示**，否則標 **≈**（量不出差異）；跨 session 的引用再加上 2% 的門檻。🟢 表示變好、🔴 表示變差（與數值升降無關）。
- **證據等級**：【實測】GPU 上量到；【重析】用既有檔案重算；【估算】由實測加算式；【推論】由程式碼推得；【待 GPU】程式已備、尚未跑。

## 主要 benchmark

| benchmark | 量什麼 | 設定 | 位置 |
|---|---|---|---|
| **timing（marginal ms/frame）** | 穩態 decode 速度 | 5 rounds × 7 trials，固定 50／200 frames，warmup 3，batch 1，CUDA Graph | `benchmarks/repro/`（`run_all.sh`） |
| **e2e（RTF、TTFA proxy）** | 整句延遲 | short／medium／long 三句，自然 EOS，7 trials 中位數 | `quant_lab/e2e_lab.py`、repro 的 e2e 步驟 |
| **streaming e2e** | TTFA、last_audio、生成 ms/frame、codes 是否與 ref 相同 | medium／long，7 trials × 2 rounds，各變體（ov、ovp、fs、fsp…） | `arch_lab/bench_stream_e2e.py` |
| **TV：`dev6`／`test12`** | 數值品質（teacher-forced） | `dev6` = 曾用於選 QAD 超參數的 6 句（只有 Ryan／Vivian，數字偏樂觀）；`test12` = 從未參與決策的 12 句（4 位 speaker：英文 Ryan／Aiden、中文 Vivian／Serena），greedy 與 sampled 兩種軌跡 | `repro/tv_eval.py` |
| **品質：96 句 × 3 seed** | WER／CER／SIM／dur/char／異常率 | 48 項（EN + ZH 句子 × speaker）× 2 seeds = 96 句，× 3 組 seed set（A／B／C）；**同 seed 配對**、句子 cluster bootstrap、Holm 校正；BF16 參考同 seed 重產 | `quant_lab/eval_score.py`、`repro/quality_gen.py`、`repro/quality_stats.py` |
| kopt 正確性 | kernel 與參考實作的一致性 | CP 14/14、Talker 60/60 | `kopt_lab/kopt_test.py` |
| 審查 GPU 檢查 | graph／PDL 位元一致、state 重建、sanitizer | PDL on／off 12/12、state rebuild 6/6 | `review_lab/` |

**基準**：團隊最好的 fast path（CUDA Graph + Triton、batch 1、同文本、同 seed，BF16 權重走 cuBLAS）。更詳細的方法審查見 `benchmarks/BENCHMARK_METHODOLOGY_REVIEW_zh-TW.md` 與 [05-benchmark-methodology](05-benchmark-methodology.md)。

## 附錄：名詞

| 名詞 | 說明 |
|---|---|
| ms/frame | 每產生 1 frame（80 ms 音訊）的 wall time；marginal 版扣掉 prefill 等固定成本 |
| RTF | real-time factor = 生成時間 ÷ 音訊長度 |
| TTFA | time to first audio |
| TV | teacher-forced total variation：同一 token 軌跡下，兩模型 logits 分佈的平均 TV 距離 |
| W4 g64／W8 | 權重 4-bit、每 64 個一組 fp32 scale／8-bit per-row |
| QAD | quantization-aware distillation，以 BF16 為 teacher 的量化感知蒸餾 |
| PDL | programmatic dependent launch（sm_90+），讓下一個 kernel 在前一個收尾時先做不相依的 prologue |
| noise floor | 同一數學、只改捨入或歸約順序造成的差異，作為「等價」判準 |
| MDE80 | 80% 檢定力下的最小可偵測差異 |
| fused／fusedT／koptT | fused CP；fused CP + Talker；fused + kopt P1–P6（`T` = 含 Talker） |
