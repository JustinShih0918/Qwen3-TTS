# Qwen3-TTS 推論加速：期末報告技術文件

> 平行程式設計期末專題。對象：Qwen3-TTS-12Hz-0.6B-CustomVoice，batch 1 為主，另含多請求服務。
> 這份文件是做報告用的「單一來源」：每個優化在做什麼、為什麼有效、帶來多少效益、怎麼量化、怎麼比較，以及每個數字出自哪個實驗檔案。逐條工作紀錄在 [`docs/dev-log/`](dev-log/README.md)。
>
> 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 只在 95% 信賴區間不含 0 且 |變化| ≥ 1%（跨 session 引用 ≥ 2%）時標示，否則標 **≈**（量不出差異）。

---

## 0　一頁摘要

**原生 Qwen3-TTS（HF `generate()`）→ 我們的版本**，RTX 4090，同一個 session、同一套端到端量測（`benchmarks/repro/bench_native.py`，結果 `benchmarks/repro/results/native_vs_ours/`）：

| 配置 | 生成 ms/frame ↓（medium） | 相對原生 ↑ | 端到端 RTF ↓（medium，含 vocoder） | 相對原生 ↑ | 品質（相對 BF16） |
|---|---:|---:|---:|---:|---|
| 原生 HF `generate()` | 68.60 | 1.0× | 0.861 | 1.0× | 參考 |
| 第一階段：團隊 BF16 fast path | 5.90 | 11.6× | 0.0767 | 11.2× | 無統計差異 |
| **第二階段：推薦配置（koptT + 新 Code2Wav）** | **2.22** | **30.9×** | **0.0285** | **30.2×** | **沒有可量測的退化** |
| 速度選項 K12hc + 新 Code2Wav | 2.02 | 34.0× | 0.0260 | 33.1× | TV 上升；WER／CER／SIM 對推薦配置 ≈（§6.5） |
| 最快 T4tc + K10hc + 新 Code2Wav | 1.68 | 40.8× | 0.0217 | 39.7× | TV 上升；中文 CER +0.14 pp（Holm 後不顯著，§6.5） |

1 frame = 80 ms 音訊。原生版本每產生 80 ms 音訊要 68.6 ms，幾乎只是剛好即時（RTF 0.86）；推薦配置只要 2.2 ms，**約 35 倍即時**，最快的速度選項約 46 倍即時。

其他面向：

| 指標 | 改善 |
|---|---|
| 首包延遲 TTFA ↓ | 5070 Ti：28.8 → **7.4 ms**（▼74%）；4090：6.19 → **5.13 ms**（今天的 Code2Wav、W8 prefill 再 ▼17%） |
| 多請求吞吐 ↑（Bmax 8） | 生成：B = 1 的 425 → **1581 frames/s**（5070 Ti）；帶音訊：1265 → **1513 frames/s**（4090，約 121 倍即時） |
| Code2Wav 整句解碼 ↓ | 28.3 → **8.3 ms**（3.4×，4090，medium） |
| 每 frame 的 kernel 數 ↓ | 原生約 7700 次 launch → fast path 1128 → **583** |

**核心觀察**：這個模型的 decode 不是算力不夠，也不是記憶體頻寬不夠，而是 **latency-bound**：每 frame 有上千個 µs 級的小 kernel 必須依序執行，時間都花在啟動與等待。所有有效的優化都在做三件事：**減少 kernel 數、縮短每個 kernel 的固定延遲、讓 CPU 不介入**。

---

## 1　背景：模型在做什麼

### 1.1 每個 frame 的計算

模型名稱的「12Hz」是 codec 的 token 速率：輸出 24 kHz、每個 frame 1920 個 sample，所以 **1 frame = 80 ms 音訊**（每秒 12.5 frames）。每個 frame 由 16 個 codebook 的 code 組成，依序由三個元件產生：

| 元件 | 結構 | 每 frame 做什麼 | 特性 |
|---|---|---|---|
| **Talker** | 28 層 Transformer（hidden 1024） | 1 步 decode，產生第 0 個 codebook | 每步要讀一次全部權重（約 0.9 GB BF16） |
| **Code Predictor（CP）** | 5 層小 Transformer | **15 步 decode**，依序產生第 1–15 個 codebook；第 j 步要用第 j−1 步抽出的 code | **嚴格序列**，每步都是很小的 GEMV |
| **Code2Wav（vocoder）** | quantizer → 8 層 transformer → 上採樣 → 4 個 decoder block（轉置卷積 + residual unit） | 把 16 個 code 轉成 1920 個 sample | 每 frame 4.96 GFLOP，vocoder 的 conv 佔 94.5% |

所以每產生 80 ms 音訊，要跑 **1 + 15 = 16 次 Transformer decode**，加上一次 vocoder。生成一句話的成本幾乎與 frame 數成正比，因此主要指標是「每 frame 的時間」。

### 1.2 為什麼這種負載難加速

- **自回歸**：下一步依賴上一步的輸出，不能平行。
- **batch 1 時每個 kernel 都很小**：一個 1024 維向量乘權重矩陣（GEMV），在 GPU 上只要 1–5 µs。kernel 啟動、grid 排程、尾端收尾的固定成本，與計算本身同一個量級。
- **CP 的 15 步更嚴重**：5 層的小模型每步做的事更少，固定成本占比更高。

---

## 2　怎麼量化、怎麼比較（方法）

速度上的小差異很容易被雜訊淹沒，品質上「聽起來差不多」也不能當證據。所以先把量測方法定清楚，所有結論都依此。

### 2.1 速度指標

| 指標 | 方向 | 定義 | 為什麼這樣定 |
|---|---|---|---|
| **ms/frame（marginal）** | ↓ | 固定產生 50 與 200 frames（封鎖 EOS 並檢查），(t₂₀₀ − t₅₀) ÷ 150 | 扣掉 prefill 與每次呼叫的固定成本，得到穩態 decode 速度；frame 數固定，不同配置才可比 |
| **RTF** | ↓ | （生成 + vocoder 解碼）÷ 音訊秒數，自然 EOS，取中位數 | 使用者真正感受到的整句速度；RTF < 1 才能即時 |
| **TTFA** | ↓ | 從呼叫到第一段音訊可播放（串流模式，GPU 時間軸） | 互動應用最在意的延遲；要同時報首包包含幾個 frame |
| **frames/s** | ↑ | 多請求負載下每秒產生的 frame 數（Poisson 到達） | 服務端的吞吐量 |
| **kernels/frame** | ↓ | Nsight Systems 或 torch.profiler 計數 ÷ 實際 frame 數 | 直接反映 latency-bound 的程度 |

### 2.2 速度的量測流程（統一 harness，`benchmarks/repro/`）

我們發現早期的 benchmark 有會改變結論的問題（詳見 [dev-log/05](dev-log/05-benchmark-methodology.md)），因此重寫了一套 harness：

1. **每個（round, 配置）開一個新 process**：統計單位是 round，不是同一個 process 內的重複 trial。同一個 process 內重複量測的 CV 只有 0.05%，但跨 process、跨 session 會漂移約 2%；只用 process 內的 trial 會得到過窄、錯誤的信賴區間。
2. **round 內配置順序隨機**：避免溫度、時脈的時間趨勢偏向某個配置。
3. **warmup 3 次 + 7 對 trial**；記錄 SM 時脈、溫度、throttle、repo 版本、原始碼 fingerprint、量化權重的 sha256。
4. **與基準的差異用「同 round 配對的 log ratio」**，算 t 分布的 95% CI。
5. **判定規則**：CI 不含 0 且 |Δ| ≥ 1% 才標 🟢／🔴；跨 session 引用的數字要 ≥ 2% 才算數。

**與原生版本的比較**（§0）：原生 HF `generate()` 無法封鎖 EOS 固定 frame 數，harness 量不了。因此另寫 `bench_native.py`，沿用團隊當初量原生版本的同一個函式（`bench_e2e.run_once`：tokenize → `generate` → vocoder 解碼，前後 `synchronize`），在同一個 session 依序量所有配置，每個配置一個 process、short／medium／long 三句各 3 次取中位數。因為是取樣生成，frame 數會略有不同，所以比的是 **ms/frame 與 RTF**，不比總時間。原生版本的 68.6 ms/frame 與團隊先前測到的 68.0 一致。

### 2.3 品質的量化

量化、近似計算都會改變輸出。用兩層方法檢查：

**(a) Teacher-forced TV（total variation）——數值層級**
- 同一條 token 軌跡同時餵給 BF16 原版與被測模型，比較每個位置的「下一個 token 機率分布」（temperature 0.9、top-k 50，與實際取樣相同），計算 TV 距離。0 = 完全相同，1 = 完全不重疊。
- 因為軌跡固定，**不受取樣隨機性影響**，可以精準看出每個 codebook 被改變多少。
- **噪音底**：同樣的數學、只換 kernel（Triton vs PyTorch），BF16 自己的 TV 是 CP 0.037、Talker 0.010；低於這個值就視為數值等價。
- 測試集 `test12`：12 句、4 位說話人、中英文，**從未參與任何超參數選擇**；另有 sampled 與 greedy 兩種軌跡，以 sampled（使用者實際聽到的路徑）為主。CI 以句子為 cluster 做 bootstrap。

**(b) 語音品質——聽感層級**
- 96 句（英文 48、中文 48）× 3 組 seed = 每個配置 288 段音訊。
- **WER（英文）／CER（中文）**：Whisper-large-v3-turbo 轉寫後與原文比較，衡量可懂度。
- **SIM**：WavLM-base-plus-sv 的說話人 embedding 與 BF16 參考的 cosine，衡量音色；centroid 用 leave-one-text-out，避免自己比自己。
- **同 seed 配對**：每段音訊都與「同 seed 的 BF16 參考」配對相減。早期一個 CER 改善的結論，後來發現是不同 seed 互比造成的，已撤回。
- **統計**：句子為 cluster 的 bootstrap CI、Holm 多重比較校正，並報 **MDE80**（80% 檢定力下可偵測的最小差異）。結論只能寫「差異小於 MDE」，不能寫「完全相同」。

**(c) 正確性**
- kernel 對參考實作的單元測試；需要時檢查逐 bit 相同（例如 prefill graph、batch engine 在 B = 1 時與單請求版逐 bit 相同）。
- compute-sanitizer（memcheck、synccheck、windowed racecheck／initcheck）0 errors。
- vocoder 用 SNR 對 fp32 參考。

### 2.4 硬體

| | RTX 5070 Ti（12/13–14） | RTX 4090（12/15–16） |
|---|---|---|
| 架構 | Blackwell，sm_120，**支援 PDL** | Ada，sm_89，**不支援 PDL** |
| 環境 | Windows + WDDM + Docker | Linux 容器 |
| 用途 | 第二階段大部分工作 | Code2Wav、W8 prefill、tail heads 蒸餾、原生對照、消融 |

兩張卡的絕對數字不混用；跨卡只比較各自卡上的加速倍數。

---

## 3　起點：原生 → 團隊 fast path（第一階段）

原生 Qwen3-TTS 用 HF `generate()`，CP 在**每個 frame 都呼叫一次完整的 HF `generate()`**。團隊的 profiling（4090）：

- 99% 時間在 Talker 的自回歸迴圈，其中 73% 在 CP。
- **每 frame 約 7700 次 kernel launch、140 次 host 同步，GPU 實際忙碌只有約 17%**。也就是 CPU／launch overhead bound。

團隊的 fast path（`qwen_tts/core/models/fast_generate.py`）逐步加速（4090，ms/frame）：

| 步驟 | ms/frame ↓ | 累計加速 ↑ | 做了什麼 |
|---|---:|---:|---|
| 原生 HF `generate()` | 68.0 | 1.0× | — |
| 自寫 decode 迴圈 | 30.4 | 2.2× | 取代 HF `generate()`；預先配置 static KV cache；`flash_attn_with_kvcache` 一個 kernel 完成 KV 寫入與 attention；QKV、gate/up 權重融合 |
| + Triton 融合 kernel | 17.9 | 3.8× | RMSNorm、residual+RMSNorm、qk-norm+RoPE、SiLU×mul |
| + CUDA Graph | 6.4 | 10.7× | 整個 frame（CP 15 步 + Talker 1 步 + 取樣）錄成一張 graph，每 frame 一次 replay，CPU 不再逐一 launch |
| + GPU 端融合取樣 | 5.9 | 11.6× | top-k 取樣改成 radix select + Gumbel-max，一個 kernel，無 host 同步 |

這是第二階段的基準（下稱 **BF16 fast path**）。它已經把 CPU 開銷拿掉，接下來的瓶頸在 GPU 端。

---

## 4　瓶頸分析（第二階段的起點）

在 BF16 fast path 上用 Nsight Systems／Compute 拆解（5070 Ti，[dev-log/02](dev-log/02-bottleneck-profiling.md)）：

| 觀察 | 數據 | 含意 |
|---|---|---|
| 每 frame kernel 數 | **1128 個**，其中 CP 約 810 個 | 都是 µs 級的小 kernel，依序執行 |
| 頻寬使用 | 每 frame 流量下限約 600 MB，以 768 GB/s 計約 **0.80 ms**；實測 **2.94 ms** | 頻寬大半閒置 |
| occupancy | 小 GEMV、attention、sampling 只有 **8–27%** | 每個 kernel 太小，GPU 填不滿 |
| 冷／暖 cache 對照 | 先跑 Talker 把 CP 權重擠出 cache，CP 時間幾乎不變（約 2.0 ms） | **不是**「CP 15 步重複讀權重」的問題 |
| L2 persisting window | DRAM 流量反而 ▲186%、CP 變慢 3% | 讓權重常駐 L2 沒用 |

**結論：latency-bound。** 時間花在大量小 kernel 的啟動、ramp-up 與收尾，不是算力、也不是頻寬。所以「再少讀幾個 bit」本身不會讓 decode 變快；有效的方向是減少依序執行的 kernel、縮短每個 kernel 的固定延遲。量化之所以仍然重要，是因為它讓權重常駐 L2、也讓後面的 Tensor Core GEMV 能用上。

---

## 5　優化逐項說明

每項依「問題 → 技術 → 效益 → 品質影響 → 程式位置」說明。速度數字若未特別註明，為該項在當時配置上的實測增量。

### 5.1 權重量化 + QAD 蒸餾

**問題**：BF16 權重每 frame 要讀約 3.3 GB（Talker 0.9 GB + CP 15 步 × 約 160 MB）。

**技術**
- **CP：INT4，每 64 個權重一組 scale（W4 g64，約 4.5 bit/參數）**；CP 的 15 個 head：INT8 per-row；**Talker：INT8 per-row**。
- 自寫 **dequant GEMV kernel**：在 kernel 內把 INT4／INT8 即時還原成浮點再乘加，不需先展開成 BF16 矩陣。
- 量化器依序試了 RTN → clip → GPTQ → GPTAQ → **QAD**：

| 量化器 | CP TV ↓ | CP argmax 一致率 ↑ |
|---|---:|---:|
| absmax RTN | 0.417 | 0.428 |
| clip + GPTQ | 0.265 | 0.597 |
| clip + GPTAQ | 0.229 | 0.645 |
| **QAD（採用）** | **0.158（▼62% vs GPTQ）** | **0.748** |

- **QAD（Quantization-Aware Distillation）**：以 BF16 原模型為老師，讓量化模型 15 個 head 的輸出分布逼近老師（KL divergence，T = 0.9）。量化的取整不可微，用 STE（straight-through estimator）讓梯度穿過；每組的 scale 也一起學。從 GPTQ 的結果初始化，用約 3 萬個 BF16 取樣 frame（不含評測句），**訓練只要 30–70 秒**。QAD 輸出的格式與一般 INT4 完全相同，不需要新 kernel。

**效益**：6.57 → 3.26 ms/frame（**2.0×**，5070 Ti）；4090：5.770 → 2.990（▼48.2%）。

**品質**：96 句 × 3 seed 的 WER／CER／SIM 相對 BF16 全部 ≈。`test12` 重測 CP TV 0.157–0.159，與選參數用的 dev 集一致，沒有選擇偏差。

**位置**：`benchmarks/quant_lab/`；[dev-log/01](dev-log/01-quantization.md)。

### 5.2 Kernel 融合（fused CP／Talker）

**問題**：每層 decode 被切成很多小 kernel（norm、QKV、RoPE、attention、o-proj、norm、gate/up、SiLU、down…），每個都要付一次固定延遲。

**技術**：用 **NVRTC 在執行期編譯自寫的 CUDA kernel**，把相鄰的小運算合併：例如 RMSNorm 融進 GEMV 的前段、RoPE 與 KV 寫入合併、residual add 融進下一個 norm。CP 與 Talker 都做。

**效益**：每 frame kernel 數 1128 → 約 700；3.26 → 2.95 ms/frame（▼9.5%，5070 Ti）；4090：2.990 → 2.495（▼16.6%）。

**品質**：直接 TV 對未融合版本，在噪音底以內；96 × 3 品質 ≈。

**位置**：`benchmarks/cp_reuse_lab/fused_cp.py`；[dev-log/03](dev-log/03-fused-kopt-kernels.md)。

### 5.3 kopt P1–P6：kernel 層級的細部優化

在融合之後，每個 kernel 再個別打磨。逐項 A/B 結果（5070 Ti，同一輪內比較）：

| 項目 | 技術 | 效果 |
|---|---|---|
| P1 | **128-bit 交錯權重格式**：權重重新排列，讓每個 thread 一次用 128-bit load 讀 16 bytes，記憶體存取完全合併；每 block 8 warps | ≈（P2 的前置條件） |
| **P2** | **PDL（Programmatic Dependent Launch）**：下一個 kernel 在上一個 kernel 收尾時就先啟動，先把**自己的權重**載入（權重與上一步的輸出無關），執行到 `griddepcontrol.wait` 才等上一步的結果。等於把每個 kernel 的啟動與 ramp-up 藏在上一個 kernel 的尾巴裡 | **▼7.5%，單項最大**；逐 bit 相同 |
| P3 | attention 改寫（多 block、分 chunk） | ▲1–3%，**負面，不採用**（attention 不在關鍵路徑） |
| P4 | **CUDA 取樣 kernel**：取樣留在 GPU，不回 CPU | ▼2.0%；與 Triton 版逐 token 相同（20000/20000） |
| P5 | **CP 第 0 步兩個 token 融合**成一次計算 | ▼4.5% |
| P6 | **Tensor Core INT4 GEMV**：用 `mma.sync m16n8k16` 指令，讓 Tensor Core 做矩陣乘向量（向量補成 16 列中的 1 列） | ▼5.6%；單一 GEMV ▼15% |
| **全開（koptT）** | | **3.27 → 2.35 ms/frame（▼28%）**，kernels 586／frame；4090（無 PDL）fusedT → koptT ▼12.1% |

**為什麼 PDL 最有效**：latency-bound 時，每個 kernel 都有約 1–2 µs 的固定啟動成本；每 frame 幾百個 kernel 累加起來就是一大塊。PDL 讓它們重疊，是直接攻擊瓶頸本身。

**4090 的差異**：sm_89 沒有 PDL（自動 no-op），所以 4090 上 koptT 對 BF16 是 2.63×，5070 Ti 是 2.77×。

**位置**：`benchmarks/kopt_lab/kopt_cp.py`（`KOPT_*` 開關）；[dev-log/03](dev-log/03-fused-kopt-kernels.md)。

### 5.4 Code2Wav（vocoder）kernel 重寫

**問題**：生成優化到 2.2 ms/frame 之後，vocoder 變成端到端的主要成本：整句解碼 medium 要 28.3 ms，在 koptT 下占端到端時間的 10–22%。原因：eager 實作每次呼叫 **1989 次 kernel launch**；SnakeBeta activation 被拆成約 10 個 elementwise kernel；每個 causal conv 先 `F.pad` 複製一次；轉置卷積多算再裁掉。

**技術**（Triton，`benchmarks/c2w_lab/fast_c2w.py`）：
1. **Implicit-GEMM causal conv**：卷積不先展開成大矩陣（im2col），而是把 k 個 tap 當成 k 次「列位移的 GEMM」直接在 kernel 裡累加，用 Tensor Core、fp32 累加。超出左邊界的列以 mask 當 0，**不需要 pad 複製**。activation 用 channels-last `[B, T, C]`，記憶體存取連續。
2. **Polyphase 轉置卷積**：上採樣的 `ConvTranspose1d(k = 2s, stride = s)` 原本在輸出上有大量乘以 0 的位置。拆成 s 個相位，每個相位是一個 2-tap 的因果卷積，只算非零部分；channels-last 下相位重排不需要搬資料。
3. **Epilogue fusion**：bias、residual add、SnakeBeta 在 kernel 寫出結果前做完，只 round 一次 bf16，可同時寫出 raw 與 activated 兩份。
   - 第一版把 SnakeBeta 放在 prologue（載入時算），`sin()` 被每個 tap、每個 tile 重算，kernel 變成 ALU-bound：22.6 ms。移到 producer 的 epilogue 後每個元素只算一次：**7.45 ms（▼67%）**，有效 96.8 TFLOPS。
4. **Bucket CUDA Graph**：整個 decoder 依長度分 bucket（16…336 frames）各錄一張 graph；codes 尾端補 0，因為全部是因果運算，只會多出要裁掉的尾巴。launch 數 1989 → 1 次 replay。
5. **Fused residual unit**（今天）：先做 roofline——k7 conv 已達 bf16 Tensor Core 峰值的 80%，1×1 conv 已用到 DRAM 頻寬的 96%，兩者都已到上限。剩下唯一能省的是兩個 conv 之間中間結果寫回 DRAM 再讀回的流量，所以把 conv1 → Snake → conv2 + residual 合成一個 kernel（back-to-back GEMM）。C = 96 的區塊快 11%；C = 192 反而慢 19–37%（融合後 tile 形狀受限、GEMM 效率下降），所以只對 C = 96 開。整句解碼因此再 ▼2%（medium 8.46 → 8.30 ms）。

**效益**（4090，整句解碼，`benchmarks/c2w_lab/results/bench_fast_c2w_cunit.json`，CUDA event 20 次中位數）：

| 句子 | eager ↓ | 新 kernel + graph ↓ | 加速 ↑ |
|---|---:|---:|---:|
| short（33 frames） | 11.61 ms | 3.37 ms | 3.45× |
| medium（151） | 28.76 ms | **8.30 ms** | **3.47×** |
| long（235） | 44.31 ms | 12.25 ms | 3.62× |

端到端 RTF（koptT）再 ▼19.0%（short）／▼6.9%（medium）／▼5.6%（long）。

**品質**：SNR 對 fp32 參考，新 kernel 33.0–36.6 dB，**比原本 eager BF16（32.0–35.2 dB）更接近 fp32**（fp32 累加、Snake 用 fp32、每個 kernel 只 round 一次）。

**位置**：`benchmarks/c2w_lab/`；[dev-log/11](dev-log/11-code2wav-kernel.md)、[dev-log/13](dev-log/13-tail-head-distill-and-nsight.md) §2。

### 5.5 降低首包延遲（TTFA）

**問題**：原本要先生成 4 frames，再整段解碼，首包 28.8 ms（5070 Ti）。

| 技術 | 做法 | 效益 |
|---|---|---|
| **Exact streaming Code2Wav** | 每生成 1 frame 就解碼。每層 causal conv 保存左側歷史狀態，所以串流解碼與整句解碼數學上一致（SNR 33.5 dB，等於 BF16 噪音底）；repo 原本的 `chunked_decode` 不是 exact。解碼放在高優先權的 side stream，首包在生成 stream 上串行（`s1x16_fsp`） | TTFA 28.8 → 11.1 ms（▼61%） |
| **Prefill CUDA Graph + prompt cache** | prefill 原本是 host-bound：28 層 × 約 9 個 kernel 由 Python 逐一 launch，約 4.9 ms。錄成 CUDA Graph（長度 bucket 16）；固定的 prompt 部分快取。**逐 bit 相同** | prefill 4.86 → 2.35 ms；TTFA 11.0 → **7.4 ms** |
| **串流 Code2Wav 用新 kernel + 編譯前段**（4090） | 每步 kernel 數 754 → 270；首包解碼 1.79 → 0.96 ms | TTFA 6.19 → 5.39 ms |
| **W8 prefill GEMM**（4090，選項） | prefill 是矩陣乘矩陣；改用直接讀 INT8 權重的 Triton GEMM（kernel 內 dequant、固定順序 split-K 確保可重現） | prefill 2.05 → 1.79 ms，TTFA → **5.13 ms**；Talker TV 0.0138 → 0.0153，所以只當選項 |

**位置**：`benchmarks/arch_lab/`、`benchmarks/prefill_lab/`；[dev-log/06](dev-log/06-streaming-code2wav.md)、[07](dev-log/07-prefill-ttfa.md)、[12](dev-log/12-w8-prefill-idempotent.md)。

### 5.6 多請求服務：continuous batching + 音訊

**問題**：原本 batch > 1 全部退回 BF16 路徑。

**技術**
- 新的 batch kernel：W4／W8 Tensor Core GEMV（一次讀權重給最多 8 個請求共用）、CP／Talker 的 batch attention、與單請求版相同 Philox 定址的取樣。
- **Continuous batching engine**：請求隨時加入、結束，不必整批等；依 batch 大小（1／2／4／8）各錄一張 CUDA Graph。B = 1 時與單請求版逐 bit 相同。
- **接上音訊**（4090）：每 4 個 engine step 對所有列做一次 batched streaming Code2Wav，放在 side stream 與生成重疊。用 Nsight Systems 找到兩處隱藏的 host 同步（pageable 記憶體複製會讓 CPU 等 side stream 上的 3–4 ms 工作），改用 pinned memory + `non_blocking` 修掉。

**效益**

| 項目 | 前 | 後 |
|---|---:|---:|
| 生成吞吐（Bmax 8，5070 Ti） | 425 frames/s（B = 1） | **1581 frames/s**（126 倍即時） |
| 帶音訊吞吐（40 req/s，4090） | 1265 frames/s | **1513 frames/s**（▲19.6%，121 倍即時） |

剩下與「只生成 codes」（1755 frames/s）的約 14% 差距，Nsight 顯示是 Code2Wav 與生成真的在搶 SM，不是同步或空檔。

**位置**：`benchmarks/batch_lab/`、`benchmarks/c2w_lab/serve_audio.py`；[dev-log/09](dev-log/09-batch-serving.md)、[11](dev-log/11-code2wav-kernel.md) §5。

### 5.7 速度選項：少做一點計算

kernel 已經接近極限（§7），要再快只能減少工作量，代價是品質。全部預設關閉。

| 選項 | 做法 |
|---|---|
| **Talker W4 + Tensor Core**（`T4tc`） | Talker 也降到 INT4（經 QAD），走 Tensor Core GEMV |
| **CP tail heads**（`K12h`／`K10h`） | CP 只跑前 K 步；剩下 15 − K 個 codebook 用第 K−1 步的 hidden 直接乘各自的 head 一次預測完（每個只要一次 GEMV + 取樣） |
| **Tail heads 蒸餾**（`hd`，本次新增） | 原本的 head 是為「自己那一步的 hidden」訓練的，直接套在別步的 hidden 上誤差很大（tail TV 0.45–0.57）。以 BF16 為老師，用 KL 重新訓練這些 head（600 句、與評測集無重疊），速度完全不變 |
| **+ code 條件項**（`hc`，本次新增） | 根本原因：第 K−1 步的 hidden **還沒看到第 K 個 code**，而後面的 codebook 和它強相關。kopt 迴圈裡這個 code 的 embedding 本來就在記憶體裡，所以 logits 多加一項 `U · e(code_K)`。每個 tail codebook 多一個 GEMV（約 7 µs） |

**一個訓練上的教訓**：`hc` 的 W 和 U 一開始共用同一個 learning rate，結果完全沒效果——W 很快 overfit，U 又學不動。分開設定（W 1e-5、U 3e-3）之後才有效。

速度與品質結果見 §6.5。

**位置**：`benchmarks/speed_lab/`（`speed_knobs.py`、`distill_tail.py`）；[dev-log/08](dev-log/08-speed-tradeoff.md)、[13](dev-log/13-tail-head-distill-and-nsight.md) §1。

### 5.8 正確性與工程品質

| 項目 | 內容 |
|---|---|
| F1 懸空指標 | CUDA Graph 狀態重建後，CP attention 的 `seqlen` 指標仍指向舊記憶體，長度改變時 illegal memory access。修正後在 GPU 上重現與消失都驗證過 |
| F13 install 不冪等 | 重複安裝優化時會層層疊加。修正後用「沒修時會 FAIL」的反向測試驗證 |
| sanitizer | koptT、fusedT 路徑：memcheck、synccheck、windowed racecheck／initcheck 全部 0 errors |
| 回歸測試 | `benchmarks/regression_ct.sh all`：CPU 5 項 + GPU 11 項 |

---

## 6　結果

### 6.1 原生 vs 我們（端到端，4090）

`benchmarks/repro/results/native_vs_ours/`，每個配置一個 process，3 次取中位數。生成 ms/frame 這裡是「生成總時間 ÷ frame 數」，包含 prefill，所以比 harness 的 marginal 值略高。

| 配置 | short ms/frame ↓ | medium ↓ | long ↓ | vocoder 解碼 ms ↓（s／m／l） | RTF ↓（s／m／l） |
|---|---:|---:|---:|---|---|
| 原生 HF `generate()` | 68.98 | 68.60 | 68.60 | 27.8／37.6／66.4 | 0.869／0.861／0.860 |
| 團隊 BF16 fast path | 6.03 | 5.90 | 5.88 | 27.6／36.9／73.2 | 0.0842／0.0767／0.0760 |
| koptT（原 vocoder） | 2.30 | 2.22 | 2.26 | 12.7／35.8／63.1 | 0.0335／0.0306／0.0307 |
| **koptT + 新 Code2Wav（推薦）** | **2.31** | **2.22** | **2.26** | **3.5／8.9／19.9** | **0.0300／0.0285／0.0290** |
| K12hc + 新 Code2Wav | 2.10 | 2.02 | 2.06 | 3.5／8.6／19.9 | 0.0273／0.0260／0.0266 |
| T4tc + K10hc + 新 Code2Wav | 1.77 | 1.68 | 1.72 | 3.5／8.6／19.9 | 0.0233／0.0217／0.0223 |

相對原生：推薦配置 RTF **29–30×**、最快配置 **37–40×**。

### 6.2 第二階段的逐步消融（同一張卡、同一個 run）

**RTX 4090**（`benchmarks/repro/results/ladder_4090/`，3 rounds）：

| 配置 | ms/frame ↓（95% CI） | 相對 BF16 ↑ | 這一步的增量（同 round 配對，95% CI） | RTF ↓（medium，原 vocoder） |
|---|---:|---:|---|---:|
| BF16 fast path | 5.770 ±0.002 | 1.00× | — | 0.0764 |
| + 量化（CP W4 QAD + heads W8 + Talker W8） | 2.990 ±0.003 | 1.93× | ▼48.2%🟢 [−48.2, −48.1] | 0.0414 |
| + fused CP／Talker（fusedT） | 2.495 ±0.006 | 2.31× | ▼16.6%🟢 [−16.8, −16.3] | 0.0344 |
| + kopt P1–P6（koptT，推薦） | 2.193 ±0.001 | **2.63×** | ▼12.1%🟢 [−12.3, −11.9] | 0.0306 |
| + 新 Code2Wav（`c2w_lab/results/harness_20261215_0512`） | 2.177（生成不變） | 2.65× | RTF ▼6.9%🟢（short ▼19.0%、long ▼5.6%） | **0.0283** |

- round 間 CV 0.01–0.10%，SM 時脈 2726–2730 MHz、0% throttle，結果非常穩定。
- **與 5070 Ti 的差異**：4090 上融合的收益較大（▼16.6% vs ▼9.5%），kopt 的收益較小（▼12.1% vs ▼19.5%）。kopt 最大的一項是 PDL（5070 Ti 上 ▼7.5%），4090 不支援；而融合減少 kernel 數的收益在 4090 上更明顯（原因可能是沒有 PDL 時每個 kernel 的啟動成本完全暴露【推論】）。

**RTX 5070 Ti**（12/14，5 rounds，[dev-log/README](dev-log/README.md) §1）：

| 配置 | ms/frame ↓ | 相對 BF16 ↑ | 這一步的增量 |
|---|---:|---:|---|
| BF16 fast path | 6.574 | 1.00× | — |
| + 量化（CP W4 QAD + heads W8 + Talker W8） | 3.259 | 2.02× | ▼50.4% |
| + fused CP／Talker（fusedT） | 2.951 | 2.23× | ▼9.5% |
| + kopt P1–P6（koptT，推薦） | 2.377 | 2.77× | ▼19.5% |
| + Talker W4 + K12h（速度選項） | 1.805 | 3.57× | ▼23.5%（另一次 run，對同 run 的 koptT 2.358） |

### 6.3 延遲與吞吐

| 項目 | 前 | 後 | 卡 |
|---|---:|---:|---|
| TTFA（串流、首包 1 frame、medium） | 28.8 ms | 7.4 ms（▼74%） | 5070 Ti |
| TTFA（同上） | 6.19 ms | 5.13 ms（▼17%） | 4090 |
| 串流 vocoder 每步（B = 1、N = 1） | 1.79 ms | 0.96 ms（▼46%） | 4090 |
| 生成吞吐（Bmax 8） | 425 frames/s | 1581 frames/s | 5070 Ti |
| 帶音訊吞吐（40 req/s） | 1265 frames/s | 1513 frames/s | 4090 |
| 峰值顯存 | 2.08 GiB | 2.55 GiB（▲23%，量化配置為 prefill 保留 BF16 權重） | 5070 Ti |

### 6.4 品質總結（推薦配置）

96 句 × 3 seed，對同 seed BF16（5070 Ti，[dev-log/05](dev-log/05-benchmark-methodology.md)）：

| 配置 | WER Δ pp ↓（MDE80） | CER Δ pp ↓（MDE80） | SIM Δ ↑（MDE80） | 判定 |
|---|---|---|---|---|
| 量化（cp4qad+h8+T8） | −0.22 [−2.58, +2.14]（3.36） | −0.17 [−0.35, +0.01]（0.26） | −0.001 [−0.004, +0.002]（0.004） | ≈ |
| + fusedT | −1.31 [−3.22, +0.24]（2.47） | −0.10 [−0.28, +0.10]（0.28） | +0.002 [−0.000, +0.004]（0.003） | ≈ |
| + koptT（推薦） | −1.35 [−3.27, +0.10]（2.39） | −0.10 [−0.32, +0.15]（0.35） | +0.000 [−0.002, +0.003]（0.004） | ≈ |

**4090 重測**（同一次品質 run，kopt 對同 seed BF16）：WER +0.32 [−0.58, +1.38]、CER +0.07 [−0.10, +0.31]、異常句 0 vs 0 → ≈；SIM +0.003 [+0.001, +0.005]，Holm 後 p = 0.034，**統計上顯著但幅度等於 MDE（0.003）**。5070 Ti 那次同一項是 +0.000，數值等價的 kernel 也沒有讓音色變好的機制，所以只能寫「沒有變差」，不能寫「變好」。

5070 Ti 那次 Holm 校正後全部 p = 1.000。能寫的結論是：**差異小於可偵測下限**（WER 約 2.4 pp、CER 約 0.3 pp、SIM 約 0.004），不是「完全相同」。WER 點估計為負不代表變好：BF16 在某個 seed 有一句 runaway，且數值等價的 kernel 沒有改善可懂度的機制。

### 6.5 速度選項的取捨（4090）

速度：harness 2 rounds（`benchmarks/speed_lab/results/timing_distill/`）；TV：`test12` teacher-forced（`benchmarks/speed_lab/results/tv_distill/`）。

| 配置 | ms/frame ↓ | 相對 BF16 ↑ | tail TV ↓（sampled） | CP 全部 TV ↓ |
|---|---:|---:|---:|---:|
| koptT（推薦，15 步全跑） | 2.193 | 2.63× | — | 0.158 |
| K12h（原 head） | 1.979 | 2.91× | 0.452 | 0.207 |
| K12hd（蒸餾 head） | 1.979 | 2.91× | 0.436（▼3.5%） | 0.204 |
| **K12hc（+ code 條件項）** | 2.000 | 2.88× | **0.391（▼13.5%）** | **0.195** |
| K10h | 1.841 | 3.13× | 0.527 | 0.267 |
| **K10hc** | 1.876 | 3.07× | **0.465（▼11.7%）** | **0.246** |
| T4tc + K12h | 1.761 | 3.27× | 0.473 | 0.257 |
| **T4tc + K12hc** | 1.782 | 3.24× | **0.418（▼11.5%）** | **0.246** |
| **T4tc + K10hc（最快）** | **1.655** | **3.48×** | **0.486（▼10.4%）** | **0.292** |

- code 條件項只多花約 1% 時間（K12 每 frame +0.021 ms），tail 誤差降 10–15%；sampled、greedy 兩種軌跡與有無 Talker W4 都一致。
- 語音品質（96 句 × 3 seed，4090，`benchmarks/speed_lab/results/quality_20261216_155234/quality/`）。速度選項真正要比的對象是推薦配置 kopt，所以下表是**對同 seed kopt** 的配對差異（`quality_stats_vs_kopt.md`）：

| 配置 − kopt | WER Δ pp ↓（MDE80） | CER Δ pp ↓（MDE80） | SIM Δ ↑（MDE80） | 異常句 | 判定（Holm） |
|---|---|---|---|---:|---|
| **K12hc** | −0.03 [−0.60, +0.53]（0.81） | −0.03 [−0.21, +0.12]（0.22） | −0.001 [−0.003, +0.001]（0.003） | 0 | ≈ |
| **T4tc + K10hc** | +0.11 [−0.40, +0.66]（0.76） | +0.14 [+0.04, +0.24]（0.16） | −0.001 [−0.003, +0.001]（0.003） | 0 | ≈（CER 未校正 p = 0.022，Holm 後 0.30） |

  - **K12hc**：每一項的點估計都接近 0，MDE 很小（WER 0.8 pp、CER 0.2 pp）。也就是說，在這個樣本量下，從 kopt 換到 K12hc **聽不出可懂度或音色的差異**，同時快 8.8%。
  - **T4tc + K10hc**：中文 CER 上升 0.14 pp，未校正時顯著、Holm 校正後不顯著；幅度接近 MDE。這是最快的配置（3.48×），要正式採用之前建議補人耳評估。
  - 兩者對同 seed BF16 的比較也全部 ≈（`quality_stats.md`）。

---

## 7　Profiling 證據：優化後的 GPU 時間軸

Nsight Systems 追蹤 CUDA Graph 內的每個 kernel（`--cuda-graph-trace=node`，60 frames，4090，`benchmarks/kopt_lab/results/nsys/`）：

| 路徑 | kernels／frame ↓ | GPU 忙碌 ms／frame ↓ | kernel 間隔中位數 |
|---|---:|---:|---:|
| 量化 GEMV，未融合 | 1127 | 3.098 | 0.03 µs |
| **koptT** | **583** | **2.194** | 0.03 µs |

- **graph 內 kernel 之間幾乎沒有空隙**（中位數 0.03 µs），koptT 的 GPU 忙碌時間與 harness 量到的 ms/frame 幾乎相同。也就是說 GPU 一直在忙，**剩下的時間就是 583 個小 kernel 本身的執行時間**（平均 3.76 µs）。
- 最大宗是 `kv_gemv`（每 frame 198 個，平均 4.8 µs）與 `tc_gemv`（225 個，平均 3.25 µs）。CP 權重在 L2 裡，資料讀取只需約 1 µs，其餘是每個 kernel 的啟動與收尾。sm_90 以上可用 PDL 把這段重疊，4090 不行。
- 從未融合到 koptT：kernel 數 ▼48%、忙碌時間 ▼29%。**收益主要來自 kernel 數的減少**，印證了 §4 的 latency-bound 判斷。

Vocoder 的 roofline（實測時間 ÷ 理論 FLOPs／bytes）：

| 層 | 有效 TFLOPS | 有效頻寬 | 判斷 |
|---|---:|---:|---|
| k7 conv（C = 384／192） | 133–135（峰值的 80%） | — | compute-bound，接近峰值 |
| 1×1 conv（C = 96） | — | 968 GB/s（DRAM 的 96%） | memory-bound，已到上限 |

---

## 8　沒有效的方向（同樣是結果）

都有實測數據（[dev-log/10](dev-log/10-negative-results.md)），報告時可以用來說明「為什麼不這樣做」：

| 方向 | 結果 | 原因 |
|---|---|---|
| L2 cache 常駐權重 | CP ▲3%、DRAM 流量 ▲186% | 問題不在權重重讀 |
| Persistent megakernel（CP 14 步一個 kernel） | ▲5–52% | grid barrier（≥ 0.69 µs）比 PDL 交棒（0.44 µs）貴；occupancy 降低 |
| CP speculative／Jacobi 平行解碼 | 平均仍要 10 個 pass；draft 接受率 0.05 | 相依性太強 |
| NF4 查表 GEMV | ▲5.3% | latency-bound 時多出來的解碼指令直接加時間 |
| split-K | 無益 | 歸約成本抵銷 |
| attention 改寫（P3） | ▲1–3% | attention 不在關鍵路徑 |
| prior 截斷、early exit | TV 大幅變差 | 品質代價太大 |
| fused residual unit 用在 C = 192 | 每個 unit ▲19–37% | 融合後 tile 形狀受限 |

**三條教訓**
1. **先量測再優化**：「CP 每步重讀權重」的直覺被冷／暖對照推翻。
2. **latency-bound 時，任何多出來的指令或同步都直接加時間**（NF4 解碼、grid barrier、split-K 歸約）。
3. **profiler 會製造假象**：曾看到每 frame 0.47 ms 的「空檔」，其實是 CUPTI 自己的開銷；結論一律回到無 profiler 的 wall time 驗證。

---

## 9　限制與未來工作

- **語音品質只用自動指標**：WER／CER（Whisper）與 SIM（WavLM）；UTMOS 需要從 `torch.hub` 下載第三方程式碼，容器的權限規則不允許；也沒有做人耳聽測。
- **Nsight Compute 的硬體計數器拿不到**：host driver 設定 `RmProfilingAdminOnly=1`，roofline 是用實測時間與理論 FLOPs／bytes 推算。
- **跨卡**：PDL 的收益只有 sm_90 以上的卡有。
- **未來方向**：讓每個小 kernel 更快（更大範圍的融合、減少 kernel 數）；B = 8 時 Code2Wav 前段的 GEMM 化；速度選項補人耳評估後升為推薦。

---

## 10　重現與檔案位置

| 實驗 | 指令（在容器內、repo 根目錄） | 結果 |
|---|---|---|
| 原生 vs 我們（端到端） | `./benchmarks/repro/run_native_ct.sh <out_dir>` | `benchmarks/repro/results/native_vs_ours/` |
| 逐步消融（harness） | `./benchmarks/repro/run_all_ct.sh all --suite benchmarks/repro/suite.json --only bf16,cp4qad+h8+T8,cp4qad+h8+T8+fusedT,cp4qad+h8+T8+koptT --rounds 3 --out <dir>` | `benchmarks/repro/results/ladder_4090/` |
| 速度選項（harness） | `./benchmarks/repro/run_all_ct.sh all --suite benchmarks/speed_lab/suite_speed.json --only <configs> --rounds 2 --out <dir>` | `benchmarks/speed_lab/results/timing_distill/` |
| TV（test12） | `./benchmarks/speed_lab/run_speed_ct.sh tv <configs>` | `benchmarks/speed_lab/results/tv_distill/` |
| 語音品質（96 × 3） | `./benchmarks/speed_lab/run_speed_ct.sh quality <configs>` | `benchmarks/speed_lab/results/quality_*/` |
| Code2Wav | `cd benchmarks/c2w_lab && ./run_all_ct.sh 1,2,3,4,5,6` | `benchmarks/c2w_lab/results/` |
| Nsight Systems（每 frame） | `benchmarks/kopt_lab/nsys_frame.py` + `nsys_gaps.py` | `benchmarks/kopt_lab/results/nsys/` |
| 回歸測試 | `./benchmarks/regression_ct.sh all` | `benchmarks/regression_results/` |
| tail heads 蒸餾權重 | `cd benchmarks/speed_lab && ./run_ct.sh python distill_tail.py --n 600 --val 60` | `results/distill_tail.pt`（不進 git） |

開關總表與推薦配置見 [`docs/dev-log/HANDOFF.md`](dev-log/HANDOFF.md)。

### 附錄：名詞

| 名詞 | 說明 |
|---|---|
| frame | 80 ms 音訊，由 16 個 codebook 的 code 組成 |
| GEMV | 矩陣乘向量；batch 1 decode 的主要運算 |
| CUDA Graph | 把一串 kernel launch 錄下來，之後一次 replay，省去 CPU 逐一 launch 的成本 |
| PDL | Programmatic Dependent Launch（sm_90+），讓下一個 kernel 在上一個收尾時先做不相依的部分 |
| Tensor Core | GPU 上專做小矩陣乘加的單元；用 `mma.sync` 指令呼叫 |
| QAD | Quantization-Aware Distillation，以原模型為老師的量化感知蒸餾 |
| STE | Straight-Through Estimator，讓梯度穿過不可微的取整 |
| TV | Total Variation 距離，兩個機率分布的差異（0–1） |
| MDE80 | 80% 檢定力下可偵測的最小差異 |
| Holm 校正 | 多重比較時控制整體錯誤率的方法 |
| roofline | 用「算力上限」與「頻寬上限」判斷 kernel 卡在哪一邊 |
| koptT | 量化 + 融合 + kopt P1–P6 的推薦配置（T = 含 Talker） |
| K12h／hd／hc | CP 跑 12 步 + tail heads（原 head／蒸餾／蒸餾 + code 條件項） |
| T4tc | Talker INT4 + Tensor Core GEMV |
