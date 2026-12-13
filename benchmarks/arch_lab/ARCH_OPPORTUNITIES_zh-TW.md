# 架構層級優化機會分析（Qwen3-TTS-12Hz-0.6B，`cp-opt` @ `509f9d3` 之上）

> 日期：2026-12-14 · 硬體目標：RTX 5070 Ti（sm_120）· 基準：kopt_lab 全開（`koptT`，**2.350 ms/frame**，batch 1，CUDA Graph）
> 本文件由雲端 thread 產出：**雲端沒有 GPU**，所以本文所有 GPU 數字不是引用既有的實測結果檔，就是估算。新程式只在 CPU 上驗證過正確性；GPU 實測的腳本已經寫好，見 `README.md`。
> 圖例：**↓** = 越低越好、**↑** = 越高越好；▼/▲ = 相對基準的降／升；🟢 = 變好、🔴 = 變差。

## 證據等級（全文標注）

| 標記 | 意義 |
|---|---|
| 【實測】 | 引用 repo 內既有的量測結果檔（會註明檔名），或本 thread 在 CPU 上實際執行的結果 |
| 【估算】 | 由實測數字加上明確的計算得出（會列出算式），還沒有在 GPU 上驗證 |
| 【推論】 | 從程式碼或資料相依關係推得的結論，不需要量測，但可能有遺漏 |
| 【假說】 | 有道理但沒有證據支持，需要實驗確認 |

---

## 0　TL;DR

| # | 方向 | 結論 | 預期收益 | 狀態 |
|---|---|---|---|---|
| 1 | **Code2Wav 是首包延遲（TTFA）的最大單項** | 【實測】TTFA@4f 約 32 ms 中，Code2Wav 解 4 個 frame 就花 12–14 ms（38–41%），幾乎全是 eager 的固定開銷（約 1000 個 op） | 【估算】TTFA 28 → 16–17 ms（首包 4 frame，▼40%🟢）或 → 9–10 ms（首包 1 frame，▼65%🟢） | ✅ 原型完成：exact stateful streaming decoder + CUDA Graph（CPU 等價測試 55 項）；GPU 腳本已備妥 |
| 2 | **每 frame 的 host 同步（`finished.all().item()`）** | 【推論】kopt profile 的 0.47 ms「host gap」是在 profiler 下量的，真實值介於 **0.13–0.47 ms/frame** | 【估算】2.35 → 1.88–2.22 ms/frame（▼5–20%🟢），只需改 decode loop | ✅ 原型完成（lagged EOS）；frames 與 codes 和原 loop 逐 bit 相同（CPU mock 測試） |
| 3 | **Streaming 生成 + Code2Wav 放 side stream** | 【推論】repo 沒有 streaming 生成（官方 docstring 也這樣寫）；Code2Wav 和 Talker／CP 沒有資料相依，可以並行 | 【估算】streaming 時 Code2Wav 約 0.25–0.4 ms/frame，可被部分隱藏 | ✅ 原型完成；overlap 是否拖慢生成要實測 |
| 4 | **Batch 服務的瓶頸會轉移到 Code2Wav** | 【實測，4090 BF16】Code2Wav 佔 e2e 的比例從 bs1 的 3.7% 升到 bs16 的 24.0% | 【推論】kopt 的 Tensor Core W4 GEMV 一個 mma 有 8 個 token 欄位，batch ≤ 8 幾乎免費；屆時 Code2Wav 約佔 35–40% | 📝 只有分析 |
| 5 | **CP 的 Jacobi／speculative 平行解碼** | 【推論】kopt 的 TC GEMV 一次 M=16 pass 的成本約等於一步 M=1，損益兩平約需 ≤ 12 pass（原本 15 步） | 取決於收斂速度【假說】，RVQ 相依很強，預期偏悲觀 | 🔬 探針腳本已備妥（go／no-go） |
| 6 | **CP 第 0 層 qkv 查表（LUT）** | 【推論】第 0 層的 q／k／v 只由（step j、code c）決定，可以預先算好 | 【估算】約 60–75 µs/frame（約 3%），多用約 252 MB 顯存，精度反而比 W4 好 | 📝 只有分析 |
| 7 | Talker／CP 跨 frame pipeline | 【推論】**不可行**：Talker 第 k+1 步的輸入是 frame k 全部 16 個 code 的 embedding 總和，再經過 RMSNorm | — | ❌ 負面 |

**建議優先序**：先做 2（改動最小，收益最確定），再做 1＋3（TTFA 與 streaming 能力），然後用 5 的探針決定要不要投資 CP 平行解碼，最後依服務需求做 4。

---

## 1　Code2Wav：TTFA 與 streaming 的新瓶頸

### 1.1　量測事實

出處：`benchmarks/quant_lab/results/e2e_lab_qad.json`（RTX 5070 Ti，`cp4qad+h8+T8`，7 trials 中位數）。e2e_lab 的 TTFA proxy 定義是：生成 4 個 frame（`max_new_tokens=5`），再用 `speech_tokenizer.decode` 整段解碼。

| 句子 | TTFA@4f ms ↓ | 其中生成 ms | 其中 Code2Wav ms | Code2Wav 佔 TTFA | 整句 decode ms（frames） |
|---|---:|---:|---:|---:|---:|
| short | 31.8 | 19.7 | 12.1 | 38% | 18.0（37） |
| medium | 34.4 | 20.2 | 14.2 | 41% | 44.5（145） |
| long | 32.5 | 20.2 | 12.3 | 38% | 90.6（312，兩個 300-frame chunk） |

【估算】Code2Wav 每次呼叫的成本約等於「**固定約 11 ms + 每 frame 0.18–0.25 ms**」（由 4／37／145 frames 三點擬合）。

### 1.2　固定開銷從哪來

【實測，CPU】`c2w_cost_model.py`（預設 config，`codebook_dim` 512）：

| 項目 | 數值 |
|---|---:|
| 參數量 | 195.1 M |
| 計算量 | 2.56 GMAC = **5.12 GFLOP / frame**（每秒音訊 12.5 frames） |
| 每次 decode 的 eager op 數（N = 1／5／30 frames） | 988／1024／1024 |
| 計算量分佈 | decoder block 1–4（400 Hz–24 kHz 的 conv）91%、pre_transformer 4.3%、upsample ConvNeXt 2.2% |

【推論】每次呼叫約 1000 個 op，乘上每個 op 的 Python dispatch 與 launch（約 10 µs）就是約 10 ms，與 1.1 的固定 11 ms 一致。對小 chunk 來說，Code2Wav 是 **launch-bound，不是 compute-bound**；這和 CP 先前的診斷（小 kernel 串接）是同一種病。

> 注意：真實 checkpoint 的 `decoder_config` 可能和設定檔預設值不同。`c2w_cost_model.py <speech_tokenizer/config.json>` 可以用真實 config 重算；GPU 上的實際值以 `bench_c2w.py` 為準。

### 1.3　Code2Wav 是可以 exact streaming 的【推論 + CPU 實測驗證】

逐一檢查 decoder 的每個 op：

| 元件 | 因果性 | streaming 需要保存的 state |
|---|---|---|
| `CausalConvNet`（stride 1，只補左邊） | 因果 | 最後 `k_eff − 1` 個輸入 sample |
| `CausalTransConvNet`（kernel k、stride s、右邊裁掉 k − s） | 裁切後完全因果，沒有 lookahead | 最後 `ceil(k/s) − 1` 個輸入 frame（decoder block 是 1，upsample 是 0） |
| SnakeBeta、LayerNorm、Linear、RMSNorm | 逐點運算 | 無 |
| pre_transformer（sliding window 72，causal） | 因果 | K/V window（最後 71 個 frame）與絕對 RoPE position |

因此 `stream_c2w.StreamingCode2Wav` 每次只需餵入新的 N 個 frame，輸出就**等於一次完整 forward 的對應 sample**（數值誤差等級）。

【實測，CPU】`tests/test_stream_c2w.py`（隨機權重，fp64，含 full-size config）：

| 檢查 | 結果 |
|---|---|
| conv stack streaming vs 完整 forward（chunk 1、2、7、`[3,1,4]`、`[5,2,9,1]`） | 相對誤差 < 1e-9（純 fp64） |
| transformer streaming vs 完整 forward（window 會滑動） | < 1e-6（差異來自 HF 固定用 fp32 算 RoPE 與 softmax） |
| 不同 chunk 排程之間 | < 1e-10（RoPE 用固定表，輸出與排程無關） |
| **repo 的 `chunked_decode`（left context）vs 完整 forward** | **相對誤差 0.23**（context 被截斷、position 重設）→ 它不是 exact |
| full-size config（195 M） | 通過 |

補充：fp32 下隨機權重 + SnakeBeta 會把 round-off 放大到 1e-2 等級。已用 fp64 確認這是數值放大，不是邏輯錯誤（同一比較在 fp64 只有約 1e-11），所以測試全部採用 fp64。真實權重在 bf16 下的 SNR 由 `bench_c2w.py` 量測。

### 1.4　Streaming 每步的成本【估算】

- 原型每步約 780 個 op。SnakeBeta 的 `exp(alpha)`、`exp(beta)` 已經預先算好（`snake="precompute"`，與原模組 bit-exact），每個 Snake 從約 10 個 kernel 降到 5 個；`snake="compile"` 會再融合成 1 個。
- 以 GPU kernel 計約 550–650 個。用 CUDA Graph 時每個 node 約 1.5–2.5 µs，所以 **小 N 時每步約 0.9–1.5 ms**（latency 下限）；大 N 時趨近每 frame 0.2 ms 的計算量。

### 1.5　TTFA 預估（以 kopt 2.35 ms/frame 為基準）【估算】

非 frame 部分（host 準備文字與 embedding、Talker prefill）：由 1.1 推得 `first_gen − 4 × ms/frame` ≈ 5.9–6.7 ms。

| 情境 | 算式 | TTFA ms ↓ |
|---|---|---:|
| 目前 proxy（生成 4 frame 後再整段 decode） | 6.4 + 4 × 2.35 + 12.3 | 約 28 — |
| streaming，首包 4 frame | 6.4 + 9.4 + 1.0–1.6 | 約 16.8–17.4 ▼39%🟢 |
| streaming，首包 2 frame | 6.4 + 4.7 + 1.0–1.4 | 約 12.1–12.5 ▼56%🟢 |
| streaming，首包 1 frame | 6.4 + 2.35 + 0.9–1.3 | 約 9.7–10.1 ▼65%🟢 |

首包縮到 1–2 frame 後，**剩下的大頭變成約 6 ms 的 host 準備與 prefill**。下一步可以用 CUDA Graph 包 prefill（固定長度 bucket），並快取固定的 role／speaker 前綴 KV【假說，未評估】。`bench_stream_e2e.py` 會分別記錄 `host_pre_ms` 與 `prefill_ms`。

---

## 2　每 frame 的 host 同步

### 2.1　現象

`FastTalkerGenerator.generate` 每個 frame 都執行一次 `if st["finished"].all().item(): break` 再 `graph.replay()`。host 必須等 GPU 做完 frame k，下一個 graph 才能 launch，所以 GPU 每個 frame 都會有一段空窗（wake-up、Python、`cudaGraphLaunch` 約 600 個 node）。

### 2.2　大小：kopt profile 的 0.47 ms 需要修正解讀【推論】

kopt `results/prof_final.json`【實測】：wall 2.351 ms/frame（無 profiler）；profiler 下 span 2.698 ms/frame，其中 > 5 µs 的 gap 共 0.470 ms/frame，最大一項是「DtoH memcpy → 下一個 kernel」每 frame 平均 369 µs。

- profiler 本身讓 span 多了約 0.35 ms/frame（2.698 vs 2.351），所以 **0.47 ms 被 CUPTI 放大了**，不能直接當成可回收的時間。
- 無 profiler 時，wall = GPU 時間 + host gap。GPU 時間 ≤ 2.698 − 0.470 = 2.228 ms，所以 **host gap ≥ 2.351 − 2.228 = 0.12 ms**；上界則是 0.47 ms。
- 【估算】可回收 0.12–0.47 ms/frame，也就是 **2.35 → 1.88–2.23 ms/frame（▼5–20%🟢）**。

### 2.3　做法（`stream_generate.py`，`sync="lag"`）

把 `finished.all()` 以 non-blocking 方式複製到 pinned memory 並 record event，然後 **晚 `lag` 個 frame 才讀取**。這樣 host 一直保持 GPU queue 裡有 `lag` 個 frame。代價是 EOS 之後最多多算 `lag` 個 frame：多算的部分會被裁掉，回傳的 frame 數與 codes 和原 loop 相同；最後一個音訊包則晚 `lag × 2.35 ms` 才確認。

【實測，CPU mock】`tests/test_stream_generate.py` 以 repo 原本的 `FastTalkerGenerator.generate` 作為 reference，對 EOS 在第 1／7／13 frame 或不出現、lag 1／3、chunk 排程 3 種的組合（36 種）驗證：**codes 與 hiddens 逐 bit 相同**，串流出的 wav 等於整段 streaming decode（< 1e-9）。

另一個做法是把多個 frame 錄成一個 graph，或用 CUDA 12.4 的 conditional（while）node 把 EOS 判斷移到 device（kopt README 的「下一步」）。lagged EOS 是其中最便宜的版本，先量它就能知道上限。

---

## 3　Streaming 生成 + side-stream overlap

【推論】repo 只能先生成整段 codes 再解碼（`qwen3_tts_model.py` 的 docstring：「rather than enabling true streaming input or streaming generation」）。`StreamingRunner` 補上這個能力：

1. 每 `chunk` 個 frame（首包為 `first_chunk`），在 main stream record event，side stream 等這個 event 後 replay Code2Wav graph（每個 chunk size 各一個 graph）。
2. EOS 之後的 frame 的 codebook 0 是 EOS id（≥ 2048），餵給 decoder 前先換成 0；因為 decoder 是因果的，這不影響前面的 sample，最後依實際 frame 數裁切。
3. 最後不足一個 chunk 的部分補齊成 `chunk` 再裁切，所以只需要固定幾個 graph。

【假說】Talker／CP 是 latency-bound（每個 kernel 只有少量 block，occupancy 8–78%），Code2Wav 是 conv／GEMM，兩者並行可以互補。但 side stream 會和 latency-critical 的 Talker／CP 搶 SM 與 L2（CP 的 W4 stack 42 MiB 幾乎塞滿 48 MiB L2，Code2Wav 的 195 M 參數可能把它擠出去）。**這可能讓生成每 frame 變慢**，所以 bench 同時跑 `_ov`（overlap）與 `_ser`（同 stream），比較 `gen_ms_per_frame` 與最後音訊時間。

---

## 4　Batch > 1 服務：瓶頸轉移

【實測，4090 BF16】`benchmarks/results/batch_fast_bs*.json`（團隊早期資料）：

| batch | 生成 s | Code2Wav s | Code2Wav 佔比 ↓ | audio 秒 / wall 秒 ↑ |
|---:|---:|---:|---:|---:|
| 1 | 0.962 | 0.037 | 3.7% | 12.1 |
| 4 | 1.188 | 0.119 | 9.1% | 37.6 |
| 8 | 1.286 | 0.242 | 15.8% | 63.3 |
| 16 | 1.466 | 0.464 | 24.0% | 100.5 |

- 【推論】生成的每步時間幾乎不隨 batch 增加（GEMV 是 weight-bound），Code2Wav 則線性增加（compute-bound conv），所以 batch 越大，Code2Wav 越重要。
- 【推論】目前量化路徑只服務 batch 1：quant_lab 的 `F.linear` shim 只攔截 `x.numel() == k`（單 row），batch > 1 會 fallback 回 BF16 GEMM。kopt P6 的 Tensor Core W4 GEMV 用 `mma.m16n8k16`，**weight 放在 A（16 個 output row），token 放在 B 的 8 個欄位**，目前只用 1–2 欄（`MT` = 1 或 2）。把 `MT` 擴到 8，就能以幾乎相同的 kernel 時間服務 batch 8（weight 讀取與 dequant 不變，mma 指令數不變）。
- 【估算】batch 8 時 Talker+CP 每步約 1.2–1.5 × 2.35 ≈ 2.8–3.5 ms（attention、sampling、KV 隨 batch 增加）；Code2Wav 約 8 × 0.19–0.25 ≈ 1.5–2.0 ms，**佔 GPU 時間的 35–40%**。屆時 Code2Wav 的計算效率（cuDNN／channels-last、Snake 融合、FP8 conv、TensorRT）會成為吞吐的首要目標。

---

## 5　CP 的 Jacobi／speculative 平行解碼（go／no-go 探針）

### 5.1　原理【推論】

CP 每個 frame 跑 15 個序列步驟（M = 1）。如果把 15 個 code 的位置都填入猜測值，一次 causal pass（M = 16）就能得到 15 個位置的 logits。用**固定的 noise**（repo 本來就用 exponential race／Gumbel-max 取樣）重新取樣並迭代，Jacobi iteration 會收斂到**和序列取樣完全相同的結果**（同分佈、無近似），最多 15 個 pass。第 t 個 pass 後，前 t 個位置一定正確；更早收斂的條件是「前綴錯了，取樣結果仍然不變」。

### 5.2　成本模型

- 【推論】kopt P6 的 TC W4 GEMV：16 個 token 只需要 2 個 mma 欄位群，weight 讀取與 dequant 不變。一個 M = 16 的 pass，GEMV 部分約等於一步 M = 1；多出的是 16 個 query 的 attention（KV ≤ 17，很小）以及 15 個 head。15 個 W8 head 共 30 MB，若每個 pass 只算尚未收斂的位置，可以再省。
- 【估算】一個 pass ≈ 1.0–1.3 個 CP 步驟，損益兩平約需平均 **≤ 11–12 個 pass**；要有顯著收益（CP 時間 ▼30% 以上）則需要 **≤ 7–8 個 pass**。
- 若用 BF16 cuBLAS（現有 HF 模組）跑 M = 16，每個 pass 要讀 157 MB 權重，損益兩平只剩約 5–6 個 pass。

### 5.3　先驗判斷【假說】

RVQ 的第 j 個 code 量化的是前 j − 1 個 code 留下的殘差，**條件相依很強**；在 temperature 0.9、top-k 50 的取樣下，前綴錯誤時取樣結果不變的機率不高。預期平均需要 10–14 個 pass，**偏向 no-go**。但這只需一次量測就能決定，成本很低。

### 5.4　探針（`cp_parallel_probe.py`）

用真實的 Talker hidden 與 codes，以 `talker.forward_sub_talker_finetune`（一次處理 16 個位置）跑 Jacobi，記錄：

- 收斂所需 pass 數（平均、p50、p90、直方圖），分取樣與 greedy、初始猜測為 0 或前一個 frame 的 codes；
- speculative 觀點下，以前一個 frame 為 draft 時的「接受前綴長度」；
- BF16 一個 M = 16 pass 的 graph 時間，以及在 `ARCH_CP_STEP_US`（預設 90 µs = 2.35 ms × 約 58% CP 佔比 ÷ 15）下的損益兩平 pass 數。

判斷標準：取樣模式下平均 pass ≤ 7 才值得寫 kernel（kopt TC GEMV 的 MT 擴到 16、CP attention 改成 16 個 query）。

---

## 6　CP 第 0 層 qkv 查表（LUT）【推論 + 估算】

CP 第 j 步輸入的新 token 是 `proj(embedding_j(c))`，position 固定為 j + 1。第 0 層的 `RMSNorm → qkv → q/k-norm → RoPE` 只由（j、c）決定，可以預先算成表：

- 大小：15 步 × 2048 code × 4096（q 2048 + k 1024 + v 1024）× 2 B ≈ **252 MB**（只存 k、v 則約 126 MB，但 q 也需要）。第 0 步另需 talker embedding（3072 個 code，position 1）。
- 每步省下第 0 層的 1 次 qkv GEMV 加上 norm／rope 的 prologue，改成讀一列 8 KB。
- 【估算】kopt 下 qkv GEMV 約 4–5 µs（PDL 重疊後的有效值），15 步合計約 **60–75 µs/frame（約 3%）**。
- 精度：表用 BF16 原權重計算，**比 W4 更準**。
- 風險：低；但要改 kopt 的 step kernel，所以留給本機線。對 0.6B 的 16 GB 卡，顯存成本可以接受。

---

## 7　負面或暫緩

| 方向 | 結論 | 依據 |
|---|---|---|
| Talker 與 CP 跨 frame pipeline／multi-stream | ❌ 單一請求內不可行 | 【推論】Talker 第 k+1 步的輸入 = frame k 全部 16 個 code 的 embedding 總和 + 文字，再經過 RMSNorm；CP 第 k 個 frame 又需要 Talker 第 k 步的 hidden，相依鏈是嚴格序列 |
| Talker 權重預取到 L2 | ❌ | 【實測，前人】Talker W8 約 424 MiB ≫ 48 MiB L2；CP 的 L2 hint 與 persisting 都沒有收益（`CP_BOTTLENECK_PROFILING_zh-TW.md`） |
| CP 層數蒸餾（5 → 3 層）、只預測前 k 個 residual code | ⏸ 暫緩 | 【假說】需要訓練與品質評估。CP 時間約與層數成正比，3 層約 ▼40% CP；少預測 code 會改變 Talker 的輸入分佈，風險高 |
| 文字串流模式（`non_streaming_mode=False`） | 🔬 待量 | 【推論】prefill 只含第一個文字 token，可能縮短 TTFA 的 prefill 部分；bench 以 `ARCH_NONSTREAM=0` 量測 |

---

## 8　實驗計畫（本機 GPU，按順序）

| 步驟 | 指令（在 `benchmarks/arch_lab/`） | 判斷標準 |
|---|---|---|
| 1 | `./run.sh python bench_c2w.py results/bench_c2w.json` | streaming vs bf16 完整 forward 的 SNR 應 ≥ bf16 對 fp32 的 noise floor − 3 dB；graph 版小 N 的每步時間 ≤ 1.5 ms |
| 2 | `ARCH_VARIANTS=ref,gen_item,gen_lag ./run.sh python bench_stream_e2e.py results/sync.json 'koptT:KOPT_GEMV=v128;KOPT_NW=8;KOPT_PDL=1;KOPT_SAMPLE=cuda;KOPT_STEP0=1;KOPT_TC=1'` | `gen_item` ≈ ref（loop 等價）；`gen_lag` 的 ms/frame 下降幅度即 host gap；codes==ref 應為 7/7 |
| 3 | `./run.sh python bench_stream_e2e.py results/stream.json '<同上 koptT>'` | TTFA（s1x4／s2x8／s4x4）vs ref proxy；`_ov` vs `_ser` 的 gen ms/frame（overlap 是否干擾） |
| 4 | `./run.sh python cp_parallel_probe.py results/cp_parallel_probe.json` | 取樣模式平均 pass ≤ 7 → go，否則 no-go |
| 5 | 視 1–3 結果：把 lagged EOS 併入 kopt／fast path 的 decode loop；把 Code2Wav graph 接到 demo／serving | — |

所有 run 都經過 `run.sh` 取得同一把 GPU 鎖（`../.gpu_lock`），不會和 kopt 線互相干擾計時。
