# 架構層級優化機會分析（Qwen3-TTS-12Hz-0.6B，`cp-opt` @ `509f9d3` 之上）

> 日期：2026-12-14 · 硬體目標：RTX 5070 Ti（sm_120）· 基準：kopt_lab 全開（`koptT`，**2.350 ms/frame**，batch 1，CUDA Graph）
> 本文件由雲端 thread 產出（雲端沒有 GPU）。**第一輪本機 GPU 實測（2026-12-14，RTX 5070 Ti）已回填**，原始輸出在 `results/`（`bench_c2w.json`、`sync.json`、`run1_*.log`）。streaming e2e（§3）與 M = 16 pass 計時（§5）的第一輪因 graph capture 錯誤失敗，已修正，待重跑。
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

| # | 方向 | 結論 | 收益 | 狀態 |
|---|---|---|---|---|
| 1 | **Code2Wav 是首包延遲（TTFA）的最大單項** | 【實測】kopt 下 TTFA proxy 29.3–29.7 ms，其中 Code2Wav 解 4 個 frame 就花 13.2 ms（45%），幾乎全是 eager 約 1000 個 op 的固定開銷 | 【實測】解 4 frame：12.5 → **3.0 ms（▼76%🟢）**；解 1 frame：12.7 → 2.2 ms（▼82%🟢）。SNR 與 bf16 完整 forward 相同（33.4–33.9 vs 33.5 dB）。【估算】TTFA 29.3 → 18.8 ms（首包 4 frame，▼36%🟢）或 → 11.1 ms（首包 1 frame，▼62%🟢） | ✅ decoder 已實測；e2e streaming 待重跑 |
| 2 | 每 frame 的 host 同步（`finished.all().item()`） | 【實測】lagged EOS 只讓生成快 **0.8%**（2.321 → 2.302 ms/frame），真實 host gap 約 **20 µs/frame**。kopt profile 的「0.47 ms host gap」是 profiler 造成的假象 | 可忽略；codes 14/14 與原 loop 相同 | ❌ 負面結果（已修正先前的估算） |
| 3 | Streaming 生成 + Code2Wav 放 side stream | 【推論】repo 沒有 streaming 生成；Code2Wav 與 Talker／CP 沒有資料相依 | 【實測】streaming 的 Code2Wav 成本：chunk 4 為 0.74 ms/frame，chunk 16 為 0.33 ms/frame（生成約 2.31 ms/frame，若不 overlap 會多 14–32%） | ⏳ e2e 待重跑 |
| 4 | Batch > 1 服務的瓶頸會轉移到 Code2Wav | 【實測，4090 BF16】Code2Wav 佔 e2e 的比例從 bs1 的 3.7% 升到 bs16 的 24.0% | 【推論】kopt 的 TC W4 GEMV 一個 mma 有 8 個 token 欄位，batch ≤ 8 幾乎免費；屆時 Code2Wav 約佔 35–40% | 📝 只有分析 |
| 5 | CP 的 Jacobi／speculative 平行解碼 | 【實測】固定 noise 的 Jacobi 平均要 **10.06 個 pass**（p90 12；greedy 11.3）才收斂，而序列解碼是 15 步；以前一個 frame 當 draft，接受前綴只有 0.05 | 【估算】即使一個 M = 16 pass 和一步一樣便宜，CP 最多也只省約 27–33%；實際約 5–25%，而且需要改寫 GEMV、attention 與 heads → **no-go（暫不投資）** | ✅ 統計已實測；pass 計時待重跑 |
| 6 | CP 第 0 層 qkv 查表（LUT） | 【推論】第 0 層的 q／k／v 只由（step j、code c）決定，可以預先算好 | 【估算】約 60–75 µs/frame（約 3%），多用約 252 MB 顯存，精度反而比 W4 好 | 📝 只有分析 |
| 7 | Talker／CP 跨 frame pipeline | 【推論】**不可行**：Talker 第 k+1 步的輸入是 frame k 全部 16 個 code 的 embedding 總和，再經過 RMSNorm | — | ❌ 負面 |

**更新後的優先序**：（1）用 streaming Code2Wav 做首包與串流，首包 1–2 frame，之後 chunk 8–16；（2）TTFA 剩下的大頭是 **Talker prefill 4.97 ms 與 host 準備 1.56 ms**【實測】，下一步做 prefill 的 CUDA Graph 或前綴 KV 快取；（3）若要服務多人，做 batch（MT = 8）並同時把 Code2Wav 的計算效率提上來。Host sync 與 CP Jacobi 不再投資。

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

### 1.4　Streaming 每步的成本【實測】

`results/bench_c2w.json`（RTX 5070 Ti，bf16，decoder attention 為 SDPA，median of 30，ms ↓）：

| N（frames） | api `decode()` | naive（left ctx 25） | streaming eager | graph（Snake 原模組） | graph（precompute） | **graph（compile）** | compile 每 frame |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12.71 | 15.00 | 7.13 | 2.60 | 2.46 | **2.27** ▼82%🟢 | 2.27 |
| 2 | 12.50 | 14.50 | 7.73 | 3.09 | 2.95 | **2.78** ▼78%🟢 | 1.39 |
| 4 | 12.53 | 14.73 | 7.38 | 3.41 | 3.26 | **3.02** ▼76%🟢 | 0.76 |
| 8 | 13.43 | 15.39 | 7.75 | 4.02 | 3.84 | **3.54** ▼74%🟢 | 0.44 |
| 16 | 14.09 | 16.47 | 9.08 | 5.52 | 5.35 | **5.31** ▼62%🟢 | 0.33 |

（▼ 相對同一列的 api。整句 145 frames 的 api decode 為 43.8 ms。）

| 正確性（真實權重、真實 codes，SNR dB ↑，對 fp32 完整 forward） | SNR |
|---|---:|
| bf16 完整 forward（**noise floor**） | 33.53 |
| repo `decode()`（bf16） | 33.53 |
| streaming，chunk `[1]`／`[4]`／`[1,4]`／`[2,8,3]` | 33.40／33.53／33.39／33.93 |
| streaming，compile 版 Snake，chunk `[4]` | 34.41 |

- streaming 的誤差就是 bf16 本身的誤差（和官方 bf16 路徑一樣），**沒有引入額外誤差**。
- 【實測 vs 估算】小 N 時每步約 2.2–2.5 ms，比原先估的 0.9–1.5 ms 慢。等效每個 graph node 約 4 µs，所以下一步應該再減少 node 數【假說】：例如 torch.compile 整個 step、conv 前後的 pad／cat 融合、channels-last 的 cuDNN conv。
- naive（left context 25）比 api 還慢：每次都重算 25 frame 的 context。

### 1.5　TTFA 預估（kopt，組成項皆為實測）【估算】

組成項【實測】：host 準備 1.56 ms、Talker prefill 4.97 ms、生成 2.31 ms/frame（`sync.json`，medium）、Code2Wav graph（compile）N = 1／2／4 為 2.27／2.78／3.02 ms。目前 proxy【實測】：29.3（medium）／29.7（long）ms，其中生成 15.9–16.4 ms、decode 13.2 ms。

| 情境 | 算式 | TTFA ms ↓ |
|---|---|---:|
| 目前 proxy（生成 4 frame 後整段 decode） | 實測 | 29.3 — |
| streaming，首包 4 frame | 1.56 + 4.97 + 4 × 2.31 + 3.02 | 18.8 ▼36%🟢 |
| streaming，首包 2 frame | 1.56 + 4.97 + 2 × 2.31 + 2.78 | 13.9 ▼53%🟢 |
| streaming，首包 1 frame | 1.56 + 4.97 + 2.31 + 2.27 | 11.1 ▼62%🟢 |

首包縮到 1–2 frame 後，**最大項變成 Talker prefill（4.97 ms）**。它目前是 BF16、eager、逐層執行。可行的下一步【假說】：以固定長度 bucket 用 CUDA Graph 包 prefill；快取固定的 role／speaker 前綴 KV；或改用 `non_streaming_mode=False`，讓 prefill 只含第一個文字 token（bench 用 `ARCH_NONSTREAM=0`）。

---

## 2　每 frame 的 host 同步（負面結果）

### 2.1　現象

`FastTalkerGenerator.generate` 每個 frame 都執行 `if st["finished"].all().item(): break` 再 `graph.replay()`，host 必須等 GPU 做完 frame k，才能 launch 下一個 graph。kopt 的 `results/prof_final.json`【實測】在 profiler 下記錄到每 frame 0.470 ms 的大 gap，最大一項是「DtoH memcpy → 下一個 kernel」平均 369 µs，kopt README 也據此把 host 同步列為下一步。

### 2.2　做法（`stream_generate.py`，`sync="lag"`）

把 `finished.all()` 以 non-blocking 方式複製到 pinned memory 並 record event，**晚 `lag` 個 frame 才讀取**，讓 host 持續保持 GPU queue 有 `lag` 個 frame。EOS 之後多算的 frame 會被裁掉，codes 與原 loop 相同。

### 2.3　實測結果

`results/sync.json`（kopt 全開，7 trials × 2 rounds，lag 2）：

| 變體 | medium ms/frame ↓ | long ms/frame ↓ | codes == ref |
|---|---:|---:|---|
| 原 loop 的等價版（`gen_item`） | 2.321 — | 2.413 — | 14/14 |
| lagged EOS（`gen_lag`） | 2.302 ▼0.8% | 2.394 ▼0.8% | 14/14 |

- 真實的 host 同步成本約 **0.02 ms/frame**，不是 0.47 ms。
- 我先前用「profiler 下的 span − gap」推出的下限（0.12 ms）也是錯的：profiler 不只製造 gap，也拉長了 kernel 本身，所以那個下限不成立。
- **結論**：kopt profile 的 0.47 ms 大 gap 是 CUPTI 的假象。把 EOS 判斷或 Talker→CP 交界移到 device，也只能回收約 1%，**不值得投資**。之後估算 gap 時，應以「無 profiler 的 wall」對比「graph 連續 replay 的 GPU 時間」為準。
- `gen_lag` 的 wall 沒有變短，因為 EOS 之後多算了 2 個 frame（`frames_computed` 147 vs 145）。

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

RVQ 的第 j 個 code 量化的是前 j − 1 個 code 留下的殘差，條件相依很強，預期需要 10–14 個 pass。

### 5.4　探針（`cp_parallel_probe.py`）

用真實的 Talker hidden 與 codes（6 句 × 2 seeds，共 1041 frames），以 `talker.forward_sub_talker_finetune`（一次處理 16 個位置）跑 Jacobi。

### 5.5　實測結果（`results/run1_4_cp_parallel_probe.log`）

| 取樣／初始猜測 | 收斂 pass 平均 ↓ | p50 | p90 | 含確認 pass | speculative 接受前綴 ↑ |
|---|---:|---:|---:|---:|---:|
| sample（T 0.9、top-k 50）／0 | **10.06** | 10 | 12 | 11.06 | 0.00 |
| sample／前一個 frame | 9.98 | 10 | 12 | 10.98 | 0.05 |
| greedy／0 | 11.34 | 11 | 14 | 12.34 | 0.00 |
| greedy／前一個 frame | 11.32 | 11 | 13 | 12.32 | 0.07 |
| sanity：以正確答案為初始值 | 1.00 | 1 | 1 | 1.00 | 15.0 |

- 前一個 frame 的 codes 幾乎沒有用處（接受前綴 0.05）：相鄰 frame 的 residual code 幾乎不相關，**用前一個 frame 當 draft 的 speculative decoding 不可行**。
- Jacobi 平均 10 個 pass（需要確認收斂時是 11 個），對比 15 步。【估算】CP 時間比 = 11 ×（1.0–1.3）÷ 15 = 0.73–0.95，**最多省約 5–27% 的 CP（約 0.07–0.37 ms/frame）**，而且要改寫 TC GEMV（MT = 16）、16 個 query 的 CP attention，以及按位置計算的 heads。
- **判斷：no-go**（標準是平均 ≤ 7 個 pass）。要突破這個上限，需要一個學過的 draft，例如蒸餾一個只看 Talker hidden 就平行預測 15 個 code 的小 head；這需要訓練，屬於另一個研究題目。
- M = 16 pass 的 GPU 計時第一輪失敗（HF flash-attention wrapper 在 host 端同步，無法 capture）。已改成 SDPA 再 capture，失敗時退回 eager 計時；不影響上面的結論。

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

## 8　實驗紀錄與後續

| 步驟 | 指令（在 `benchmarks/arch_lab/`） | 狀態／結果 |
|---|---|---|
| 0 | `./run.sh python -m pytest -q tests/` | ✅ 54 passed、1 skipped |
| 1 | `./run.sh python bench_c2w.py results/bench_c2w.json` | ✅ §1.4 |
| 2 | `ARCH_VARIANTS=ref,gen_item,gen_lag ./run.sh python bench_stream_e2e.py results/sync.json "$KOPT"` | ✅ §2.3（負面結果） |
| 3 | `ARCH_SNAKE=compile ARCH_VARIANTS=ref,s1x4_ov,s1x4_ser,s2x8_ov,s1x16_ov ./run.sh python bench_stream_e2e.py results/stream.json "$KOPT"` | ⏳ 第一輪 GraphedStep capture 錯誤（inference tensor），已修正，待重跑 |
| 4 | `JAC_SKIP_STATS=1 ./run.sh python cp_parallel_probe.py results/cp_parallel_probe_timing.json` | ✅ 統計（§5.5）；⏳ 計時待重跑 |

`KOPT='koptT:KOPT_GEMV=v128;KOPT_NW=8;KOPT_PDL=1;KOPT_SAMPLE=cuda;KOPT_STEP0=1;KOPT_TC=1'`。所有 run 都經過 `run.sh` 取得同一把 GPU 鎖（`../.gpu_lock`）。

步驟 3 的判斷標準：（a）TTFA 是否接近 §1.5 的估算；（b）`_ov` 與 `_ser` 的 `gen_ms_per_frame` 和 `last_audio_ms`，看 overlap 是否拖慢生成；（c）codes == ref 應為全部。
