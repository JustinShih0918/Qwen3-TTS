# 降低 TTFA：Talker prefill 與 host 準備（`exp/prefill-ttfa`，基於 `exp/arch-opportunities` @ `cc15340`）

> 日期：2026-12-14 · 硬體目標：RTX 5070 Ti（sm_120）· 路徑：kopt 全開（`koptT`，2.35 ms/frame），batch 1，arch_lab 的 streaming Code2Wav + side stream
> 本文件由雲端 thread 產出（雲端沒有 GPU）；**GPU 正確性與效能已由本機跑完（`run_all.sh`，結果在 `results/`）**，§0、§3.2、§4 是實測，§1 的拆解與 §7 的未做方向仍是【推論】或【估算】。
> 圖例：**↓** = 越低越好、**↑** = 越高越好；▼／▲ = 相對基準下降／上升；🟢 = 變好、🔴 = 變差。

## 證據等級

| 標記 | 意義 |
|---|---|
| 【實測】 | 引用既有量測檔，或本 thread 在 CPU 上實際執行的結果（會註明來源） |
| 【估算】 | 由實測數字加上明確算式得出，尚未在 GPU 上驗證 |
| 【推論】 | 從程式碼或資料相依關係推得，可能有遺漏 |
| 【待測】 | 腳本已備好，等本機 GPU 回填 |

---

## 0　TL;DR

| # | 方向 | 結論 | 預期收益 | 狀態 |
|---|---|---|---|---|
| 1 | **Talker prefill 進 CUDA Graph**（exact length 或 length bucket） | 【推論】目前 prefill 是 **host-bound**：約 260 個 kernel 由 Python 逐個 launch，每層約 175 µs，28 層剛好是實測的約 5 ms；GPU 真正需要的時間受 weight 讀取限制，下限約 1 ms | 【實測】prefill（e2e）medium 4.86 → **2.35 ms**（▼52% 🟢）、long 5.32 → **2.90 ms**（▼45% 🟢）；micro：L ≤ 128 時 4.5–5.0 → 2.0–2.9 ms | ✅ 已驗證：exact 與 bucket 16 在 fast／kopt 都與原版 **逐 bit 相同** |
| 2 | **host 準備 cache**（prompt builder） | 【推論】generate 進入點到 Talker 之間的 1.47–1.58 ms 全是 Python 與約 60 個小 op（4 次 `text_projection`、5 次 `torch.tensor(..., device=cuda)` 同步 H2D、`nonzero` 同步、1023 個元素的 suppress list）；其中與文字無關的部分全部可以 cache | 【實測】host_pre medium 1.52 → **0.39 ms**、long 1.55 → **0.36 ms**（▼74–77% 🟢） | ✅ codes 與 base 相同（14/14、sweep 24/24） |
| 3 | prefix K/V 重用（role + instruct + language + speaker 這段） | 【推論】custom voice 的前綴只有約 9 列，總 prompt 約 45–100 列；prefill 受 weight 讀取限制，少算 9 列幾乎省不到時間。**【實測】GPU 第一次驗證：它不是 bit-identical**（見 §3.2）：剩餘列的 GEMM 變成不同的 M，K/V 最大相對誤差 2.7e-2，greedy codes 在 8 個 frame 內分歧 | 【實測】medium 約再省 0.3 ms、long 沒有（2.90 → 2.95）；codes 與 base 不同（medium 2/14、sweep 0/24） | ❌ **預設關閉、不建議使用** |
| 4 | tokenizer cache | 【推論】HF tokenizer 在 `generate` 之前、不在 TTFA 的既有定義內；只有重複文字才命中 | 【實測】`tokenize_ms` 0.37–0.51 → 0.01（只有重複文字命中；首次看到的文字不變） | ✅ 選用 |
| 5 | 量化 kernel 在 prefill（M > 1）走慢路徑？ | 【推論】**沒有**：quant_lab 的 shim 與 kopt 的 Talker fused forward 都只攔截單 row，prefill 一直走 BF16 cuBLAS GEMM（沒有慢路徑）。用 batch_lab 的 TC GEMV（BM ≤ 16）做 prefill 反而更慢：L = 64 要讀 4 遍 W8 權重（4 × 440 MB）> 讀 1 遍 BF16（881 MB） | — | ❌ 不做 |
| 6 | prefill 與第一個 frame 的 CP 合併成一張 graph | 【推論】runner 在 `lag` 模式下 host 不會在兩者之間等 GPU，兩張 graph 只差一次 graph-to-graph launch（數 µs 等級） | 【估算】< 0.05 ms | ❌ 不做 |
| 7 | speaker embedding 前處理 | 【推論】CustomVoice 的 speaker 只是 codec embedding 的一列（已隨 builder cache）；Base 的 voice clone 要跑 speaker encoder 與 ref audio 編碼，成本是每個 voice 一次，現有 API `create_voice_clone_prompt()` 已可重用 | — | ➖ 超出 batch-1 CustomVoice 路徑；fast path 對 voice clone 直接 fallback |

**結果（【實測】，kopt，RTX 5070 Ti，首包 1 frame、first-serial + side stream）**：TTFA medium **10.99 → 7.39 ms**（▼33% 🟢）、long **11.58 → 7.92 ms**（▼32% 🟢）；含 tokenizer 的 `ttfa_api` 11.34 → 7.75／12.09 → 8.41 ms。**建議配置：`fp+g16`（prompt builder + bucket 16 的 prefill graph），prefix 重用關閉。** 目前 7.39 ms 的組成：host 0.39 + prefill 2.35 + 第一個 frame 與 Code2Wav 4.60。

---

## 1　時間花在哪裡

### 1.1　已知的量測（arch_lab r2，kopt，RTX 5070 Ti）【實測】

來源：`arch_stream_r2.json`（`s1x4_ov`／`s1x4_ser`／`s2x8_ov`／`s1x16_ov`，medium／long）。

| 項目 | medium ms ↓ | long ms ↓ |
|---|---:|---:|
| host 準備（`generate` 進入 → generator 進入） | 1.47–1.53 | 1.47–1.58 |
| Talker prefill（generator 進入 → 第一個 token 取樣完） | 4.86–5.01 | 5.16–5.31 |
| 其後的第一個 frame 與 Code2Wav（首包 1 frame，同 stream；由 TTFA − host − prefill 推得） | 約 4.7 | 約 4.8 |
| TTFA（同 stream，首包 1 frame） | 11.20 | 11.47 |

prefill 只隨長度變動約 0.3 ms：long 的 prompt 比 medium 長得多（長句與短句差好幾倍的 token 數），時間卻只多 0.3 ms，說明時間不跟 FLOPs 走。精確的 L 會由 `bench_prefill.py` 的 `L` 欄位記錄。

### 1.2　為什麼是 host-bound【推論，由程式碼與實測數字交叉驗證】

`_Stack.forward` 每層的 kernel：qkv GEMM、`qk_norm_rope`（Triton）、flash-attn、o GEMM、`add_rmsnorm`（Triton）、gate/up GEMM、`silu_mul`（Triton）、down GEMM、`add_rmsnorm`（Triton），共 **9 個 kernel**（加上 cos/sin gather 的 2 個 index），28 層 ≈ 260 個 kernel。

| 項目 | 算式 | 結果 |
|---|---|---:|
| 每層 host 時間 | 4 個 Triton launch × 約 30 µs + 5 個 ATen op × 約 8 µs + flash-attn 約 15 µs | 約 175 µs |
| 28 層 | 28 × 175 µs | **約 4.9 ms**（實測 4.86–5.31 ms ✔） |
| GPU 的 weight 讀取下限 | Talker 28 層 BF16 + codec head = 887 MB；÷ 實測 copy 頻寬 776 GB/s（`bench_prefill_micro.py`；理論值 896 GB/s 為 0.99 ms） | **約 1.14 ms** |
| 每層 GPU 時間的合理範圍 | 31.4 MB ÷ 896 GB/s = 35 µs 下限；M ≈ 50–100 的 cuBLAS GEMM 約 60–90 µs | 28 層 1.7–2.5 ms |

即：實測的 5 ms 比 GPU 需要的時間高約 2–4 倍，差額是 Python 與 launch overhead。這和 CP 先前的診斷、Code2Wav 的診斷是同一種病：**小 kernel 串接 + eager dispatch**。CUDA Graph 把 host 時間移走，剩下 weight-bound 的 GPU 時間。`bench_prefill_micro.py` 會印出實測的 weight 讀取下限（用同一張卡的 copy bandwidth 算）作為對照。

### 1.3　host 準備（1.5 ms）裡有什麼【推論，讀 `Qwen3TTSForConditionalGeneration.generate`】

| 步驟 | 次數 | 與文字有關？ | 備註 |
|---|---:|---|---|
| `text_projection(text_embedding(ids))`（2 層 MLP） | 4 | role／tts_bos/eos/pad 與文字無關；只有文字本身有關 | 其中 3 次可 cache |
| `torch.tensor(list, device=cuda)` | 5–7 | 否 | 每次一個同步的 pageable H2D copy，約 15–30 µs |
| codec embedding 查表、`cat`、加法 | 約 15 個 op | 否（language／speaker 決定） | cache 之後只剩 1 次 `cat` |
| `pad_sequence`、`flip`、`arange` mask、`padded_hiddens[padding_mask] = ...` | 約 12 個 op | 否 | batch 1 不需要；boolean mask index_put 會 `nonzero` 同步 |
| suppress list（1023 個 int）與 `st["suppress"][0, list] = True` | 每次 | 否 | list → index tensor 的 H2D |
| `attention_mask.sum(-1).tolist()` | 1 | 否 | 同步 D2H |

---

## 2　實作（`benchmarks/prefill_lab/`）

不修改 `qwen_tts/`；全部用「包一層」的方式，所以可以直接疊在 base／fused／kopt 任何一條路徑上，也可以疊在 arch_lab 的 `StreamingRunner` 下。

| 檔案 | 內容 |
|---|---|
| `fast_prompt.py` | `PromptBuilder`：batch 1、custom voice／voice design 的 prompt 建構，常數部分（special tokens、codec 列、role、instruct、前綴）全部 cache；`install(tts, tok_cache=N)` 取代 `tts.model.generate`（不支援的情況——batch > 1、voice clone——直接呼叫原函式）。選用的 tokenizer LRU |
| `prefill_graph.py` | `PrefillEngine`：把 `FastTalkerGenerator.generate` 在 `_get_state` 與 decode loop 之間的區塊（reset、prefill、第一個 token 取樣）換成 CUDA Graph；`PrefillGenerator` 包住 generator 並轉發其他屬性 |
| `../arch_lab/stream_generate.py` | 小改：`StreamingRunner` 偵測到 `engine` 就改走 `engine.prefill`，並略過 batch 1 的 `.tolist()` 同步 |
| `tests/` | 19 項 CPU 測試（tiny 隨機模型 + torch 版 flash-attn 參考） |
| `test_prefill_gpu.py`、`bench_prefill_micro.py`、`bench_prefill.py`、`run.sh`、`run_all.sh` | GPU 驗證與量測（未執行） |

### 2.1　Prefill graph 的設計

- **Key**：`(rows, prefix_len)`；一個 generator state 一組（state 重建＝容量或 sampling 設定改變時，graph 一起丟掉，`cfg` 被烤進 graph，所以不需要放進 key）。
- **exact（`bucket=0`）**：rows = prompt 長度，kernel 與 shape 都與 eager 相同，結果應**逐 bit 相同**。代價：每個新的 prompt 長度第一次要 capture（【實測】每張約 180 ms）——所以 `bench_prefill.py` 的 sweep 有 cold／warm 兩段。
- **bucket（`bucket=16`）**：rows 補到 16 的倍數（256 以上補到 2 的冪），graph 數量降到約 6–8 張。補的列放在**真實列之後**；Talker 是 causal、每個 op 都是逐列的，所以真實列的計算不受影響；只有 GEMM 的演算法選擇會隨 M 變，產生 bf16 等級的差異。多寫進 K/V cache 的列位置 ≥ L，decode 的第一步會先覆寫位置 L，attention 只讀 `[0, seqlen + 1)`，**不會讀到**。
- **最後一列**用 `index_select(1, last)` 取，`last` 是 device tensor（每次 replay 前改值），所以同一張 graph 可服務同 bucket 的不同長度。
- **prefix 重用（選用，預設關）**：同一個 generator state 裡，前一次 prefill 寫入的位置 `[0, L)` 只會被 prefill 本身改寫（decode 只寫 ≥ L），所以只要 key（role ids + instruct + language + speaker）相同，前 P 列的 K/V 仍然有效。key 在 state 重建、engine 重裝、經過非 engine 的 prefill 時失效（有測試）。

### 2.2　被 graph 化的 host 工作

reset 的 zero_ 系列被捕進 graph；suppress／EOS one-hot 只在 token list 改變時重寫（原版每次都重建，含 1023 個元素的 index_put）；trailing buffer 只在內容改變時重寫（non-streaming 模式整個 buffer 都是 `tts_pad`）；`seqlens` 設定改成 device 端 `copy_`，沒有 `torch.tensor(list)` 的 H2D。取樣用的 seed 仍然在原本的位置從 torch 的 CPU RNG 抽，**RNG 消耗順序與原版相同**。

---

## 3　正確性

### 3.1　CPU 實測（隨機 tiny 模型，fp64／bf16；flash-attn 用 torch 參考）

| 檢查 | 結果 |
|---|---|
| `PromptBuilder` 輸出 vs 原 `generate` 傳給 generator 的 `inputs_embeds`／`trailing_text_hidden`／`tts_pad_embed`／`attention_mask`／`suppress_tokens`（11 種 prompt：English／Chinese／auto／dialect speaker／無 speaker／1 個文字 token／streaming 與 non-streaming／有無 instruct；fp64 與 bf16） | **逐 bit 相同**（`torch.equal`） |
| 同 key 不同文字的前綴 | 前 P 列逐 bit 相同；key 隨 speaker／language／instruct 改變 |
| engine（eager／exact graph／bucket 16／bucket 8 + prefix／prefix + eager）× 10 個請求序列（含 prefix hit、miss、streaming 與 non-streaming 交替、不同 speaker）vs 原 `generate` | **codes 全部相同**（greedy；eager 模式 + sampling 同 seed 也相同，代表 RNG 消耗順序不變） |
| bucket + prefix 之後的 K/V（真實列）與第一個 logits vs eager | 差 ≤ 1e-10（fp64，即純數值誤差） |
| 先用 engine 服務 → 解除安裝 → 原路徑覆寫 cache → 再安裝 | prefix 不命中（key 失效），結果與原版相同 |
| `StreamingRunner`（`item`／`lag` 兩種 sync）疊在 engine 上 | codes 與原版相同，prefix hit 次數符合預期 |
| arch_lab 原有 126 項測試 | 全部通過（含改動後的 runner） |

**限制**：CUDA Graph capture 與 replay 在 CPU 上以「重跑函式」代替；所以 CPU 測試驗證的是邏輯（static buffer、補列、最後一列取法、prefix、reset 的 cache），不是 capture 本身。capture 的正確性由 `test_prefill_gpu.py` 驗證（§3.2）。
CPU 測試現在是 19 項（新增：eager prefix 與 exact-length graph prefix 逐 bit 相同、prefix 與完整 prefill 的 layer-0 K/V 只差 round-off）。

### 3.2　GPU 驗證（`test_prefill_gpu.py`）

**最終 GPU 執行（`60b9d45`，`results/test_gpu.log`、`test_gpu_prefix.log`）【實測】**：1a **8 passed**、1b **6 passed**。過程中的兩次失敗：
1. 第一次：prefix 命中後 K/V 誤差 2.7e-2、greedy codes 在 8 個 frame 內分歧 → prefix 改為選用、預設關閉，測試改為要求「邏輯 exact + bf16 接近」。
2. 第二次：kopt 路徑的 state 重建後輸出改變。原因是本分支基底 `509f9d3` 沒有 F1 修正（kopt 的 `cp_attn` 在 install 時綁了 `g._cp_seqlens[step]`，重建後指標懸空），與 prefill engine 無關；已把 review patch 的同一行修正放進本分支，並新增不裝 engine 的 baseline 重建檢查。第三次通過。

**prefix 的 per-layer 誤差證實是數值，不是邏輯錯誤**：layer 0 誤差為 **0**，之後隨深度平滑增加到約 1–2e-2（L = 40：0 → 9.8e-3 → … → 2.3e-2 → 1.3e-2）；L = 27 全部為 0（同一個 cuBLAS kernel）。eager prefix 與 exact-length graph prefix 逐 bit 相同。

| # | 檢查 | 通過條件 | 狀態 |
|---|---|---|---|
| 1 | exact graph／eager engine vs 原 generator，fast 與 kopt | K/V（真實列）、`past_hidden`、codes 逐 bit 相同 | ✅ 【實測】 |
| 2 | bucket 16（無 prefix） | K/V 相對誤差 < 3e-2，前 8 個 frame 相同 | ✅ 【實測】（誤差 0） |
| 3 | state 重建、交錯不同 speaker／language 的請求 | 每個請求與各自的 reference 相同 | ✅（F1 修正後，fast 與 kopt） |
| 4 | `StreamingRunner` + engine | codes 與不含 engine 相同 | ✅ |
| 5 | prefix 邏輯 exact（eager prefix == graph prefix）與 per-layer 誤差 | bit-identical；layer 0 誤差 < 2e-2 | ✅（layer 0 = 0） |
| 6 | prefix vs 完整 prefill | K/V 誤差 < 6e-2、第一個 code 相同（codes 可分歧） | ✅ 最大 2.72e-2（L = 40）；kopt 的 L = 20 連第一個 frame 都不同 |

---

## 4　實測結果（`results/e2e.json`、`micro.json`；kopt 全開，7 trials × 2 rounds，中位數）

基準 `base` = arch_lab 的 streaming 路徑（首包 1 frame、chunk 16、first-serial + side stream）。`ttfa_ms` 是 `generate` 進入到首包音訊就緒；`ttfa_api_ms` 再加 tokenizer 與 `_build_assistant_text`。codes 欄是與 base 同 seed 的逐 bit 比較。

| 變體 | medium host ms ↓ | medium prefill ms ↓ | medium TTFA ms ↓ | long TTFA ms ↓ | medium／long `ttfa_api` ms ↓ | codes == base |
|---|---:|---:|---:|---:|---:|---|
| base | 1.52 | 4.86 | 10.99 | 11.58 | 11.34／12.09 | — |
| fp（prompt builder） | 0.38 | 5.14 | 10.21（▼7% 🟢） | 10.56（▼9% 🟢） | 10.62／11.07 | 14/14 |
| fp+e（engine，eager prefill） | 0.36 | 4.90 | 9.91（▼10% 🟢） | 10.01（▼14% 🟢） | 10.27／10.50 | 14/14 |
| fp+g0（exact graph） | 0.37 | 2.55 | 7.55（▼31% 🟢） | 7.94（▼31% 🟢） | 7.93／8.41 | 14/14 |
| **fp+g16（bucket 16，建議）** | 0.39 | **2.35** | **7.39（▼33% 🟢）** | **7.92（▼32% 🟢）** | **7.75／8.41** | 14/14 |
| fp+g16+pre（prefix） | 0.40 | 2.05 | 7.07（▼36% 🟢） | 8.07（▼30% 🟢） | 7.47／8.57 | 2/14（medium）、14/14（long） |
| fp+g16+pre+tok | 0.42 | 2.05 | 7.08 | 7.94 | 7.09／7.96 | 同上 |

（TTFA 的 iqr 約 0.1–0.5 ms，long 的 base 為 1.2 ms；< 1.5% 的差異不要解讀。）

**12 句長度 sweep（每句不同的 prompt 長度，cold = 第一輪、warm = 之後）**：

| 變體 | cold TTFA 中位數 ms ↓ | cold 最大 ms ↓ | warm TTFA ms ↓ | 捕獲的 graph 數／總 capture 時間 | codes == base |
|---|---:|---:|---:|---|---|
| base | 11.21 | 11.9 | 11.15 | — | — |
| fp+g0（exact） | **185.95** 🔴 | 193 | 7.30 | 12 張／約 2.1 s | 24/24 |
| fp+g16（bucket） | 7.35 | 約 190 | 7.32 | 4 張／約 0.73 s | 24/24 |
| fp+g16+pre | 7.18 | 約 200 | 7.12 | 6 張／約 1.1 s | 0/24 |

**每張 graph 的 capture 約 180 ms**，在第一次遇到該 bucket 的請求上付出；exact graph 每個新長度都會付一次，所以服務端用 bucket，並且**在啟動時用各 bucket 長度的 dummy prompt 預熱**（4 張 graph 約 0.7 s）。

**prefill micro（`bench_prefill_micro.py`，隨機 prompt，span = GPU 時間軸上的 prefill 區塊）**：

| L | eager ms ↓ | exact graph ms ↓ | bucket 16 ms ↓ | 變化（exact vs eager） |
|---:|---:|---:|---:|---:|
| 24 | 4.80 | 1.96 | 1.99 | ▼59% 🟢 |
| 48 | 4.48 | 2.30 | 2.33 | ▼49% 🟢 |
| 64 | 4.75 | 2.57 | 2.57 | ▼46% 🟢 |
| 96 | 4.80 | 2.90 | 2.90 | ▼40% 🟢 |
| 128 | 4.53 | 2.71 | 2.71 | ▼40% 🟢 |
| 192 | 5.65 | 4.47 | 4.47 | ▼21% 🟢 |

host launch：eager 4.4–5.6 ms → graph 約 0.11 ms。weight 讀取下限 1.14 ms（887 MB ÷ 776 GB/s）；graph 版是下限的 1.7–2.5 倍（L ≤ 128），L = 192 起轉為 compute-bound（cuBLAS GEMM）。與 §1.2 的估算相比：host-bound 的診斷成立；預期的 2.0–2.6 ms 只在短 prompt 達成，長 prompt 落在 2.9 ms 以上。

**其他觀察**：只有 prompt builder（fp）host 降 1.1 ms，但 prefill 欄位反而 +0.3 ms（medium 4.86 → 5.14），淨 TTFA ▼0.8 ms；單獨的 engine eager（fp+e）把 `.tolist()` 同步與每次重建的 one-hot 拿掉，prefill 回到 4.9。生成 ms/frame 不變（2.45／2.54，與 base 相同）。

## 5　GPU 實測交接（給本機）

（**已執行完畢，結果在 `results/`；以下保留作為重現步驟。**）前提：本機 repo 有 `exp/arch-opportunities`（cc15340，本分支的 `StreamingRunner` 依賴它）並已 fetch 本分支 bundle（不必推到 origin，見 `README_push.md`）。

```bash
cd benchmarks/prefill_lab
./run_all.sh            # 正確性（1a 阻擋、1b prefix）→ micro → e2e；約 20–30 分鐘；遵守 .gpu_lock
```

| 步驟 | 指令 | 輸出 | 回傳 |
|---|---|---|---|
| 1a／1b | `-k "not prefix"`（阻擋）與 `-k prefix`（不阻擋） | `results/test_gpu.log`、`results/test_gpu_prefix.log` | 1a 失敗就停；把 log 傳回來（若出現 capture 相關錯誤，先懷疑 inference mode 與 graph capture 的順序） |
| 2 | `./run.sh python bench_prefill_micro.py results/micro.json` | `results/micro.json`、`micro.log` | 每個長度的 eager vs graph（span、host launch），含 weight 讀取下限 |
| 3 | `./run.sh python bench_prefill.py results/e2e.json` | `results/e2e.json`、`e2e.log` | 7 個變體 × medium／long ×（7 trials × 2 rounds）+ 12 句 sweep（cold／warm） |

e2e 的 `fp+g16+pre` 變體預期 `codes_equal_ref` 不是全部相同（prefix 不是 bit-identical）；其餘 graph 變體 `fp+g0`、`fp+g16` 應為全部相同。

回傳：`results/` 整個資料夾放到 `/mnt/project-files/prefill_ttfa/results/`。環境變數：`PF_TRIALS`、`PF_ROUNDS`、`PF_VARIANTS`（逗號分隔，如 `base,fp+g0`）、`PF_SWEEP=0`、`PF_NONSTREAM=0`（模擬 streaming 文字輸入，prompt 更短）。

量測方法（沿用 benchmark review 的規則）：session 內雜訊約 0.1–0.3%、跨 session 1.3–1.5%，所以 < 1.5% 的差異不要上色；每個 round 是新的 `install_path`；`min_new_tokens` 傳入無效，frame 數由 EOS 決定，因此每列都記錄 `frames` 與 `codes_equal_ref`。

**輸出欄位**：`host_pre_ms`（generate 進入 → generator 進入）、`prefill_ms`、`first_ms`（第一個 token → 首包音訊就緒）、`ttfa_ms`（arch_lab 定義）、`ttfa_api_ms`（再加 tokenizer 與 `_build_assistant_text`）、`tokenize_ms`、`codes_equal_ref`。

---

## 6　風險與限制

1. **capture 成本（實測每張約 180 ms）**：exact graph 每個新 prompt 長度付一次（sweep cold TTFA 186 ms）。服務端用 bucket 16，並在啟動時用各 bucket 長度預熱；`bucket_rows` 在 256 列以內是 16 的倍數、以上是 2 的冪（> 256 列的 prompt 只有 1–2 張 graph，但 L = 192 以上 prefill 已接近 compute-bound，收益縮小）。
2. **bucket 理論上不保證 bit-identical**：GEMM 的 M 不同可能選到不同的 cuBLAS kernel。第一次 GPU 執行（fast 與 kopt，L = 20／27／40）誤差為 0，但這取決於 M 與 cuBLAS 版本；若換了 prompt 長度範圍或函式庫版本，要重跑 `test_prefill_gpu.py`。要保證相同就用 `fp+g0`。
3. **prefix 重用不是 bit-identical**（§3.2），預設關閉；它還依賴「decode 只寫 ≥ L 的位置」這個不變量；若日後有人在 prefill 之後改寫前段 cache（例如 prompt 內插入），必須呼叫 `prefill_graph.invalidate(st)`。
4. 目前只支援 batch 1、custom voice／voice design。batch > 1 與 voice clone 走原路徑（有測試）。batch 服務的 prefill 要用 batch_lab 的 engine，另外處理。
5. 與 `StreamingRunner` 的 `priority` 模式一起用：graph capture 會在非預設 stream 上呼叫；`graph_factory` 內部自己開 stream，理論上沒問題，但 **沒有實測**。
6. 沒有改動 sampling、kernel 或權重，所以品質路徑與 kopt 完全相同（exact 模式）。

## 7　已評估、不做的方向（避免重做）

| 方向 | 為什麼不做 |
|---|---|
| prefill 改用 W8／W4 GEMV | prefill 是 M ≈ 50–100 的 GEMM；TC GEMV 每次最多 16 個 token，L = 64 要讀 4 遍權重，W8 共 4 × 440 MB = 1.76 GB > BF16 讀 1 遍的 0.88 GB。要做只能寫 dequant-GEMM，收益上限是 weight 讀取下限 1.14 → 約 0.57 ms（W8 的 440 MB），且要處理 prefill 的 W8 品質；【估算】最多再省 0.5–1 ms，留給下一輪 |
| prefill 與第一個 frame 合併 | 見 TL;DR #6，省不到 0.05 ms |
| 把 host 準備與 GPU 重疊 | host 準備產生 prefill 的輸入，沒有可以重疊的 GPU 工作；能做的是把它縮短（#2） |
| 前面已證實負面的方向 | host sync、CP Jacobi、CP megakernel、NF4——不重做 |

## 8　再往下的空間

首包 TTFA 7.39 ms 的組成（medium）：host 0.39、prefill 2.35、第一個 frame 與 Code2Wav 4.60（生成約 2.3 + Code2Wav 約 2.3）。prefill 還在 weight 讀取下限（1.14 ms）的 2 倍，要再降需要 W8 dequant-GEMM（【估算】上限約 ▼1 ms，且要處理品質）；Code2Wav 方向見 arch_lab §1.4。
