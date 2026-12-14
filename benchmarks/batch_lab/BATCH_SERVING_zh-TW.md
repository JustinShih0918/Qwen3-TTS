# Batch ≤ 8 多請求服務：batched 量化 kernel、continuous batching engine 與 Code2Wav 分析

> 日期：2026-12-13（雲端 thread，無 GPU）· 目標硬體：RTX 5070 Ti（sm_120），相容 sm_89
> 基準：`origin/exp/arch-opportunities`（= cp-opt `509f9d3` + arch_lab 4 commits）；kopt_lab 全開 B = 1 為 **2.35 ms/frame**（kopt_lab README，本機實測）
> 程式：`benchmarks/batch_lab/`（全部是新檔案，沒有改動 `qwen_tts/` 或其他 lab）

**證據標籤**（每個數字都標其一）：
- 【實測】實際跑過的結果。本報告的實測**全部在 CPU 上**（emulation、mock、NVRTC 編譯），或引用其他 thread 的本機 GPU 實測（會註明來源）。
- 【估算】由實測數字加上明確假設推算出來的數字。
- 【推論】由程式碼閱讀或已知事實推出、但沒有直接量測的結論。
- 【假說】尚未驗證、需要 GPU 實測才能確認的判斷。

**本 thread 沒有任何 GPU 數字。** 所有 batch 的效能數字都是【估算】，要等本機跑完 `run_all.sh`（§7）才算數。

---

## 0　重點摘要

| # | 發現／成果 | 證據 | 影響 | 狀態 |
|---|---|---|---|---|
| 1 | B > 1 時，現有量化路徑**全部失效**：quant_lab shim 只攔 1 列（與 CP prefill 的 2 列），kopt 只處理 B = 1，其餘都退回 BF16 cuBLAS | 【推論】讀 `real.install` 與 `kopt_cp.install` | batch 服務拿不到任何量化與 kernel 優化 | 已補上：`bserve.py` |
| 2 | 新增 7 個 batched kernel（W4／W8 Tensor Core GEMV、CUDA-core GEMV、CP attention ×2、Talker split-KV attention、device sampler），每個 kernel 一次處理 1–16 個 token | 【實測，CPU】lane-level emulation 23 項通過；NVRTC 12.9／13.2 × sm_89／sm_120 各 192 個 config，**0 failures、0 spills** | 讓 batch 路徑沿用 W4 g64＋W8 量化 | ✅ 編譯通過，待 GPU 驗證 |
| 3 | W8 也能走 Tensor Core：把 int8 精確拆成兩個 4-bit plane（`v = 16(h−8) + l`），兩次 bf16 mma 後 `16·hi + lo` 合併，**數學上無誤差** | 【實測，CPU】emulation 與 fp32 參考一致 | Talker／codec head（W8）在 batch 時不必退回 CUDA core | ✅ |
| 4 | 端到端 wiring（CP 15 步、Talker 28 層、sampler）在 CPU mock 上與參考路徑一致：teacher-forced B = 1／3／8，**每一列**的 CP 與 Talker logits cos > 0.999 | 【實測，CPU】`tests/test_bserve_cpu.py` | 證明 row／stride／step／pointer 綁定正確 | ✅ |
| 5 | Continuous batching engine：每個 slot 獨立 step／seqlen／EOS，per-bucket（1／2／4／8）CUDA Graph 共用同一份狀態，slot 壓縮只搬已用的 KV | 【實測，CPU】greedy 下每個請求的 codes 與單獨跑**完全相同** | 讓請求可以隨時加入／離開 | ✅ CPU；GPU 待測 |
| 6 | Code2Wav 是 batch 服務的主要吞吐瓶頸：graphed streaming 每次呼叫有**約 2.45 ms 的固定成本**（arch_lab 實測擬合），若每個請求在自己的 chunk 相位觸發，幾乎每一步都要付一次 | 【實測】arch_lab B = 1 數據；【估算】模擬 | Bmax = 8 飽和吞吐 1083 → 1359 frames/s（▲25%），只靠「對齊 chunk」 | 📝 模擬；`c2w_batch.py` 已備 |
| 7 | 本機實測（§7.3）：B = 8 靜態 batch **3.76 ms/step＝2126 frames/s**（BF16 的 2.04×，B = 1 的 4.3×）；以實測表重算的服務曲線，Bmax = 8＋對齊 Code2Wav 飽和 **1310 frames/s（105× realtime）**，低負載 TTFA p50 14–18 ms | 【實測】bench_batch；【估算】sim_serve（用實測表） | 給出 throughput／latency 取捨曲線 | ✅ 實測；e2e（含 Code2Wav 的真實負載測試）未做 |
| 8 | kopt 的 CP attention launch 快取了 `g._cp_seqlens[step]` 的裸指標，FastTalkerGenerator 重建 state 後**懸空**（本 thread 獨立發現；正確性審查 thread 已列為 F1 並修正） | 【推論】本 thread 讀程式碼；【實測】審查 thread 修正後 state rebuild 6/6 PASS | batch 路徑會頻繁換 B，必須避開 | ✅ bserve／engine 不依賴該指標；修正在 `review/cp-opt-correctness`，本 branch 的基底尚未包含 |

---

## 1　背景：為什麼 B > 1 需要另一條路徑

### 1.1　現況【推論，讀程式碼】

`FastTalkerGenerator.generate` 本來就是 static batch：B 個請求一起 prefill，共用 step 與 `n_gen` 計數器，每列有自己的 seqlen，跑到最慢那一列結束為止，每個 (B, capacity) 一個 CUDA Graph。但量化與 kernel 優化都只做了 B = 1：

| 元件 | B = 1 | B > 1（改動前） |
|---|---|---|
| quant_lab `F.linear` shim（W4 g64／W8） | 攔截（`numel == K`）＋ CP prefill 2 列 | **不攔截 → BF16 cuBLAS** |
| kopt（PDL GEMV、TC W4 GEMV、CUDA sampler、融合 attention） | 啟用，2.35 ms/frame【實測，kopt_lab】 | **整段 fall through → 原始 BF16 路徑** |
| CP／Talker attention | kopt 自己的 kernel | flash-attn（BF16） |

因此「直接把 batch 開到 8」只會得到 BF16 的 batch 數字。組員在 4090 上量過 BF16 fast 路徑：bs 8 為 **7.70 ms/step = 940 frames/s**【實測，組員，`benchmarks/results/batch_fast_bs*.json`，4090 非 5070 Ti，不可直接比較】。

### 1.2　為什麼 batch 對這個模型特別划算【推論】

每一步的成本幾乎都是**讀權重**（CP 5 層 × 15 步＋15 個 head、Talker 28 層＋codec head）。kopt 的 TC W4 GEMV 用 `mma.m16n8k16`，A 是 16 列權重、B 是 8 個 token 欄位；B = 1 時 8 欄裡只有 1 欄有用。batch 1–8 個 token 時，權重讀取量不變、mma 指令數不變，只多了 activation 的 shared memory 與 epilogue。所以 GEMV 部分的時間應該幾乎不隨 B 增加；會增加的是 attention（每列各讀自己的 KV）、sampler 與每列的 torch 小 op。

---

## 2　設計與實作

整體安裝順序（每一層包住前一層，不改 `qwen_tts/`）：

```
configure(tts, "fast")          # 組員的 FastTalkerGenerator + CUDA Graph
real.install(tts, cp4+h8+T8)    # quant_lab：打包權重 + F.linear shim（B = 1）
bserve.install(tts, bmax=8)     # 本 lab：B 列的 batched GEMV／attention／sampler
kopt_cp.install(tts)            # 選用：B = 1 走 kopt，B > 1 落到 bserve
```

### 2.1　Batched GEMV kernels（`bserve.cu`）

| kernel | 權重格式 | 計算單元 | 每 block | token 數 BM | 備註 |
|---|---|---|---|---|---|
| `tcb_gemv` | W4 g64（kopt P6 TC layout，`tc4_pack == kopt _tc_pack`） | Tensor Core `mma.m16n8k16` | 16 列 × 8 warps 切 K | 1–16（n-tile 數 `BNT = ⌈BM/8⌉`） | BM = 1 時語句順序與 kopt `tc_gemv` MT=1 相同，預期**逐 bit 相同**【假說，GPU test 檢查】 |
| `tc8b_gemv` | W8 per-row，拆兩個 nibble plane | Tensor Core | 16 列 | 1–16 | `v = 16(h−8) + l`，`u = v ^ 0x80`；兩次 mma 後 `acc = fmaf(16, c_hi, c_lo)`，scale 在 store 時乘 |
| `kvb_gemv` | W4／W8，kopt P1 interleaved layout | CUDA core | 8 列 | 1–16 | 替代方案（`BS_W8=kv`），用來和 `tc8b` A/B |

共用設計：
- **Prologue 融合**（`PRO`）：0 = 直接複製；1 = [殘差相加 +] RMSNorm（K = 1024，一次處理兩個 token）；2 = `silu(gate) * up`。與 kopt 相同的融合點，所以 batch 路徑的 kernel 數 = B = 1 路徑的 kernel 數。
- **Magic-number 解量化**：`((w >> 4r) & 0x000F000F) | 0x43004300` 再 `fma(., 1, −136)`（W4，碼值 +8）或 `−128`（W8 plane），一條指令得到兩個 bf16。
- **Shared memory padding**：每個 token 列 `K/8 + 1` 個 uint4（列距 `K/2 + 4` words），避免 8-way bank conflict。動態 smem = `max(BM·(K/8+1)·16, 8·BM·16·4)`，最壞（BM 16、K 3072）**98,560 B < 101,376 B** 上限【實測，CPU 計算】；partial sum 在 `__syncthreads` 後重用 activation 區。
- **Batch invariance**：mma 的 C fragment 每欄只依賴 B 的同一欄，且 8 個 warp 的 partial 以固定順序相加 → 某一列的結果與 BM 無關【實測，CPU emulation：token independence 測試】；在 GPU 上是否逐 bit 成立由 `test_bserve_gpu.py kernels` 檢查。
- **PDL**：沿用 kopt 的 `cuLaunchKernelEx` + programmatic stream serialization（`BS_PDL=1`，cc ≥ 9）。

### 2.2　Attention 與 sampler

| kernel | 對應 kopt | grid | 說明 |
|---|---|---|---|
| `cpb_attn` | `cp_attn` | (16 heads, B) | CP decode step，每列自己的 `seqlen[b]` |
| `cpb_attn_pre` | `cp_attn_pre` | (16, B) | CP step 0 的 2 個 prefill token，token layout `[2][B]`（列 `t·B + b`），所以 step 0 整條鏈是一次 BM = 2B 的呼叫 |
| `talkb_attn` | `attn_split` | (NSPLIT, 8 kv heads, B) | Talker split-KV，每列不同 seqlen；workspace `[B][8][NSPLIT][2][130]`，最後一個 split 做 reduction |
| `kb_sample` | `k_sample` | (B) | top-k + Philox，offset `(call_id·4096 + b)·V + col`，**與組員 Triton `sample_topk` 的定址相同**；順便寫 code、下一步 embedding 與 CP 下一步輸入 |

### 2.3　`bserve.py`：接到 FastTalkerGenerator

- **`BShim`**：包在 quant_lab shim 外面；「每個序列一個 token、2–16 列」與「CP prefill 2 列 × B」的 `F.linear` 轉給 batched op（`BS_B1=1` 時 1 列也走 batched，用來做 batch invariance 測試）。多 token 呼叫（Talker prefill `[1, n, H]`）維持原行為。
- **`BatchCP`**：取代 `g._code_predictor`。每個 B 一組預先綁好參數的 launch list（lazy 建立），每步只重新綁 KV cache 指標與 seqlen；自己持有常數 seqlen tensor（不依賴 `g._cp_seqlens`，所以沒有 §6 的懸空問題）。支援 `debug_force` teacher forcing。sampler 在 `sub_do_sample` 且 `top_p ≥ 1` 時走 `kb_sample`，否則退回 `g._sample`。
- **`BatchTalker`**：取代 `talker_stack.forward` 的 decode 步：每層一串 batched GEMV + `talkb_attn` + `k_add_rmsnorm`。
- **CUDA Graph**：整條路徑沒有 host sync、所有指標在 capture 前綁定，可以被 FastTalkerGenerator 的 per-(B, capacity) graph 直接 capture【推論；GPU test `graph` 檢查 replay == eager】。

### 2.4　Continuous batching engine（`engine.py`）

FastTalkerGenerator 是 static batch（共用 step、跑到最慢一列），不適合請求隨時進出。`BatchEngine` 保留 `bmax` 個 slot 的狀態：

| 項目 | 做法 |
|---|---|
| 每列狀態 | `step`、`n_gen`、`seqlens`、`seen`（repetition penalty）、`finished`、trailing text 索引都是 per-slot tensor |
| 加入請求 | 放到第一個空 slot，只對該列做 eager BF16 prefill（與 FG 每列的 prefill 同一段程式） |
| decode | bucket 大小 1／2／4／8 各 capture 一個 CUDA Graph，都建在 slot tensor 的 prefix view `[0:B]` 上 → 所有 bucket 共用同一份 KV 與狀態，共用 graph mempool |
| 壓縮 | 請求結束時把最後一個 active slot 搬進空洞，只複製已用的 Talker KV（每 token 112 KiB；300 token ≈ 33 MB，【估算】約 0.05–0.1 ms） |
| EOS／frame 讀回 | lag `lag` 步的非阻塞 D2H（pinned buffer + event），取代每步 `.item()`；EOS 之後最多多跑 `lag` 步，多的 frame 丟掉 |

【實測，CPU】`tests/test_engine_cpu.py`：lag 0（9 步、4 次搬移、bucket {4, 1}）與 lag 2（13 步、3 次搬移、bucket {4, 2, 1}）下，**greedy 的每個請求輸出與單獨跑完全相同**。
【推論】`do_sample` 時，一列的隨機數由 slot index 決定（Philox offset 含 row），所以同一請求在不同 slot 會抽到不同 codes（分佈相同）。這是取樣的可重現性問題，不是正確性問題。

### 2.5　Code2Wav 的 batch 化（`c2w_batch.py`）

arch_lab 的 `StreamingCode2Wav` 是 exact stateful streaming（與完整 forward 一致到 bf16 noise floor，arch_lab 實測 SNR 33.5 dB）。但它假設所有列位置相同。`RowStreamingCode2Wav` 改成每列自己的位置 `pos[B]`（per-row RoPE 與 sliding-window mask），並提供 `reset_rows`／`move_row`，可以跟著 engine 的 slot 搬移。
【實測，CPU】`tests/test_c2w_batch_cpu.py`：不同起點的列、reset、move 與逐列單獨跑一致（rel < 1e-6）。

---

## 3　正確性證據（全部在 CPU 上）

### 3.1　測試總表【實測，CPU，torch 2.15 CPU，`pytest -q tests/` → **30 passed**】

| 測試檔 | 項目數 | 驗證內容 |
|---|---:|---|
| `test_pack_emu.py` | 23 | 以 PTX mma fragment 對應關係逐 lane 模擬 `tcb_gemv`（BM 1／3／8／9／16，K 1024–3072）、`tc8b_gemv`、`kvb_gemv`，與 fp32 解量化參考比較；token independence；smem 預算；prologue 與 `fast_kernels` 參考一致；`tc4_pack == kopt _tc_pack` |
| `test_bserve_cpu.py` | 4 | 用 Python 參考 kernel 取代 NVRTC（指標 registry），在真實尺寸的假模型（2 層 Talker）上跑完整 `generate`：teacher-forced B = 1／3／8 的 CP／Talker logits **每列** cos > 0.999、kernel 呼叫次數正確；free-running sampler 路徑（見 3.2） |
| `test_engine_cpu.py` | 2 | continuous batching：greedy 輸出與單獨跑相同，搬移／bucket 次數符合預期 |
| `test_c2w_batch_cpu.py` | 1 | per-row streaming Code2Wav |

### 3.2　Free-running sampler 測試的判定方式

參考 kernel 的加總順序和 torch 路徑不同，logits 相差約 1 個 bf16 ulp；遇到 near-tie 時抽到的 code 會不同，之後那一列就自回歸地分岔。B = 4 的測試中有 2 列在 near-tie 分岔【實測，CPU】：

| 列 | 第一次分岔 | 兩路徑 top-1／top-2 分數差 ↓ | 兩路徑 logit 最大差 |
|---:|---|---:|---:|
| 2 | event 6（CP step 5） | 0.0033 | 0.039 |
| 3 | event 20（CP step 3） | 0.0002 | 0.058 |

所以測試不要求 codes 完全相同，而是記錄兩邊每一次取樣，要求：取樣序列（call_id）相同；每列第一次分岔時 logits 仍只差幾個 ulp（< 0.15），且分岔是 near-tie（margin ≤ 2 × logit 差）。
**Mutation 驗證**【實測，CPU】：把 sampler 的列錯開一格 → 第一次分岔時 logit 差 3.8–4.6，測試失敗；把 Philox offset 改成 `call_id + 1` → 取樣序列不同，測試失敗。

### 3.3　編譯檢查【實測，CPU，NVRTC → ptxas】

`compile_check.py`：8 種 (kernel, K, PRO) × BM {1..10, 12, 16} × PDL {0, 1} = 192 個 config／arch。

| NVRTC | sm_89 | sm_120 | 耗時 |
|---|---|---|---|
| 12.9 | 192 / **0 failures** | 192 / **0 failures** | 395 s／426 s |
| 13.2 | 192 / **0 failures** | 192 / **0 failures** | 382 s／379 s |

ptxas（12.9）：**0 spills**，暫存器 ≤ 約 80（例：sm_120 `tcb_gemv` K1024 PRO1 BM8 為 56 regs；`tc8b_gemv` K3072 PRO2 BM8 為 76 regs）。完整數字在 `results/compile_check_nvrtc12.9.json`。

### 3.4　CPU 測不到的東西【假說，等 GPU】

- 真實 `mma.sync` 的 fragment 對應是否和 emulation 一致（emulation 依 PTX ISA 文件實作）；
- PDL 的 `griddepcontrol` 時序、smem bank 行為、`__ldcg` 的跨 block 可見性（`talkb_attn` reduction）；
- 實際速度。

這些全部由 §7 的 `test_bserve_gpu.py` 與 compute-sanitizer 檢查。

---

## 4　成本模型【估算】

### 4.1　每步時間（decode step，B 列各產生 1 frame）

| B | step ms ↓ | frames/s ↑（= B·1000/step） | 每請求 RTF ↓（= step/80） | 依據 |
|---:|---:|---:|---:|---|
| 1 | 2.35 | 426 | 0.029 | 【實測，kopt_lab】 |
| 2 | 2.55 | 784 | 0.032 | 【估算】 |
| 4 | 2.80 | 1429 | 0.035 | 【估算】 |
| 8 | 3.30 | 2424 | 0.041 | 【估算】 |

估算方式：GEMV 部分（權重讀取）幾乎不隨 B 變（§1.2）；多出來的是 (a) Talker KV 讀取，每 token 每列 112 KiB；(b) CP／Talker attention 與 sampler 的 grid 隨 B 擴展（kernel 數不變，block 數 × B）；(c) 每列的 torch 小 op（embedding 加總、logits 處理）。這是 arch_lab §4 估的「1.2–1.5 × 2.35」區間內偏樂觀的一端，**是最需要 GPU 驗證的數字**。

Talker KV 讀取量（28 層 × 8 kv heads × 128 × 2（K、V）× 2 B = 112 KiB／token／列）：

| B | seqlen 100 | seqlen 300 | seqlen 600 |
|---:|---:|---:|---:|
| 1 | 11 MB | 34 MB | 69 MB |
| 8 | 92 MB | 275 MB（≈ 0.34 ms @ 800 GB/s） | 551 MB（≈ 0.69 ms） |

【推論】長句（> 40 s 音訊）時 B = 8 的 Talker attention 會成為每步的明顯部分；屆時 KV FP8（quant_lab 已試過 FP8 KV）值得在 batch 路徑重新評估。

### 4.2　Code2Wav 成本

arch_lab 在 5070 Ti 上量了 graphed streaming Code2Wav（B = 1，`stream_graph_precompute`）【實測，`/mnt/project-files/arch_bench_c2w.json`】：

| 一次解的 frame 數 | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| ms ↓ | 2.46 | 2.95 | 3.26 | 3.84 | 5.35 |

最小平方擬合：**固定 2.45 ms + 0.18 ms/frame**【估算】。
【假說】B 列 × N frame 時，固定成本仍約 2.45 ms（launch-bound，與 B 無關），每 frame 成本約 0.18 ms × B·N。`bench_c2w_batch.py` 會量 B ∈ {1, 2, 4, 8} × N ∈ {1, 2, 4, 8}。

> 註：本 thread 先前的模擬用了「固定 1.0 ms + 0.20 ms/frame」，那是沒有依據的假設；已改成上面的實測擬合並重跑所有曲線。

---

## 5　服務模擬：throughput／latency 曲線【估算】

`sim_serve.py` 是 discrete-event 模擬，政策與 `engine.BatchEngine` 相同：Poisson 到達、請求長度 lognormal（中位 145 frames = 11.6 s 音訊）、每個請求 prefill 6.4 ms 時 GPU 不能 decode（arch_lab 實測 5.9–6.7 ms）、FCFS、bucket 1／2／4／8、首包 2 frames 之後每 4 frames 一個 chunk。成本表全部用 §4 的估算。

### 5.1　飽和吞吐（每秒 40 個請求，遠超容量）

| 設定 | Bmax = 1 frames/s ↑ | Bmax = 4 frames/s ↑ | Bmax = 8 frames/s ↑ | Bmax = 8 realtime 倍數 ↑ |
|---|---:|---:|---:|---:|
| 只算生成（無 Code2Wav，上限） | 426 | 1429 | **2424** | 194× |
| Code2Wav 依各請求 chunk 相位觸發（預設） | 312 | 733 | 1083 | 87× |
| Code2Wav 對齊，每 4 步一次 | 312 | 910 | **1359** ▲25% | 109× |
| Code2Wav 對齊，每 8 步一次 | 344 | 973 | 1423 ▲31% | 114× |
| 對齊每 4 步＋Code2Wav 70% 被 side stream 隱藏【假說】 | 379 | 1175 | 1846 ▲70% | 148× |

（▲ 相對於同 Bmax 的預設政策。）

【推論】每個請求的 chunk 相位不同時，Bmax = 8 幾乎每一步都有某個請求的 chunk 到期，每步都付 2.45 ms 固定成本（比 decode 一步還貴）。**把所有列的 Code2Wav 對齊到同一步**，固定成本就分攤給 8 列；這比優化任何單一 kernel 都划算。代價是每個 chunk 最多晚 3 步（約 10 ms）產生，對 streaming 播放沒有影響（模擬中 underrun = 0）。

### 5.2　延遲 vs 負載（Bmax = 8，對齊每 4 步）

| req/s | 提供負載（realtime 倍數） | 服務吞吐 realtime 倍數 ↑ | frames/s ↑ | TTFA p50 ms ↓ | TTFA p95 ms ↓ | GPU busy |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 23 | 23 | 293 | 15 | 20 | 0.64 |
| 5 | 58 | 58 | 728 | 18 | 26 | 0.95 |
| 10 | 116 | 107 | 1338 | 669 | 2718 | 1.00 |
| 20 | 232 | 109 | 1358 | 10590 | 21266 | 1.00 |

對照 Bmax = 1（同政策）：每秒 2 個請求時 TTFA p50 已經 1.6 s、p95 4.0 s；每秒 5 個請求就完全飽和（25× realtime）。

【推論】Bmax = 8 在「不排隊」的範圍內（≤ 約 60× realtime 負載）TTFA 維持 15–20 ms，和 B = 1 單請求的 TTFA（arch_lab 估 12–17 ms）同級；超過容量後延遲由排隊主導，需要 admission control（拒絕或降級），不是 kernel 問題。

完整表格：`results/sim_serve_estimate*.json`（預設、`_every4`、`_every8`、`_every4_ov70`）。

---

## 6　kopt 的懸空指標問題（與正確性審查 F1 相同）

- `kopt_cp.py:226`：CP attention 的 `Launch` 在第一次建立時把 `g._cp_seqlens[step]` 的**裸 device pointer** 存進參數。
- `fast_generate._build_state`：每次 (B, capacity) 改變都重新建立 `g._cp_seqlens`／`_seed` 等 tensor；`_get_state` 還會 `torch.cuda.empty_cache()`。
- 結果：kopt install 之後，只要 state 重建一次（換 batch size、換 capacity），快取的 launch 就指向已釋放的記憶體。kopt 的 benchmark 每個 mode 都重新 install，所以從來沒有觸發。

本 thread 讀程式碼時獨立發現這個問題【推論】；同一時間的 cp-opt 正確性審查 thread 也找到了（F1），修法是每次呼叫更新 `args[7]`，GPU 上 state rebuild 6/6 PASS【實測，審查 thread，`docs/REVIEW_CP_OPT_CORRECTNESS_zh-TW.md`】。該修正在 `review/cp-opt-correctness`，**本 branch 的基底（exp/arch-opportunities）還沒有**。

本 lab 的處理（不論 kopt 是否已修都安全）：`BatchCP` 用自己的常數 seqlen tensor，且每次呼叫重綁指標；`engine.py` 一次建好 `g._cp_seqlens`（bmax 大小，所有 bucket 用 prefix view），並保留舊 tensor 的參照。若本機在 `bsk`（bserve + kopt）mode 下看到 illegal address，先確認 kopt 是否含 F1 修正。

---

## 7　本機 GPU 執行計畫

一鍵：`cd benchmarks/batch_lab && ./run_all.sh`（每個步驟透過 `run.sh` 取得共用的 `D:/Projects/PP/final/.gpu_lock`，owner 寫 `batch-thread`）。**時間是雲端估計，未量測。**

| 步驟 | 指令（`run_all.sh` 內） | 估計時間 | 通過標準 | 產出 |
|---|---|---|---|---|
| 1 | `./run.sh python test_bserve_gpu.py all` | 約 10 min | kernels：與 fp32 參考的相對誤差與 kopt 同級；batch invariance 逐 bit；`tcb` BM=1 == kopt `tc_gemv`、`kvb` == kopt `kv_gemv`／`kv_gemv2` 逐 bit。attn／sample：與 kopt／Triton 逐 bit。e2e：B = 2／4／8 的 row 0 == B = 1。graph：replay == eager | `results/test_gpu_all.json` |
| 2 | compute-sanitizer memcheck／racecheck／synccheck（`BS_PDL=0 KOPT_PDL=0`，`sanitize_run.py 4 2`：B = 4、2 frames；memcheck 加 `--check-api-memory-access no`） | 20–30 min | 我們的 kernel 0 errors | `results/sanitizer_*.log` |
| 3 | `bench_batch.py`：bf16／q／bsk／bsk-kv × B 1／2／4／8 | 約 15 min | 取得 §4.1 的實測 step ms；`bsk` B = 1 應約等於 2.35 ms | `results/bench_batch.json` |
| 4 | `prof_batch.py bsk` | 約 3 min | 每個 B 的 kernel 時間分解（GEMV／attention／sampler／其他） | `results/prof_batch.json` |
| 5 | `batched_tv.py bs bs-kv`：6 個 EVAL prompt 一個 B = 6 batch，teacher-forced 對 BF16 | 約 5 min | batch 的 TV == 6 × B = 1 的 TV（float noise 內），CP TV 與 kopt 同級 | `results/batched_tv.json` |
| 6 | `bench_c2w_batch.py` | 10–15 min | 檢驗 §4.2 的假說（固定成本是否與 B 無關） | `results/bench_c2w_batch.json` |
| 7 | `bench_serve.py bsk`：真實 engine，Poisson 負載，只算生成 | 約 10 min | 與 `sim_serve.py`（無 Code2Wav）對照，驗證模擬器 | `results/bench_serve.json` |
| 8 | `sim_serve.py --bench ... --c2w ...`（CPU，數秒） | < 1 min | 用實測表重算 §5 的曲線 | `results/sim_serve_measured*.json` |

合計約 **1.0–1.5 小時**。**步驟 1–2 失敗就停**，後面的數字沒有意義。

步驟 2 的注意事項（沿用正確性審查 thread 的經驗）：Windows WDDM 的 watchdog 會在 racecheck 太久時中斷（launch timed out），所以只跑 2 frames；initcheck 會印出 `torch.cat` 的 host API memcpy，那不是我們的 kernel。

已知可能的失敗點【假說】：
- e2e 的 row 0 == B = 1：prefill 仍是 BF16 cuBLAS，B 不同時 cuBLAS 可能選不同演算法，使 prefill hidden 有 ulp 級差異。若 `first_mismatch_frame` 是 0 或很早，先檢查 prefill，而不是 decode kernel。
- `bs` vs `bsk` 的 B = 1 codes 不會完全相同（W8 kernel 不同），只報 agreement。

### 7.1　步驟 1–2 本機結果（commit 8619270，RTX 5070 Ti）與 `bs` vs kopt 一致率 0.27 的解讀

【實測，本機，`/mnt/project-files/batch12_*`】`test_bserve_gpu.py all` 全部通過：kernels 0 failures（worst rel_err 0.0034；每個 BM 的 batch invariance 逐 bit 成立；`tcb` BM=1 == kopt `tc_gemv` MT1、`kvb` BM=1／2 == kopt `kv_gemv`／`kv_gemv2` 逐 bit）；attention 三個 kernel 與 kopt 逐 bit 相同；sampler 2000 trials 0 mismatch；e2e 的 row 0 在 B = 2／4／8 與 B = 1 的 60 frames 完全相同；graph replay == eager（B = 1／2／4／8）。memcheck、synccheck 0 errors；racecheck 被 Docker VM OOM 中斷（未完成，待重跑）。

**`bs_B1_vs_kopt_B1_code_agreement = 0.27` 是否符合預期？**
- 【推論，後續被 §7.2 部分否證】不是 Philox 定址的問題（這點仍成立）；但「完全由 W8 捨入造成」不成立，見 §7.2。sampler 本身已逐 bit 對過：CP 的 `kb_sample` == Triton `sample_topk`（V = 2048，BLOCK = 2048，offset `(call_id·4096 + row)·BLOCK + col`），kopt 的 `k_sample` 用同一個定址；Talker 的取樣兩條路徑都是同一個 Triton `sample_topk`。所以相同 seed 下，兩邊抽到的是**同一串隨機數**。
- 那個比較的是 `bs`（預設 `BS_W8=tc`，W8 走 `tc8b_gemv`）對 kopt（W8 走 CUDA-core `kv_gemv`）。兩者的 fp32 加總順序不同（tc8b 是兩個 nibble plane 的 mma 後 `16·hi + lo`），輸出 logits 在 bf16 捨入後會有 1 ulp 的差。取樣是 top-k + Gumbel-max，只要有一個 near-tie 被翻轉，之後的自回歸 context 不同，整段後續 codes 就是另一次抽樣，所以 frame 級一致率會掉到很低。這和 §3.2 的 CPU 測試是同一個現象（B = 4 的 free-running 測試 2 列在 4 個 frame 內因 margin 0.0002–0.003 的 near-tie 分岔）。
- 【已被 §7.2 的實測部分否證】原假說：`BS_W8=kv` 變體應 codes 完全相同。實測在 frame 10 分岔。

### 7.2　e2e 驗證結果：假說被否證，GEMV 以外還有未解釋的差異

【實測，本機，`/mnt/project-files/batch12_test_gpu_e2e.json`】相同 seed、60 frames、B = 1：

| 比較（對 kopt） | 第一個 mismatch frame | codes 一致率 | frame 0 一致率 |
|---|---:|---:|---:|
| 對照：kopt 換 seed | 0 | 0.026 | 0.19 |
| `bs`（W8 = tc8b，預設） | 6 | 0.272 | 1.00 |
| `bs`，`BS_W8=kv`（GEMV 逐 bit 對過 kopt） | **10** | 0.250 | 1.00 |
| `bs`，W4 = kv、W8 = kv | 0 | 0.129 | 0.94 |

- 原本的假說（「`BS_W8=kv` 變體所有 kernel 都逐 bit 對過 kopt，所以 codes 必須完全相同」）**被否證**：它在 frame 10 才分岔，不是 exact。所以「0.27 只是 W8 捨入差」不是完整解釋；`tc8b` 與 `kv` 的差異（frame 6 vs 10）和 GEMV 以外的差異同時存在。
- 同樣的 `W4 = kv` 在 frame 0 就分岔（16 個 code 中 1 個不同）是預期的：kopt 的 CP W4 走 Tensor Core，`kv` 的加總順序不同。
- 不是粗糙的 wiring 錯誤：若 row／stride／step 接錯，frame 0 就會分岔；而 `BS_W8=kv` 的前 10 frames（160 個 CP code 與 10 個 Talker code）完全相同。較可能是罕見條件下的差異（例如某個 seqlen 邊界、sampler 的 tie 處理、PDL 時序、kopt 或 bserve 的非決定性），一次取樣的 near-tie 就足以放大。

【推論，靜態閱讀】我逐項比對了 `bs`（`BS_B1=1`）與 kopt 在 B = 1 的路徑，以下項目都**沒有找到差異**（所以不能靠讀程式碼指出 bug）：
GEMV 參數（kopt 的 `KOPT_NW=8`、`KOPT_SK=1`，Talker 同；`kvb` NW = 8）；Talker 的 qkv／gu 的 prologue 與殘差串接；`attn_split` 與 `talkb_attn` 的 NSPLIT = 8、MAXCH = 512；CP step 0 的 token layout、`head0` 讀第二個 token；Philox offset `(call_id·4096 + row)·V + col`、`inv_temp`、`top_k`、seed 指標；`emb.sum(1)` 的形狀；Talker 的取樣走同一個 Triton `sample_topk`。
**沒有被逐 bit 比過的地方**：kopt 的 `tc_gemv` MT = 2（CP step 0）對 `tcb` BM = 2、PRO = 1／2 的 prologue（只對過 MT = 1）；kopt `k_sample` 對 `kb_sample`（兩者各自只對過 Triton）；兩條路徑各自的 run-to-run 決定性。

**diag_vs_kopt 結果**【實測，本機，`batch12_diag_vs_kopt.json`，teacher-forced 40 frames，同一串 codes】

| 比較（對 kopt） | CP logits 逐 bit 相同 | Talker logits 逐 bit 相同 | 備註 |
|---|---:|---:|---|
| 對照：kopt 再跑一次 | 600 / 600 | 41 / 41 | 決定性成立，沒有 race |
| `bs`，`BS_W8=kv` | 330 / 600 | 41 / 41 | step 0 就有 2 / 40 個 frame 不同（max abs 0.125），逐 step 累積 |
| `bs` 預設（tc8b） | 13 / 600 | 41 / 41 | 預期：W8 加總順序不同 |

【推論，已修】Talker 完全相同、對照組決定性成立，差異只在 CP。原因是矩陣的 kernel 種類不一致：kopt 的 `KOPT_TC_MATS` 預設只有 `qkv,gu,down` 走 Tensor Core，CP 的 attention 輸出 `o` 留在 CUDA-core `kv_gemv`；bserve 卻把所有 W4 都走 `tcb_gemv`。`tcb` 與 `kv_gemv` 單獨都對過 kopt（`o` 的 `tc` 列對的是 `tc_gemv`，不是 kopt 實際用的 `kv_gemv`），所以孤立測試看不出來。step 0 之後 KV cache 帶著差異，所以逐 step 擴大。
修正：`bserve.install` 依 `BS_TC_MATS`（預設沿用 `KOPT_TC_MATS`，`qkv,gu,down`）決定 W4 哪些走 `tc`，其餘走 `kv`。【實測，本機，commit 925bbe4，`batch_fix_diag_vs_kopt.json`／`batch_fix_test_gpu_e2e.json`】修正後 `bs W8=kv` 的 CP logits **600 / 600**、Talker logits **41 / 41** 逐 bit 與 kopt 相同（`bs W8=kv` 再跑一次也相同）；e2e `bs_W8kv_B1_vs_kopt` **codes 60 frames 完全相同**（一致率 1.0）。預設 `tc8b`（W8 走 Tensor Core）仍在 frame 6 分岔（一致率 0.275），這是 W8 加總順序不同造成的預期差異，分布層級等價由 §7.3 的 TV 判斷。結論：B = 1 經 batched kernel 與 kopt 的唯一差異就是 W8 的捨入順序，沒有剩下的 bug。

---|---|---|
| `bs_W8kv_B1_vs_kopt`（`BS_B1=1;BS_W8=kv`） | **codes 完全相同**（`identical: true`） | 這個變體的所有 GEMV、attention、sampler 都已逐 bit 對過 kopt；若不相同，代表 GEMV 以外還有差異（RMSNorm／embedding 加總／step 0 chain），那才是需要修的 bug |
| `bs_W4kv_W8kv_B1_vs_kopt` | 可能不同（W4 的 kv 與 kopt 的 tc 加總順序不同） | 對照 |
| `bs_tc_B1_vs_kopt`（預設） | 不完全相同；看 `first_mismatch_frame`、`first_frame_code_agreement` | 一致率 0.27 的細節 |
| `control_kopt_seed123_vs_seed124` | 接近 chance | 對照：不同隨機數的一致率下界 |

若 `bs_W8kv_B1_vs_kopt` 相同，結論是：兩條路徑的差異完全來自 W8 `tc8b` 與 `kv_gemv` 的捨入差，分布層級的等價性由 `batched_tv.py`（步驟 5，TV vs BF16，`bs` 與 `bs-kv`）判斷，不需要「修成一致」。

---

### 7.3　步驟 3–8 本機結果（RTX 5070 Ti，commit c3983ab）【實測】

**靜態 batch 掃描**（`batch38_bench_batch.json`，同一句、固定長度，step ms 取斜率）：

| mode | B = 1 | B = 2 | B = 4 | B = 8 |
|---|---:|---:|---:|---:|
| bf16，ms/step ↓ | 5.71 | 6.97 | 7.34 | 7.68 |
| q（只有 shim），ms/step ↓ | 2.73 | 5.37 | 7.35 | 7.69 |
| **bsk**，ms/step ↓ | **2.01** | **2.28** | **2.76** | **3.76** |
| **bsk**，frames/s ↑ | 499 | 879 | 1449 | **2126** |
| bsk，每請求 RTF ↓ | 0.025 | 0.029 | 0.035 | 0.047 |
| bsk-kv（W8 走 CUDA core），ms/step ↓ | 1.97 | 2.33 | 2.84 | 4.28 |

- B = 8 吞吐 2126 frames/s，是 BF16（1042）的 2.04×、q（shim only，B > 1 退回 BF16）的 2.04×；每請求的 inter-frame 時間 3.76 ms（RTF 0.047）。【估算】先前的 3.30 ms 偏樂觀約 14%。
- W8 的 Tensor Core（tc8b）在 B = 8 比 CUDA core 快 12%（3.76 vs 4.28 ms），B ≤ 2 相近，預設 `BS_W8=tc` 正確。
- `prof_batch`：B = 8 時 GEMV 佔 GPU 時間約 78%（profiler 下 gpu 8.39 ms/step，絕對值被 profiler 放大），attention 14%，sampler 3%；kernel 數隨 B 不變（428 個 GEMV、103 個 attention）。

**品質**（`batched_tv.py`，6 個 EVAL prompt，teacher-forced 對 BF16）：batch B = 6 與 6 × B = 1 一致（CP TV 0.4154 vs 0.4154；Talker TV 0.0150 vs 0.0158），CP TV 與 kopt B = 1 參考值 0.4176 同級。→ batching 本身沒有改變分布。

**Code2Wav**（`bench_c2w_batch.py`，graphed streaming，precompute）：

| B × N frames | 1×1 | 1×4 | 4×4 | 8×1 | 8×4 | 8×8 |
|---|---:|---:|---:|---:|---:|---:|
| ms/呼叫 ↓ | 2.40 | 3.19 | 5.04 | 3.63 | 6.96 | 11.98 |
| ms/frame ↓ | 2.40 | 0.80 | 0.31 | 0.45 | 0.22 | 0.19 |

擬合：固定 **2.52 ms ＋ 0.146 ms/frame**。固定成本確實與 B 無關（先前假說成立），但每 frame 成本比 arch_lab 單路的 0.18 低。非串流整句 batched decode：0.28 → 0.22 ms/frame（B = 1 → 8）。

**服務曲線**（`sim_serve.py`，step 表與 Code2Wav 表都用上面的實測值；模擬，不是實測的負載測試）：

| 政策 | Bmax = 1 | Bmax = 2 | Bmax = 4 | Bmax = 8 |
|---|---:|---:|---:|---:|
| 各請求 chunk 相位（預設），飽和 frames/s ↑ | 352 | 531 | 760 | 1055 |
| Code2Wav 對齊每 4 步，飽和 frames/s ↑ | 351 | 600 | 943 | **1310**（▲24%，105× realtime） |
| 對齊每 4 步，低負載（2–5 req/s）TTFA p50 ms ↓ | 580（2 req/s 已排隊） | 15 | 14–20 | **14–18** |

Bmax = 8、每秒 10 個請求時 TTFA p50 1.2 s、p95 3.9 s（已超出容量）；Bmax = 8 在 5 req/s（58× realtime）仍是 18 ms／27 ms。underrun 全為 0。

**真實 engine 負載測試**（`bench_serve.py`，只算生成，不含 Code2Wav；第一次 Bmax = 8 crash，原因是每個 engine 重配 `g._cp_seqlens`、kopt 快取的裸指標懸空，已改成 process-wide 常數，925bbe4 重跑通過）與總表：

| Bmax | 靜態 batch step ms ↓ | 靜態 frames/s ↑ | engine 飽和 frames/s ↑（40 req/s） | 飽和 audio×realtime ↑ | 低負載 TTFF p50 ms ↓（5 req/s） | 模擬含 Code2Wav 飽和 frames/s ↑（對齊每 4 步，實測表） | 品質 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2.01 | 499 | 425 | 34× | 570（已排隊） | 351 | 基準（kopt） |
| 4 | 2.76 | 1449 | 1145 | 92× | 13 | 943 | 與 B = 1 逐 bit 相同* |
| 8 | 3.76 | 2126 | **1581** | **126×** | 13 | 1310 | 與 B = 1 逐 bit 相同* |

\* 【實測】row 0 在 B = 2／4／8 與 B = 1 的 60 frames 完全相同；6 個 EVAL prompt 的 batch B = 6 與 6 × B = 1 的 TV 一致（CP TV 0.4154 vs 0.4154，Talker TV 0.0150 vs 0.0158），CP TV 與 kopt 參考 0.4176 同級。品質不隨 Bmax 改變。
engine 飽和值是靜態 batch 的 74–80%（Bmax = 4：1145／1449；Bmax = 8：1581／2126）：bucket 不是每步都滿（Bmax = 8 在 40 req/s 有 574／712 步跑滿 8 列），加上每個請求約 6–9 ms 的 BF16 prefill 會擋住 decode。engine 的 Bmax = 8 inter-frame 時間 4.3 ms（靜態 3.76 ms）。

## 8　已知限制與開放問題

| # | 問題 | 影響 | 建議 |
|---|---|---|---|
| 1 | Prefill 仍是每列 eager BF16，且會擋住 decode（每個請求約 6.4 ms） | 高負載時每次加入請求，其他 7 列都停約 2–3 步 | chunked prefill 或把 prefill 也 batch／graph 化 |
| 2 | Code2Wav 尚未接進 engine（engine 只輸出 codes） | e2e 數字目前只有模擬 | 依 §5 做「對齊每 K 步」的 batched Code2Wav，再評估 side stream |
| 3 | 和 kopt 一起安裝時，CP 權重有兩份打包格式（kopt 用於 B = 1，bserve 用於 B > 1） | 顯存多一份（W4 CP 約 42 MiB），L2 會互相擠 | 若實測 bserve BM = 1 與 kopt 同速，直接用 bserve 處理 B = 1（`BS_B1=1`） |
| 4 | 取樣 codes 依 slot index 而定 | 同一請求不同 slot 結果不同（分佈相同） | 若需要可重現，把 Philox offset 改用 request id |
| 5 | §4、§5 的估算表已被 §7.3 的實測取代（B = 8 為 3.76 ms，不是 3.30 ms） | 只剩 §7.3 的服務曲線仍是用實測表的模擬 | 接上 Code2Wav 後做真實 e2e 負載測試 |
| 6 | kopt 懸空指標（§6） | 本 branch 基底的 kopt 尚未含 F1 修正 | 合併時以 `review/cp-opt-correctness` 的修正為準 |

---

## 9　下一步（依優先順序）

1. **本機跑 `run_all.sh` 步驟 1–2**，確認 kernel 正確，再跑 3–8。
2. 用實測 step 表與 Code2Wav 表重算 §5，替換本報告的所有【估算】曲線。
3. 若 `tc8b` 比 `kvb` 快，Talker／codec head 預設走 TC（目前預設就是 `BS_W8=tc`）；反之改預設。
4. 把對齊式 batched Code2Wav（`RowStreamingCode2Wav` + 每 K 步一次的 graph）接進 engine，量真正的 e2e。
5. 若 Bmax = 8 的長句 Talker attention 佔比明顯（§4.1），評估 batch 路徑的 FP8 KV。

---

## 附錄 A　檔案

| 檔案 | 用途 |
|---|---|
| `bserve.cu` | batched kernels（附在 kopt 的 `cp_load.cuh` + `kopt_cp.cu` 之後編譯） |
| `bserve.py` | NVRTC 編譯、launch、`BShim`／`BatchCP`／`BatchTalker`、`install()` |
| `bserve_ref.py` | 權重打包（`tc4_pack`、`tc8_pack`、`interleave`）、lane-level emulator、參考實作 |
| `engine.py` | continuous batching engine |
| `c2w_batch.py` | per-row streaming Code2Wav |
| `compile_check.py` | NVRTC × arch × config 編譯矩陣 |
| `test_bserve_gpu.py`、`sanitize_run.py` | GPU 正確性測試 |
| `bench_batch.py`、`prof_batch.py`、`batched_tv.py`、`bench_c2w_batch.py`、`bench_serve.py` | GPU benchmark |
| `sim_serve.py` | 服務模擬器（CPU） |
| `bcommon.py`、`run.sh`、`run_all.sh` | 共用工具、docker + GPU 鎖、一鍵執行 |
| `tests/` | CPU 測試（30 項）與 CPU mock backend |
| `results/` | CPU 產出：編譯檢查、模擬估算 |

## 附錄 B　環境變數

| 變數 | 值 | 說明 |
|---|---|---|
| `BS_W4` | `tc`（預設）／`kv` | W4 GEMV 用 Tensor Core 或 CUDA core |
| `BS_W8` | `tc`（預設）／`kv` | W8 GEMV 同上 |
| `BS_PDL` | `1`（預設）／`0` | PDL（cc ≥ 9） |
| `BS_B1` | `0`（預設）／`1` | B = 1 是否也走 batched kernel |
| `BS_SAMPLE` | `cuda`（預設）／`torch` | CP sampler |
