# 12　W8 Talker prefill 與 install 冪等化（HANDOFF §6 #3、#6）

> 12/15，RTX 4090（sm_89，無 PDL）。所有數字都是同一張卡、同一天的實測；5070 Ti 的舊數字不混用。

## 1　W8 Talker prefill（HANDOFF #3）

### 問題

koptT 的 decode 已經讀 W8 的 Talker 權重（`T8`），但 prefill（S > 1）在 `FG.F` shim 裡走 `TF.linear`，也就是另一份 **BF16** 權重的 cuBLAS GEMM。prompt 只有 37–77 個 token（M 很小），所以 prefill 的 GEMM 是 memory-bound：28 層 × 15.7 M 參數 = 440 M 參數，BF16 讀一次是 880 MB，以 4090 約 1 TB/s 的頻寬計算，下限約 0.9 ms，占 prefill 2.05 ms 的將近一半。

### 做法

`benchmarks/prefill_lab/w8_prefill.py`（Triton）：

- `_w8_gemm_kernel`：x `[M, K]` BF16 × q `[N, K]` int8 → 在 kernel 裡把 int8 轉成 BF16 再做 `tl.dot`（fp32 累加），epilogue 乘上 per-row scale。權重讀取量減半。
- 同時支援 kopt 的 P1 interleaved layout（`KvOp`，`KOPT_GEMV=v128` 時原本的 `[N, K]` layout 會被釋放）：載入時把 k 位址換算成 interleaved 位置（`KV_LAYOUT=True`），兩種 layout 讀的是同一份 bytes，結果逐 bit 相同（`test_w8_gemm_kopt_layout`）。
- `install(tts)` 只包 Talker 的 4 個矩陣 × 28 層 = 112 個 W8 op 的 shim `linear`：row 數在 2 到 256 之間時走 W8 GEMM，單列（decode）仍走原本的 GEMV。必須在 prefill graph capture **之前**安裝，graph 才會錄進 W8 kernel（`pcommon.apply_variant` 的 `w8` 變體已處理）。

### 結果：TTFA【實測】

`PF_VARIANTS=fp+g16,fp+g16+w8`，koptT + prefill graph + fused streaming Code2Wav（`ARCH_SNAKE=fused`），2 rounds × 7 trials，兩個 round 數字幾乎一樣。結果檔：`benchmarks/c2w_lab/results/ttfa_w8.{json,log}`。

| 句子 | prefill ms ↓（BF16 → W8） | TTFA ms ↓（BF16 → W8） | 變化 |
|---|---:|---:|---:|
| medium（L = 37） | 2.05 → **1.79** | 5.86 → **5.60** | prefill ▼12.7%、TTFA ▼4.4% |
| long（L = 77） | 2.27 → **2.15** | 6.10 → **5.99** | prefill ▼5.3%、TTFA ▼1.8% |

（最終版本含 split-K 與 `max_rows=128`。不含 split-K 的第一版是 1.76／2.12 ms，差 0.03 ms，原因是 autotune 選到不同的 config；表中採最終版本的數字。）

### Kernel profile【實測】

`bench_w8_gemm.py`：在 CUDA Graph 裡連續跑 28 次（每次用不同的權重，避免 L2 命中），以 CUDA event 計時，取中位數。有效頻寬 = 權重 bytes ÷ 時間。

| 形狀 [N, K] | M = 16 BF16 → W8 µs | M = 37 | M = 77 | M = 128 | M = 256 |
|---|---|---|---|---|---|
| qkv [4096, 1024] | 11.2 → 6.8 | 13.4 → 7.3 | 12.7 → 10.4 | 13.0 → 10.9 | 16.1 → 18.0 ❌ |
| o [1024, 2048] | 12.1 → 4.6 | 8.7 → 6.0 | 9.0 → 7.3 | 9.2 → 8.2 | 11.3 → 12.7 ❌ |
| gu [6144, 1024] | 15.8 → 9.1 | 16.9 → 11.0 | 22.0 → 16.6 | 19.5 → 16.7 | 26.0 → 31.1 ❌ |
| down [1024, 3072] | 17.7 → 6.5 | 10.8 → 8.2 | 11.3 → 9.5 | 11.4 → 10.3 | 14.4 → 16.2 ❌ |
| **28 層合計 ms** | 1.59 → **0.76** | 1.39 → **0.91** | 1.54 → **1.22** | 1.49 → **1.29** | 1.90 → 2.18 |

- **W8 只在 M ≤ 128 時贏**，所以 `install(max_rows=128)`：超過 128 列的輸入走回 BF16 cuBLAS。
- W8 kernel 的有效頻寬只有 290–690 GB/s（cuBLAS BF16 是 350–800 GB/s），權重 bytes 雖然減半，時間卻沒有跟著減半。
  - 第一個假設是 CTA 太少：o／down 的 N = 1024，配 BLOCK_N = 64 只有 16 個 CTA，而 4090 有 128 個 SM。
  - 為此加了**確定性的 split-K**：各 split 把部分和寫進 fp32 workspace，每個 tile 有一個計數器，最後到達的 CTA 依固定順序加總並把計數器歸零。仍是單一 kernel，graph replay 也安全。
  - 結果只有 M = 16／128 小幅改善，M = 37 不變。所以 CTA 數不是主因。
  - 剩下的成本推測是 int8 → bf16 的逐元素轉換，以及 B operand 在 shared memory 裡的 layout 轉換。要再往下壓，需要像 `tc8b` 那樣，把權重預先排成 mma fragment layout（屬於後續工作）。
- 端到端（上面的 TTFA 表）只省到 0.12–0.26 ms，少於上表的 0.48 ms。原因之一是 prefill graph 以 16 為 bucket（37 → 48、77 → 80 列），另外 TTFA 中的其他部分（embedding、attention、norm）不受影響。

### 品質：teacher-forced TV【實測】

W8 prefill 是**刻意**不逐 bit 相同的：prompt KV 改由量化後的權重算出，而之後每個 decode step 都會讀這些 KV。用統一 harness 的 teacher-forced TV（`repro/tv_eval.py`，真實 kernel，dev6 + held-out test12，greedy 與 sampled 兩種軌跡，95% CI 是以 prompt 為單位的 cluster bootstrap），與 BF16 比較。suite：`prefill_lab/suite_w8.json`，結果：`prefill_lab/results/w8_tv/`。

| 配置 | test12 greedy Talker TV ↓ | test12 sampled Talker TV ↓ | test12 CP TV ↓ | CP argmax ↑ |
|---|---|---|---|---:|
| koptT | 0.0138 [0.0128, 0.0149] | 0.0145 [0.0133, 0.0159] | 0.1583／0.1582 | 0.747／0.753 |
| koptT + W8 prefill | 0.0153 [0.0138, 0.0169] | 0.0159 [0.0142, 0.0177] | 0.1602／0.1600 | 0.745／0.752 |

- TV 是以第一版 kernel（不含 split-K）量測。最終版本用的是同一份量化權重，只差 fp32 的加總順序。
- Talker TV 增加約 0.0015（約 +10%），兩組 CI 有重疊；CP TV 增加約 0.002（約 +1%）。dev6 的趨勢相同。
- 這個增量比「BF16 → koptT 量化本身」帶來的 Talker TV（0.014）小一個數量級，但方向一致是變差。
- **結論**：作為 TTFA 選項（`w8` 變體），**不放進預設**。理由是收益只有 TTFA ▼1.8–4.4%，而 TV 有可量測的增加。要更明確的判斷，需要用 96 句 × 3 seed 的 WER／SIM（`run_all_ct.sh quality`，數小時）。

## 2　install 冪等化（HANDOFF #6，審查 F13）

**問題**：`install_fused`／`install_fused_talker`（`cp_reuse_lab/fused_cp.py` 與 `kopt_lab/kopt_cp.py` 各一份）包的是「當下」的 `g._code_predictor`／`talker_stack.forward`。同一個 process 裡裝第二次時，新的 closure 會把第一次的 fused closure 當成 fallback 串起來；舊 closure 的 `Launch` 物件指向的 buffer 已不再被新的 `_fused_keep` 保留。

**修正**：一律包原始的 bound method：`orig = getattr(g, "_orig_code_predictor", None) or g._code_predictor`（Talker 同理，用 `_orig_forward`）。重複安裝變成「取代」而不是「串接」。

**檢查**：`benchmarks/review_lab/check_idempotent.py`，結果在 `review_lab/results/idempotent.json`，已加進 `regression_ct.sh`。

- 情境：koptT 裝 2 次、koptT 裝 3 次、先裝 fusedT 再裝 koptT；greedy 與 sampled 各跑一遍。
- codes 必須與只裝一次時相同，而且 fallback 必須是原始的 bound method。
- 只比 codes 抓不到這個 bug：串接的 closure 只會在 fallback 形狀才被走到，而在那裡它又會再 fallback 一次，所以輸出不變。因此加了結構檢查。
- **positive control**：還原修正後檢查 → FAIL（`chained_forward=True`）；套回修正 → PASS。

## 3　重現

```bash
cd benchmarks/prefill_lab
./run_ct.sh python -m pytest -q test_w8_prefill.py                         # 28 項（含 kopt layout）
./run_ct.sh python bench_w8_gemm.py results/bench_w8_gemm.json             # kernel profile
PF_VARIANTS=fp+g16,fp+g16+w8 PF_SWEEP=0 ARCH_SNAKE=fused ./run_ct.sh python bench_prefill.py out.json
cd ../.. && ./benchmarks/repro/run_all_ct.sh prepare --suite benchmarks/prefill_lab/suite_w8.json --out X \
  && ./benchmarks/repro/run_all_ct.sh tv --suite benchmarks/prefill_lab/suite_w8.json --out X
cd benchmarks/review_lab && ./run_ct.sh python check_idempotent.py
```
