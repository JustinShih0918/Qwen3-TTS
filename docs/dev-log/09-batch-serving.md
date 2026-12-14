# H 線：Batch ≤ 8 多請求服務

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。

**狀態**：✅ 正確性與吞吐已實測，已併入 `cp-opt`；⚠ Code2Wav 尚未接進 engine、racecheck 未完成｜程式：`benchmarks/batch_lab/`｜報告：[`benchmarks/batch_lab/BATCH_SERVING_zh-TW.md`](../../benchmarks/batch_lab/BATCH_SERVING_zh-TW.md)｜原分支頭 `exp/batch-serving` `e20cd64`｜GPU 原始結果：`benchmarks/batch_lab/results/`

**問題**：改動前 batch > 1 全退回 BF16（quant_lab shim 只攔 1 列、kopt 只做 B = 1）。
**做法**：新 kernels（W4／W8 Tensor Core GEMV，W8 用 exact nibble split；CP／Talker attention；`kb_sample` 與 Triton 同 Philox 定址；BM 1–16）＋ continuous batching engine（`engine.py`，per-bucket 1／2／4／8 CUDA Graph）＋ Code2Wav batch 化分析。

**開關**（`bserve.install(tts)` 之後才生效；預設不安裝，不影響 B = 1 的 kopt 路徑）：

| 變數 | 值 | 說明 |
|---|---|---|
| `BS_W4` | `tc`（預設）／`kv` | W4 GEMV 走 Tensor Core 或 CUDA core |
| `BS_TC_MATS` | 預設沿用 `KOPT_TC_MATS`（`qkv,gu,down`） | 哪些 W4 矩陣走 `tc`，其餘走 `kv`；與 kopt 一致才能逐 bit 對齊 |
| `BS_W8` | `tc`（預設）／`kv` | W8 GEMV；`kv` 與 kopt 逐 bit 相同，`tc` 在 B = 8 快 12% |
| `BS_PDL` | `1`（預設）／`0` | PDL（cc ≥ 9） |
| `BS_B1` | `0`（預設）／`1` | B = 1 是否也走 batched kernel |
| `BS_SAMPLE` | `cuda`（預設）／`torch` | CP sampler |

**正確性**【實測】：
- `test_gpu_all`：kernels 0 failures（worst rel err 0.0034）、attention exact、`kb_sample` 2000 trials 0 mismatch、row 0 在 B = 2／4／8 與 B = 1 的 60 frames 逐 frame 相同、graph = eager；memcheck／synccheck 0 errors。
- **B = 1 與 kopt 逐 bit 對齊**（`diag_vs_kopt`，teacher-forced 40 frames）：修正 `BS_TC_MATS` 後，`bs W8=kv` 的 CP logits **600／600**、Talker logits **41／41** 與 kopt 相同；e2e 60 frames codes 完全相同。預設 `tc8b`（W8 走 Tensor Core）因加總順序不同在 frame 6 分岔，屬預期的捨入差。
- 品質：batch B = 6 與 6 × B = 1 的 TV 一致（CP 0.4154 vs 0.4154；Talker 0.0150 vs 0.0158），CP TV 與 kopt 參考 0.4176 同級。

**吞吐**【實測，生成部分；含 Code2Wav 的欄位為用實測表的模擬】：

| Bmax | 靜態 batch ms/step ↓ | 靜態 frames/s ↑ | engine 飽和 frames/s ↑（40 req/s） | 飽和 audio × realtime ↑ | 低負載 TTFF p50 ms ↓（5 req/s） | 模擬含 Code2Wav 飽和 frames/s ↑ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.01 | 499 | 425 | 34× | 570（已排隊） | 351 |
| 4 | 2.76 | 1449 | 1145 | 92× | 13 | 943 |
| **8** | **3.76** | **2126** | **1581** | **126×** | **13** | **1310** |

- B = 8 靜態吞吐是 BF16 batch（1042 frames/s）的 2.04×；engine 飽和值是靜態的 74–80%，因 bucket 不是每步都滿，加上每個請求約 6–9 ms 的 eager BF16 prefill 會擋住 decode。
- Code2Wav（graphed streaming）擬合：固定 **2.52 ms** ＋ 0.146 ms/frame，固定成本與 B 無關 → 必須「所有列對齊每 K 步一次」才不會吃掉 batch 的收益（對齊每 4 步：Bmax = 8 飽和 1055 → 1310 frames/s，▲24%）。

**整合回歸（12/14）**：`test_bserve_gpu.py all` 與 `diag_vs_kopt.py` 在整合後的樹上重跑，結果見 [README §6](README.md#6整合回歸測試1214)。

**已知限制**：
1. **Code2Wav 尚未接進 engine**（engine 只輸出 codes），含 Code2Wav 的數字只是模擬。
2. prefill 仍是每列 eager BF16，會擋住其他列的 decode（每個請求約 6.4 ms）。
3. 和 kopt 一起裝時 CP 權重有兩份打包格式（約多 42 MiB）。
4. 取樣結果依 slot index 而定（分布相同，但同一請求換 slot 結果不同）。
5. racecheck 被 Docker VM host OOM 中止，未完成（見 [pitfalls](pitfalls.md)）。

**下一步**：把對齊式 batched Code2Wav（`c2w_batch.py` 的 `RowStreamingCode2Wav` + 每 K 步一次的 graph）接進 engine，做真正的 e2e 負載測試；prefill 改用 [07](07-prefill-ttfa.md) 的 graph 或 chunked prefill。
