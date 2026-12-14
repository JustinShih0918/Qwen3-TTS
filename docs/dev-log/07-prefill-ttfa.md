# I 線：Prefill TTFA

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。

**狀態**：✅ 已實測，已併入 `cp-opt`｜程式：`benchmarks/prefill_lab/`｜報告：[`benchmarks/prefill_lab/PREFILL_TTFA_zh-TW.md`](../../benchmarks/prefill_lab/PREFILL_TTFA_zh-TW.md)｜原分支頭 `exp/prefill-ttfa` `faa7c79`

**開關**：預設不啟用，要在程式內呼叫（不改 `qwen_tts/`）：

```python
import fast_prompt as FP, prefill_graph as PG           # PYTHONPATH 加 benchmarks/prefill_lab 與 benchmarks/arch_lab
FP.install(tts)                                          # host 端 prompt builder cache
PG.install(tts, mode="graph", bucket=16)                 # Talker prefill + 第一個 token 進 CUDA Graph；bucket=0 為 exact 長度
# 之後再裝 arch_lab 的 StreamingRunner（見 06），它會自動接上 prefill engine
```

**診斷**【推論，已由實測印證】：prefill 是 **host-bound**：28 層 × 約 9 個 kernel（約 260 個）由 Python 逐個 launch，每層約 175 µs，28 層約 4.9 ms；GPU 的權重讀取下限約 1.1 ms。與 CP、Code2Wav 是同一種病（小 kernel 串接＋eager dispatch）。

**結果**【實測，RTX 5070 Ti，kopt 全開，首包 1 frame、`first_serial` + side stream，7 trials × 2 rounds 中位數】：

| 項目 | medium ↓ | long ↓ |
|---|---:|---:|
| prefill（e2e 內） | 4.86 → **2.35 ms**（▼52%🟢） | 5.32 → **2.90 ms**（▼45%🟢） |
| host 準備（`generate` 進入 → generator 進入） | 1.52 → **0.39 ms**（▼74%🟢） | 1.55 → **0.36 ms**（▼77%🟢） |
| **TTFA（GPU 時間軸）** | **10.99 → 7.39 ms（▼33%🟢）** | **11.58 → 7.92 ms（▼32%🟢）** |
| TTFA 含 tokenizer（`ttfa_api`） | 11.34 → 7.75 ms（▼32%🟢） | 12.09 → 8.41 ms（▼30%🟢） |

- 7.39 ms 的組成：host 0.39 + prefill 2.35 + 第一個 frame 與 Code2Wav 4.60。
- **正確性**：exact 與 bucket 16 的 prefill graph 在 fast／kopt 兩條路徑上都與原版**逐 bit 相同**；prompt builder codes 14/14、長度 sweep 24/24 與原版相同。
- **prefix K/V 重用不採用**：不是 bit-identical（剩餘列的 GEMM M 不同，K/V 最大相對誤差 2.7e-2，greedy codes 8 frames 內分歧），medium 只多省約 0.3 ms、long 沒有。預設關閉。
- **不做**：prefill 改走 W8／W4 GEMV（L = 64 要讀 4 遍 W8 > BF16 一遍，負收益）；prefill 與第一個 CP frame 合成一張 graph（< 0.05 ms）。

**整合回歸（12/14，`integrate/cp-opt`）**：`test_prefill_gpu.py` 在整合後的樹上重跑，結果見 [README §6](README.md#6整合回歸測試1214)。

**限制與下一步**：
- bucket 16 的每個 bucket 都要在啟動時 warm up，否則第一個請求要付 capture 成本。
- 剩下 4.6 ms 是第一個 frame（Talker + CP 約 2.4 ms）與首包 Code2Wav（約 2.2 ms）；再往下要靠更小的首包 Code2Wav graph 或 Code2Wav kernel 本身（見 [HANDOFF](HANDOFF.md) 下一步）。
- prefill 本身已接近 cuBLAS GEMM 的時間；W8 dequant-GEMM（M ≤ 128 的 Tensor Core GEMM 直接讀 W8）是剩下唯一能降 prefill GPU 時間的方向，尚未做。
