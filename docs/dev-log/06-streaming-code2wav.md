# F 線：Streaming Code2Wav 與 TTFA

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 12/14 起所有研究線（除 NF4）都已併入 `cp-opt`，程式在 `benchmarks/<lab>/`；分支對照見 [branches-and-backups.md](branches-and-backups.md)。

**狀態**：✅ 已實測；採用 `s1x16_fsp`｜程式：`benchmarks/arch_lab/`（已併入 `cp-opt`；原分支 `exp/arch-opportunities` `bd7e363`）

**報告**：`benchmarks/arch_lab/ARCH_OPPORTUNITIES_zh-TW.md`。原分支頭 `bd7e363`（基於 `cp-opt` 509f9d3，已併入）。

**TTFA 組成**（kopt，proxy 29.3 ms）：生成 16 + Code2Wav 13.2；prefill 4.97、host 準備 1.56 ms【實測】。

| 項目 | 結果 |
|---|---|
| **Exact stateful streaming Code2Wav + CUDA Graph** | 解 4 frames 12.5 → 3.0 ms，1 frame 12.7 → 2.2 ms；SNR 33.5 dB 等於 bf16 noise floor；repo 原本的 `chunked_decode` **不 exact** |
| 成本模型 | 固定約 2.45 ms + 0.18 ms/frame；每個 graph node 約 4 µs |
| e2e：同 stream 首包 1 frame | TTFA 28.5 → 11.2 ms，但生成慢 29% |
| e2e：side stream、chunk 16 | TTFA 14.5 ms，最後音訊早 4%，生成慢 4% |

**第 3 輪（兩者兼得）**【實測，7 trials × 2 rounds，medium／long】：

| 變體 | TTFA ms ↓ | 生成 ms/frame ↓ | 最後音訊 ms ↓ | codes == ref |
|---|---:|---:|---:|---|
| ref（4 frames 後整段 decode） | 28.8／29.8 — | 2.33／2.40 — | 379／814 — | — |
| `s1x16_ov`（side stream） | 14.7／15.3 ▼49%🟢 | 2.45／2.54 ▲5%🔴 | 369／792 ▼3%🟢 | 14/14 |
| `s1x16_ovp`（+ priority） | 20.3／20.7 ▼31%🟢 | 2.41／2.50 ▲3–4%🔴 | 366／779 ▼4%🟢 | 14/14 |
| `s1x16_fs`（首包在生成 stream 串行） | 11.2／11.4 ▼61%🟢 | 2.45／2.53 ▲5%🔴 | 370／788 ▼3%🟢 | 14/14 |
| **`s1x16_fsp`（`fs` + priority，推薦）** | **11.1／11.4 ▼61%🟢** | 2.42／2.51 ▲4–5%🔴 | **368／782 ▼3–4%🟢** | 14/14 |
| `s2x16_fsp` | 13.9／14.3 ▼53%🟢 | 2.43／2.52 ▲4–5%🔴 | 370／783 ▼3–4%🟢 | 14/14 |

**限制**：TTFA 是 GPU 時間軸（不含 tokenizer 與 API 層）；對照組首包是 4 frames，同樣 1 frame 比約 ▼49%；**單用 priority 反而讓 TTFA 退到 20 ms**，必須搭配 `first_serial`。
**負面結果**：每 frame host sync 只有約 20 µs（lagged EOS ▼0.8% ≈；0.47 ms「大 gap」是 CUPTI profiler 假象）；CP Jacobi 平均 10.06 pass（vs 15 步）、前一 frame 當 draft 接受 0.05 → no-go。
**檔案**：`benchmarks/arch_lab/results/`（`stream_r3.json` 等）；126 項 CPU 測試在 `arch_lab/tests/`（要在 lab 目錄內跑）。
**已疊加**：[07-prefill-ttfa](07-prefill-ttfa.md) 的 prefill graph 是量在 `fsp` 之上，TTFA 再從 11.0 降到 7.4 ms（medium）。
**下一步**：Code2Wav 本體（固定約 2.45 ms／呼叫、非串流整句約 47 ms）是最大的未優化區塊；`StreamingRunner` 補逐 chunk 的 callback／queue；batch 時 Code2Wav 會成為吞吐瓶頸（[09-batch-serving](09-batch-serving.md)）。
