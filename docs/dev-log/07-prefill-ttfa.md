# I 線：Prefill TTFA

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 研究分支（`review/*`、`exp/*`）已從 origin 刪除並存於備份 bundle，還原方式見 [branches-and-backups.md](branches-and-backups.md)。

**狀態**：⏳ 待 GPU（目前為【估算】）｜程式：`benchmarks/prefill_lab/`（備份分支 `exp/prefill-ttfa` `26b7eeb`）

**報告**：`prefill_lab` 內與 `/mnt/project-files/prefill_ttfa/PREFILL_TTFA_zh-TW.md`。已刪除的分支頭 `26b7eeb`（基底 `cc15340`；推送說明 `README_push.md`）。

**診斷**【推論】：prefill 是 **host-bound**：28 層 × 約 9 個 kernel（約 260 個）由 Python 逐個 launch，每層約 175 µs，28 層約 4.9 ms，與實測 4.86–5.31 ms 吻合；GPU 的權重讀取下限約 1 ms。與 CP、Code2Wav 同一種病。

| 方向 | 預期【估算】 | 狀態 |
|---|---|---|
| Talker prefill 進 CUDA Graph（exact 或 bucket 16） | prefill 4.9–5.3 → 2.0–2.6 ms（▼50–60%） | 已實作，CPU 18 項通過；exact 預期 bit-identical，bucket 為 bf16 等級差異 |
| host 準備 cache（prompt builder） | 1.5 → 0.4–0.6 ms | 已實作，與原版 bit-identical（CPU，11 種 prompt） |
| prefix K/V 重用 | ≤ 0.1 ms | 已實作，預設關 |
| prefill 改用 W8／W4 GEMV | 負收益（L = 64 要讀 4 遍 W8 > BF16 一遍） | ❌ 不做 |

預期 TTFA（首包 1 frame）11.2 → 約 7–8 ms。**回填前不可當成果引用。**
**待跑**：`cd benchmarks/prefill_lab && ./run_all.sh`（約 20–30 min）：正確性（`test_prefill_gpu.py`）→ micro → e2e；結果放 `/mnt/project-files/prefill_ttfa/results/`。bucket 非 bit-identical，需用 TV 檢查；與 `priority` stream 並用的 graph capture 沒實測過。
