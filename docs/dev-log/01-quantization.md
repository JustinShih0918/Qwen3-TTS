# A 線：量化（QAD、W4／W8 GEMV）

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 12/14 起所有研究線（除 NF4）都已併入 `cp-opt`，程式在 `benchmarks/<lab>/`；分支對照見 [branches-and-backups.md](branches-and-backups.md)。

**狀態**：✅ 已實測｜程式：`benchmarks/quant_lab/`（在 `cp-opt`）

**做了什麼**：獨立量化實驗室，依序試 RTN → clip → GPTQ → GPTAQ → **QAD**（KL 蒸餾），另試 SINQ、NVFP4、NF4、keep-k、FP8 KV。
**位置**：`benchmarks/quant_lab/`、`benchmarks/QUANT_OPTLOG_zh-TW.md`（優化日誌）、`benchmarks/quant_lab/README.md`。**狀態**：✅ 已進 `cp-opt`。

CP stack（W4 g64，4.5 bit/param）的量化器比較【實測】：

| 量化器 | CP TV ↓ | CP argmax 一致 ↑ | 需要新 kernel？ |
|---|---:|---:|---|
| absmax RTN | 0.417 — | 0.428 — | 否 |
| clip + GPTQ | 0.265 ▼36%🟢 | 0.597 ▲40%🟢 | 否 |
| clip + GPTAQ α = 0.5 | 0.229 ▼45%🟢 | 0.645 ▲51%🟢 | 否 |
| NVFP4 + Four Over Six + GPTQ | 0.229 ▼45%🟢 | 0.652 ▲52%🟢 | 需 FP4 decode GEMV |
| NF4 + GPTQ | 0.218 ▼48%🟢 | 0.672 ▲57%🟢 | 需 LUT GEMV |
| **QAD INT4（採用）** | **0.158 ▼62%🟢** | **0.748 ▲75%🟢** | **否（格式與 INT4 完全相同）** |
| QAD NF4 | 0.132 ▼68%🟢 | 0.792 ▲85%🟢 | 需 LUT GEMV（[10-negative-results（NF4）](10-negative-results.md)：實測慢） |

**QAD 做法**：以 BF16 為 teacher，對 15 個 head 的 logits 做 KL（T = 0.9），STE + 可學 scale，從 clip-GPTQ 初始化；約 3 萬 frame 的 BF16 取樣資料（不含評測句），訓練 30–70 秒。lr 3e-5、3000 步最佳（0.1584）；lr 1e-4 變差（0.227），lr 1e-5 欠擬合（0.179）。Talker W4 也做了 QAD：Talker TV 0.0749 → 0.0600；lr 1e-4 會發散。

**推薦配置與決策**：

| 決策 | 理由 |
|---|---|
| CP stack：INT4 g64 + QAD | TV 0.265 → 0.158，格式與速度不變；g32 只再降 0.02 但多讀 5% |
| CP 15 個 heads：W8 | W8 RTN TV 0.014（≈ 噪音底）；W4 heads 約 0.05 |
| CP 2-token prefill 改走 GEMV | 省掉每 frame 讀約 150 MiB BF16 stack |
| Talker：W8，不用 W4 | W4 只再省約 0.19 ms，且出現過 1/288 中文亂碼 |
| 不採用 SINQ、NVFP4、keep-k、FP8 KV、GPTAQ α = 1 | 見 [10-negative-results](10-negative-results.md) |

**驗證**：`test12` 重測 CP TV 0.157–0.159，與 dev6（0.159–0.161）一致，沒有選擇偏差的跡象（配對差異 QAD − clip-GPTQ：test12／sampled −0.115 [−0.124, −0.107]）。
**下一步**：Talker W4 + QAD 是「可選」，要正式採用需多 seed 與更大樣本（0/288 亂碼的上界約 1%）；UTMOS／人耳聽測從未做。
