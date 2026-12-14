# B 線：CP 瓶頸診斷（小 kernel latency，不是權重重讀）

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 12/14 起所有研究線（除 NF4）都已併入 `cp-opt`，程式在 `benchmarks/<lab>/`；分支對照見 [branches-and-backups.md](branches-and-backups.md)。

**狀態**：✅ 已實測｜程式：`benchmarks/cp_reuse_lab/`（在 `cp-opt`）

**問題**：CP 每 frame 15 步是否重複讀 15 次權重？**結論**：不是；瓶頸是小 kernel 串接的 latency【實測】。

| 實驗 | 結果 |
|---|---|
| 冷／暖對照（有無先跑 Talker 把 CP 權重沖出 cache） | CP 每次呼叫約 2.0 ms，冷暖幾乎相同 |
| DRAM 流量 | 實模型 CP 約 235 MB（L2 hit 73%）；純 GEMV 微基準只有 84 MB（hit 90%）；多出的約 150 MB **來源未歸因** |
| L2 persisting window | DRAM 反增 84 → 240 MB（▲186%🔴），CP ms ▲3%🔴 |
| L2 evict hint | ±2%，無收益 |
| 每 frame kernel 數 | 整 frame 1128；Talker + 其他 320；**CP 約 810（差值法 808；舊筆記的「約 870」是估計）** |
| kernel 時間 | packed GEMV 448 次 × 3.58 µs；flash-attn 131 次；CP 佔 kernel 時間約 58% |
| Roofline（fused 2.94 ms） | 大 GEMV 偏 memory（DRAM 48–62% peak）；小 GEMV／attention／sampling 是 **latency**（occupancy 8–27%、DRAM <42%）；gap／相依約 9.5% |
| 流量下限 | 每 frame 約 600 MB，@ 768 GB/s 下限約 0.80 ms；實測 2.94 ms，**差距是 latency** |

**意義**：量化降的是頻寬需求，但此時頻寬已閒置，所以「再少讀幾個 bit」（W3／W2、更大 group）幾乎不會變快。後續所有 kernel 工作都以「減少依序執行的 kernel／等待」為目標。
**文件**：`benchmarks/cp_reuse_lab/CP_BOTTLENECK_PROFILING_zh-TW.md`；`/mnt/project-files/BOTTLENECK_ROOFLINE_zh-TW.md`。
**未完**：多出的約 150 MB DRAM 流量來源；4090（L2 72 MiB）上的 L2 全駐留 path（`cp_reuse_lab/run_4090.sh` 已備）。
