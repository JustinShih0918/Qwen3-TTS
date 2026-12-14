# E 線：Benchmark 方法審查與 repro harness

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 研究分支（`review/*`、`exp/*`）已從 origin 刪除並存於備份 bundle，還原方式見 [branches-and-backups.md](branches-and-backups.md)。

**狀態**：✅ 已實測｜程式：`benchmarks/repro/`（備份分支 `review/benchmark-methodology` `23647f5`）

**報告**：`benchmarks/BENCHMARK_METHODOLOGY_REVIEW_zh-TW.md`（鏡像 `/mnt/project-files/benchmark-review/`）。已刪除的分支頭 `23647f5`。

**會改變結論的問題**（嚴重度高）：

| 問題 | 影響 |
|---|---|
| 統計單位錯誤：只有 process 內 trials，沒有跨 process 重複 | 舊 CI 過窄；跨 session 漂移約 2% |
| 品質比較用不同 seed 的參考 | kopt 的「zh CER −0.42 [−0.83, −0.10]」是 seed C 對 seed A，**已撤回**；SIM「▲0.004🟢／▼0.005🔴」同樣撤回 |
| TV 的選擇與報告用同一組 6 句 | `test12` 重測後成立，無選擇偏差 |
| e2e 長度不受控；TTFA 只是 proxy | 以 marginal 與固定長度取代；串流 TTFA 另量 |
| `kernels/frame` 除以固定 150 | 數值不可靠，作廢 |

**harness**：一條指令重跑全配置（含 fused／kopt hook、`bf16+gemv16` ablation），記錄 repo rev、原始碼 fingerprint、qstore sha256、clock、throttle，輸出帶 ↑／↓ 與 CI 的表格；fused 配置失敗會被隔離，不拖垮整個 run。
**重跑結果**（含 F1 修正，5 rounds，無 crash，RTX 5070 Ti，SM 約 2900 MHz，0% throttle）見 [README](README.md)；原始檔在 `/mnt/project-files/rerun_*`（summary、blocks、TV、timing log）；修正前的那次 crash 前資料在 `oldrun054211_*`。

**限制（引用時必須帶上）**：
1. 跨 session 漂移約 2%（同一 BF16 配置試跑與補跑差 +2.1%），<2% 不寫成顯著；
2. koptT 的 5 輪為 2.359／2.358／2.349／2.349／2.468，第 5 輪整個 process 慢約 5%，但 clock、溫度、功率都看不出差異（process 層級原因，【推論，待驗證】）；
3. TV 只在 eager 路徑量測，沒有涵蓋 CUDA Graph replay 與 PDL（由 [04-correctness-review](04-correctness-review.md) 覆蓋）；
4. fused／kopt 的 WER／CER／SIM 已用同 seed 配對重驗（見下方〈同 seed 品質評測〉），結論是「差異小於可偵測下限」，**不是「相同」**；`fusedT／koptT vs cp4qad` 的直接配對尚未做；
5. TV 與聽感的關係未量過（UTMOS 缺）；
6. 固定開銷在 Talker fused 後減半（8.9 → 4.8 ms），原因未查明。

## 同 seed 品質評測（`run_quality`，2026-12-14）【實測】

BF16、推薦配置（`cp4qad_h8_T8`）、`+fusedT`、`+koptT` 各 3 組 seed × 96 句（英文 48／中文 48），每配置 288 clips；Δ ＝ 配置 − **同 seed** 的 BF16；CI 為以句子為 cluster 的 bootstrap；p 已對全部配置 × 指標做 Holm 校正。原始統計：[data/run_quality/](data/run_quality/quality_stats.md)。

| 配置 | WER 截斷 Δ pp ↓（MDE80） | CER 截斷 Δ pp ↓（MDE80） | 異常率 Δ pp ↓ | SIM Δ ↑（MDE80） | 判定 |
|---|---|---|---|---|---|
| cp4qad+h8+T8（推薦） | −0.22 [−2.58, +2.14]（3.36） | −0.17 [−0.35, +0.01]（0.26） | −0.35 [−1.39, +0.69] | −0.001 [−0.004, +0.002]（0.004） | ≈ |
| +fusedT | −1.31 [−3.22, +0.24]（2.47） | −0.10 [−0.28, +0.10]（0.28） | −0.69 [−1.74, +0.00] | +0.002 [−0.000, +0.004]（0.003） | ≈ |
| +koptT | −1.35 [−3.27, +0.10]（2.39） | −0.10 [−0.32, +0.15]（0.35） | −0.35 [−1.39, +0.69] | +0.000 [−0.002, +0.003]（0.004） | ≈ |

- 15 個配置 × 指標組合在 Holm 校正後全部 p = 1.000。能寫的是「差異小於可偵測下限」：WER 約 2.4–3.4 pp、CER 約 0.26–0.35 pp、SIM 約 0.003–0.004。
- fusedT／koptT 的 WER 點估計比 BF16 低約 1.3 pp 不代表「變好」：CI 含 0，且 BF16 在 seed A 有一句 runaway（單句 WER 約 110%，未截斷平均 15.01% vs 截斷 3.25%）；數值等價的 kernel 沒有改善 WER 的機制。**WER 一律用截斷版。**
- 取樣生成下，不同 kernel 的浮點差異會讓軌跡分歧，所以這是分佈層級的檢驗；逐 token 的一致性由 TV 與 [04-correctness-review](04-correctness-review.md) 覆蓋。
- 噪音底：BF16 只換 seed，WER Δ −0.32 [−6.57, +5.93]、CER +0.12 [−0.17, +0.52]、SIM −0.000 [−0.005, +0.006]。
- 沒有 UTMOS；`quality_stats.py --refs A=cp4qad_h8_T8,B=cp4qad_h8_T8-seedB,C=cp4qad_h8_T8-seedC` 可做 fused／kopt 對推薦配置的直接配對（未跑）。
