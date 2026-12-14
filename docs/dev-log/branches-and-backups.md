# 分支與檔案索引、備份還原

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md)。

## 1　現況（12/14 整合後）

**所有研究線都已 merge 進 `cp-opt`**，接手只需要 `cp-opt` 一個分支；各 lab 都在 `benchmarks/<lab>/`，預設行為與整合前的 `cp-opt` 相同（新功能都要明確開啟）。研究分支已從 origin 刪除，原始 commit 仍完整保留在 `cp-opt` 的 history 裡（merge commit 的第二個 parent）。

| 原分支 | 併入的頭 commit | 基底 | 內容 | 位置 | 主要文件 |
|---|---|---|---|---|---|
| `review/cp-opt-correctness` | `e488026` | `509f9d3` | F1、F7–F9 修正，`review_lab`，`tests/review` | ✅ 已併入 | `docs/REVIEW_CP_OPT_CORRECTNESS_zh-TW.md` |
| `review/benchmark-methodology` | `82b1108` | `509f9d3` + F1 | 方法審查、`repro` harness | ✅ 已併入 | `benchmarks/BENCHMARK_METHODOLOGY_REVIEW_zh-TW.md`、`benchmarks/repro/README.md` |
| `exp/speed-tradeoff` | `dd36c00` | `7a21ac0`（methodology） | `SPEED_*`、`KOPT_TTC` 速度旋鈕 | ✅ 已併入 | `benchmarks/speed_lab/SPEED_TRADEOFF_zh-TW.md` |
| `exp/arch-opportunities` | `bd7e363` | `509f9d3` | streaming Code2Wav、side stream、host sync、Jacobi | ✅ 已併入 | `benchmarks/arch_lab/ARCH_OPPORTUNITIES_zh-TW.md` |
| `exp/batch-serving` | `e20cd64` | `2bb61b7`（arch） | batch ≤ 8 kernels、engine | ✅ 已併入 | `benchmarks/batch_lab/BATCH_SERVING_zh-TW.md` |
| `exp/prefill-ttfa` | `faa7c79` | `cc15340`（arch） | prefill graph、prompt cache | ✅ 已併入 | `benchmarks/prefill_lab/PREFILL_TTFA_zh-TW.md` |
| `exp/nf4-lut-gemv` | `279e171` | quant_lab | NF4 LUT GEMV（**不採用**） | ❌ 不併，只留結論（[10](10-negative-results.md)）與備份 | 備份 bundle 內 |

整合方式：在 `cp-opt`（`9e9f7c6`）上依上表順序 `git merge --no-ff`，再加上文件與回歸結果的 commit，最後 fast-forward 推 `cp-opt`。唯一的衝突是 top `README.md`（methodology 分支把它從 CRLF 改成 LF）；整合後全樹沒有任何檔案的換行被翻轉。三條線各自帶了 F1 修正，blob 完全相同，沒有衝突。

## 2　還原未併入的分支（NF4）或整合前的分支頭

備份在 `/mnt/project-files/branch_backup_20261214.bundle`（本機工作資料夾，即 repo 的上一層，另有一份）。bundle 內的 ref 名稱是 `refs/heads/backup/<原 branch 名>`，存的是**整合前一輪的舊頭**（例如 batch `8619270`、prefill `26b7eeb`、speed `800f576`）；最新的頭都已在 `cp-opt` history 裡。

```bash
B=/mnt/project-files/branch_backup_20261214.bundle
git bundle list-heads $B
git fetch $B backup/exp/nf4-lut-gemv:exp/nf4-lut-gemv                      # 279e171，唯一沒併的線
# 已併入的線直接從 cp-opt 的 history 取，例如：
git log --oneline --first-parent cp-opt | grep Merge                        # 每條線一個 merge commit
git checkout -b exp/prefill-ttfa faa7c79                                    # 取原分支頭
```

## 3　`/mnt/project-files/` 重要檔案

| 路徑 | 內容 |
|---|---|
| `branch_backup_20261214.bundle` | 七條研究線整合前的分支頭 |
| `dev_log/` | `docs/dev-log/` 的舊副本（以 repo 內為準） |
| `batch12_*`、`batch38_*`、`batch_serving/` | batch GPU 結果（repo 內 `benchmarks/batch_lab/results/` 已收錄） |
| `prefill3_*`、`prefill_ttfa/` | prefill GPU 結果與 bundle（repo 內 `benchmarks/prefill_lab/results/` 已收錄） |
| `speed_*`、`speed3_codec_*`、`speed_tradeoff/` | speed 結果與 bundle（repo 內 `benchmarks/speed_lab/results/` 已收錄，不含 wav） |
| `rerun_summary.md`／`rerun_*` | harness 全量重跑（含 TV、blocks、timing log） |
| `arch_*`、`arch_3_stream_r3.txt` | streaming／TTFA 原始結果 |
| `nf4_*`、`nf4_lut_gemv/` | NF4 結果與 bundle |
| `review_*`、`review2_*`、`review3_*`、`review_cp_opt/` | 正確性審查 GPU 結果、sanitizer logs |
| `bq_*`、`attrib_*` | 同 seed 品質評估、attribution |
| `kopt_tcmats_ab.log`、`kopt_bench_tcmats.json` | `KOPT_TC_MATS` A/B |
| `benchmark-review/`、`nvfp4/` | 方法審查 bundle、NVFP4 調查 |
| `REPORT_zh-TW.md`、`RESULTS_zh-TW.md`、`FINAL_REPORT_zh-TW.md` 等 | 早期報告（數字以 harness 重測為準） |
