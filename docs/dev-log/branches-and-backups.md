# 分支與檔案索引、備份還原

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 研究分支（`review/*`、`exp/*`）已從 origin 刪除並存於備份 bundle，還原方式見 [branches-and-backups.md](branches-and-backups.md)。

**分支**（**除 `cp-opt` 外皆已於 12/14 從 origin 刪除，存在備份 bundle**；皆不 merge `main`；commit hash 為刪除前的頭；堆疊關係）：

| 分支 | 頭 commit | 基底 | 內容 | 主要文件 |
|---|---|---|---|---|
| `cp-opt` | `2834974`（含 F1 修正 `22f2863`；先前為 `509f9d3`） | `main` 之上 | 量化 lab、CP 瓶頸分析、fused CP／Talker、kopt P1–P6 | `README.md`、`benchmarks/QUANT_OPTLOG_zh-TW.md`、`benchmarks/kopt_lab/README.md`、`benchmarks/cp_reuse_lab/` |
| `review/cp-opt-correctness` | `7c379f4` | `509f9d3` | F1、F7–F9 修正，`review_lab` | `docs/REVIEW_CP_OPT_CORRECTNESS_zh-TW.md` |
| `review/benchmark-methodology` | `23647f5` | `509f9d3` + F1 修正 | 方法審查、`repro` harness、重跑結果 | `benchmarks/BENCHMARK_METHODOLOGY_REVIEW_zh-TW.md`、`benchmarks/repro/README.md` |
| `exp/arch-opportunities` | `bd7e363` | `509f9d3` | streaming Code2Wav、side stream、host sync、Jacobi | `benchmarks/arch_lab/ARCH_OPPORTUNITIES_zh-TW.md` |
| `exp/nf4-lut-gemv` | `279e171` | quant_lab | NF4 LUT GEMV（不採用） | `benchmarks/quant_lab/docs/NF4_LUT_GEMV_zh-TW.md` |
| `exp/batch-serving` | `8619270` | `2bb61b7` | batch ≤ 8 | `benchmarks/batch_lab/BATCH_SERVING_zh-TW.md` |
| `exp/prefill-ttfa` | `26b7eeb` | `cc15340` | prefill graph、host cache | `benchmarks/prefill_lab/`、`prefill_ttfa/PREFILL_TTFA_zh-TW.md` |
| `exp/speed-tradeoff` | `800f576` | `7a21ac0` | 偏速度旋鈕 | `benchmarks/speed_lab/`、`speed_tradeoff/SPEED_TRADEOFF_zh-TW.md` |

**還原已刪除的分支**：備份在 `/mnt/project-files/branch_backup_20261214.bundle`（本機另有一份 `D:/Projects/PP/final/branch_backup_20261214.bundle`）。bundle 內的 ref 名稱是 `refs/heads/backup/<原 branch 名>`，所以還原要寫成 `backup/<原名>:<原名>`：

```bash
B=/mnt/project-files/branch_backup_20261214.bundle
git bundle list-heads $B                      # 先確認七個 ref 都在
git fetch $B backup/exp/arch-opportunities:exp/arch-opportunities          # bd7e363
git fetch $B backup/exp/batch-serving:exp/batch-serving                    # 8619270
git fetch $B backup/exp/nf4-lut-gemv:exp/nf4-lut-gemv                      # 279e171
git fetch $B backup/exp/prefill-ttfa:exp/prefill-ttfa                      # 26b7eeb
git fetch $B backup/exp/speed-tradeoff:exp/speed-tradeoff                  # 800f576
git fetch $B backup/review/benchmark-methodology:review/benchmark-methodology   # 23647f5
git fetch $B backup/review/cp-opt-correctness:review/cp-opt-correctness    # 7c379f4
# 要放回 origin 時才 push（不 merge main）：git push -u origin <branch>
```

- 刪除前各分支 HEAD：arch `bd7e363`、batch `8619270`、nf4 `279e171`、prefill `26b7eeb`、speed `800f576`、benchmark `23647f5`、correctness `7c379f4`；`origin/cp-opt` 已是 `2834974`（含 F1 修正 `22f2863`）。
- F1 已在 `cp-opt`；要取 F7–F9 修正與 `review_lab` 時才需還原 `review/cp-opt-correctness`。

**`/mnt/project-files/` 重要檔案**：

| 路徑 | 內容 |
|---|---|
| `HANDOFF_20261213-14_zh-TW.md` | 指向 `docs/dev-log/` 的簡短索引（原單檔內容已拆入本資料夾） |
| `dev_log/` | `docs/dev-log/` 的副本 |
| `readme_metrics/` | top README＋dev-log 的 bundle／patch（疊在 `cp-opt`） |
| `batch12_*` | batch GPU 測試、sanitizer、Docker VM OOM dmesg |
| `rerun_summary.md`／`rerun_*` | harness 全量重跑（含 TV、blocks、timing log） |
| `oldrun054211_*` | 首次全量執行（fused crash 前）的資料 |
| `arch_*`、`arch_3_stream_r3.txt` | streaming／TTFA 原始結果 |
| `nf4_*`、`nf4_lut_gemv/` | NF4 結果與 bundle |
| `review_*`、`review2_*`、`review_cp_opt/` | 正確性審查 GPU 結果、sanitizer logs（round 1／2） |
| `kopt_tcmats_ab.log`、`kopt_bench_tcmats.json` | `KOPT_TC_MATS` A/B |
| `batch_serving/`、`prefill_ttfa/`、`speed_tradeoff/` | 各線 bundle、patch、報告 |
| `benchmark-review/`、`nvfp4/` | 方法審查報告與 patch、NVFP4 調查 |
| `REPORT_zh-TW.md`、`RESULTS_zh-TW.md`、`OPTLOG_quant_zh-TW.md`、`KERNEL_FUSION_zh-TW.md`、`BOTTLENECK_ROOFLINE_zh-TW.md` | 早期報告（數字以 harness 重測為準） |
| `FINAL_REPORT_zh-TW.md` | 前一版整合報告（報告式敘述；若需要期末報告可由此改寫） |
