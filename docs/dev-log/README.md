# Qwen3-TTS 優化開發紀錄（`docs/dev-log/`）

> 對象：組員，以及之後接手的 agent。這裡是 2026-12-13／14 這兩天**我們**做的優化與實驗紀錄，按工作線分檔，按需閱讀；不重述團隊原有的 Triton fast path、CUDA Graph 等工作。
> 硬體：RTX 5070 Ti（sm_120，70 SMs，48 MiB L2），本機 Windows + WDDM + Docker。模型：Qwen3-TTS-12Hz-0.6B（Talker 28 層、Code Predictor（CP）5 層 × 每 frame 15 步、Code2Wav）。
> 圖例：**↓** 越低越好，**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 只在 95% CI 不含 0 且 |變化| ≥ 1%（`suite.json` 的 `min_effect_pct`）時標示，否則 **≈**（量不出差異）。
> 證據等級：【實測】GPU 上量到；【重析】用既有檔案重算；【估算】由實測加算式；【推論】由程式碼推得；【待 GPU】程式已備、尚未跑。
> 研究分支（`review/*`、`exp/*`）已從 origin 刪除並存於備份 bundle（見 [branches-and-backups.md](branches-and-backups.md)）；`cp-opt` 目前為 `2834974`。

## 1　目前的最佳配置與數字

統一 harness（`benchmarks/repro/`，每個 round 新 process、固定 50／200 frames、marginal ms/frame、5 rounds）【實測】：

| 配置 | marginal ms/frame ↓ | 相對 BF16 ↑ | RTF（medium）↓ | TTFA proxy ms ↓ |
|---|---:|---:|---:|---:|
| BF16（團隊 fast path） | 6.574 | 1.00× | 0.0878 | 48 |
| 推薦量化：CP W4 g64 QAD + CP heads W8 + Talker W8 | 3.259 | 2.02× | 0.0466 | 35 |
| + fused CP | 2.996 | 2.19× | 0.0431 | 34 |
| + fused Talker（fusedT） | 2.951 | 2.23× | 0.0412 | 33 |
| **+ kopt P1–P6（koptT）** | **2.377** | **2.77×**（CI 2.69–2.84） | **0.0340（▼61.3%🟢）** | 31 |

- 峰值顯存 ↑ 2.08 → 2.55 GiB（▲23%🔴）：量化配置為了 prefill 仍保留 BF16 權重。
- 首包：streaming + side stream + `first_serial` + priority（`s1x16_fsp`）TTFA 28.8 → **11.1 ms**（▼61%🟢，但對照組首包是 4 frames；同樣 1 frame 比約 ▼49%）。
- 品質：CP TV 0.2694（clip-GPTQ）→ **0.1568**（QAD），配對差異 −0.115 [−0.124, −0.107]；96 句 × 3 seed 的 WER／CER／SIM 相對同 seed BF16 無可偵測差異（推薦、fusedT、koptT 皆是，Holm p = 1.000；MDE：WER 約 2.4–3.4 pp、CER 約 0.3 pp、SIM 約 0.003），詳見 [05](05-benchmark-methodology.md)。
- 單位提醒：舊文件的 2.350（kopt）與 harness 的 2.377 差 1.1%，屬跨 session 漂移（約 2%），標 ≈。**引用請用同一個 run 內的比值。**

## 2　各工作線一覽

| 線 | 結論 | 狀態 | 分支（已刪除，存備份 bundle） | 詳見 |
|---|---|---|---|---|
| A 量化 | 6.52 → 3.25 ms/frame（2.0×）；QAD 是最大品質槓桿 | ✅ 已實測 | `cp-opt` | [01-quantization](01-quantization.md) |
| B CP 瓶頸診斷 | **瓶頸是約 810 個小 kernel 的 latency，不是權重重讀** | ✅ 已實測 | `cp-opt` | [02-bottleneck-profiling](02-bottleneck-profiling.md) |
| C fused + kopt | 3.25 → 2.38 ms/frame；PDL 是最大槓桿 | ✅ 已實測 | `cp-opt`（kopt）；harness 在 review 分支 | [03-fused-kopt-kernels](03-fused-kopt-kernels.md) |
| D 正確性審查 | 找到 F1（懸空指標，**已併入 `cp-opt` `22f2863`**，修正前後數值完全相同）；racecheck／initcheck 仍未跑完（initcheck＝TDR，racecheck＝Docker VM host OOM） | ✅ 大部分；⚠ 一項未完 | `review/cp-opt-correctness`（`7c379f4`） | [04-correctness-review](04-correctness-review.md) |
| E benchmark 審查 + harness | 4 項會改變結論的問題；主結論重測後成立 | ✅ 已實測 | `review/benchmark-methodology`（`23647f5`） | [05-benchmark-methodology](05-benchmark-methodology.md) |
| F streaming／TTFA | exact streaming Code2Wav；採用 `fsp`：TTFA 11.1 ms | ✅ 已實測 | `exp/arch-opportunities`（`bd7e363`） | [06-streaming-code2wav](06-streaming-code2wav.md) |
| G NF4 LUT GEMV | **不採用**（e2e ▲5.3%🔴） | ✅ 負面結果 | `exp/nf4-lut-gemv`（`279e171`） | [10-negative-results（NF4）](10-negative-results.md) |
| H batch ≤ 8 | CPU 全過、NVRTC 0 spill；吞吐估 4.4× | ⚠ GPU 正確性已過；吞吐待跑 | `exp/batch-serving`（`8619270`） | [09-batch-serving](09-batch-serving.md) |
| I prefill TTFA | 預期 TTFA 再 ▼30–38%【估算】 | ⏳ 待 GPU | `exp/prefill-ttfa`（`26b7eeb`） | [07-prefill-ttfa](07-prefill-ttfa.md) |
| J 偏速度 trade-off | CP codebook 截斷預期 ▼11–27%【估算】 | ⏳ 待 GPU | `exp/speed-tradeoff`（`800f576`） | [08-speed-tradeoff](08-speed-tradeoff.md) |
| K 其他負面結果 | L2 駐留、megakernel、Jacobi、host sync 等 | ✅ 已實測 | 多個 | [10-negative-results](10-negative-results.md) |

## 3　接手者的前 30 分鐘

1. 所有分支都**不 merge `main`**；雲端 session 對 repo 沒有 push 權限，成果以 bundle／patch 放在 `/mnt/project-files/<lab>/`，由本機代推（12/14 起這些研究分支已從 origin 刪除，**只保留 `cp-opt`**；七個分支全部備份在 `/mnt/project-files/branch_backup_20261214.bundle`（本機另有 `D:/Projects/PP/final/branch_backup_20261214.bundle`），還原指令見 [branches-and-backups](branches-and-backups.md)）。
2. GPU 一次只給一個 job：用 `D:/Projects/PP/final/.gpu_lock`（`mkdir` 原子鎖）。
3. 待跑清單在本頁第 6 節；陷阱在 [pitfalls](pitfalls.md)；指令在 [reproduce](reproduce.md)；檔案與分支索引在 [branches-and-backups](branches-and-backups.md)。
4. 決策紀錄（12/14）：**F1 修正併進 `cp-opt`**；streaming **先採 side stream**，兩者兼得版已實測並推薦 `fsp`；開了 prefill 與 speed 兩條雲端線。**`cp-opt` 已 fast-forward 到 `2834974`：含 F1 修正 `22f2863`（kopt_test 修正前後數值完全相同）與 kopt README 修正 `2834974`。**

## 4　文件導覽

| 檔案 | 內容 | 狀態 |
|---|---|---|
| [00-metrics.md](00-metrics.md) | frame、ms/frame、RTF、TTFA、TV、WER／CER／SIM、標示規則、主要 benchmark、名詞 | — |
| [01-quantization.md](01-quantization.md) | 量化：QAD、W4／W8 GEMV，推薦配置 | ✅ 實測 |
| [02-bottleneck-profiling.md](02-bottleneck-profiling.md) | CP 瓶頸診斷：約 810 個小 kernel 的 latency | ✅ 實測 |
| [03-fused-kopt-kernels.md](03-fused-kopt-kernels.md) | fused CP／Talker、kopt P1–P6、PDL | ✅ 實測 |
| [04-correctness-review.md](04-correctness-review.md) | 正確性審查 F1–F14、sanitizer | ✅ 大部分；⚠ racecheck／initcheck 未完 |
| [05-benchmark-methodology.md](05-benchmark-methodology.md) | 方法審查與 repro harness | ✅ 實測 |
| [06-streaming-code2wav.md](06-streaming-code2wav.md) | exact streaming Code2Wav、side stream、TTFA | ✅ 實測 |
| [07-prefill-ttfa.md](07-prefill-ttfa.md) | prefill CUDA Graph、host 準備 | ⏳ 待 GPU |
| [08-speed-tradeoff.md](08-speed-tradeoff.md) | 偏速度的 trade-off 旋鈕 | ⏳ 待 GPU |
| [09-batch-serving.md](09-batch-serving.md) | batch ≤ 8 服務 | ⚠ 正確性已過、吞吐待跑 |
| [10-negative-results.md](10-negative-results.md) | NF4、L2 駐留、megakernel、Jacobi、host sync 等 | ✅ 負面結果 |
| [pitfalls.md](pitfalls.md) | 已知陷阱（CRLF、F1、WDDM／OOM、`--out`…） | — |
| [reproduce.md](reproduce.md) | 重現指令 | — |
| [branches-and-backups.md](branches-and-backups.md) | 分支頭、備份 bundle 還原、共享資料夾索引 | — |

## 5　建議閱讀路徑

- **只想知道結果**：本頁第 1、2 節 → [00-metrics.md](00-metrics.md)（數字怎麼量）。
- **要接手 kernel**：[03](03-fused-kopt-kernels.md) → [04](04-correctness-review.md) → [pitfalls](pitfalls.md) → [reproduce](reproduce.md)。
- **要跑 benchmark**：[05](05-benchmark-methodology.md) → [reproduce](reproduce.md) → [pitfalls](pitfalls.md)。
- **要做新優化**：先讀 [10-negative-results.md](10-negative-results.md) 避免重做，再看對應的線。
- **要拿回研究分支**：[branches-and-backups.md](branches-and-backups.md)。

## 6　待辦與 GPU 佇列（依優先序）

| # | 項目 | 狀態 | 指令／位置 | 預估 |
|---:|---|---|---|---|
| 1 | **把 F1 修正併進 `cp-opt`**（12/14 決策） | ✅ 已完成：`cp-opt` `22f2863`（現為 `2834974`） | 先從備份 bundle 還原 `review/cp-opt-correctness`（`7c379f4`，見 [branches-and-backups](branches-and-backups.md)），再取 F1／F7–F9 commits | 無 GPU |
| 2a | ~~同 seed 品質評測（fused／kopt 唯一缺口）~~ | ✅ 已完成：BF16、推薦、fusedT、koptT 相對同 seed BF16 皆 ≈（Holm p = 1.000），見 [05](05-benchmark-methodology.md) 末節 | `repro/run_all.sh quality …`；原始統計 [data/run_quality](data/run_quality/quality_stats.md) | 已跑 |
| 2b | attribution（`cp4+h8`、`cp4+h8+T8`、`T4g64`、`T4qad`、`bf16+gemv16` 的 harness 計時） | ⏳ 本機進行中 | `benchmarks/repro/run_all.sh --only cp4qad+h8+T8,cp4+h8,cp4+h8+T8,cp4+h8+T4g64,cp4qad+h8+T4qad,bf16+gemv16 --out benchmarks/repro/results/run_attrib` | 30–40 min |
| 3 | Batch ≤ 8 | ⏳ 待 GPU | `benchmarks/batch_lab/run_all.sh` | 1–1.5 h |
| 4 | Prefill TTFA | ⏳ 待 GPU | `benchmarks/prefill_lab/run_all.sh` | 20–30 min |
| 5 | 偏速度 trade-off | ⏳ 待 GPU | `benchmarks/speed_lab/run_speed.sh test｜timing｜tv｜codec｜quality` | 約 3 h |
| 6 | racecheck／initcheck 補完 | ⏳ initcheck＝TDR、racecheck＝Docker VM host OOM | `review_lab/run_all.sh`；racecheck 先加大 VM 記憶體或 windowed；initcheck 用 `check_poison.py`、調高 `TdrDelay` | 1 h |
| 7 | F1 因果對照：修正前 `509f9d3` 跑 `check_state_rebuild.py`（已併入後僅剩對照用） | ⏳ 可選 | `review_lab/` | 15 min |
| 8 | Streaming 與 prefill graph 疊加後重測 TTFA | 依賴 #4 | `arch_lab/bench_stream_e2e.py` | 30 min |
| 9 | 補 `bf16+gemv16` ablation（harness 全量未含） | ⏳ | `repro/run_all.sh` | 30 min |
| 10 | 4090（sm_89）：L2 全駐留 path、kopt 無 PDL 版 | ⏳ 組內 | `cp_reuse_lab/run_4090.sh` | — |
| 11 | UTMOS 自然度、TV 與 WER 的相關性 | ⏳ 腳本已備，未驗證 | 本機 | — |
| 12 | 更多 round（koptT CV 2.2%，要窄 CI 就把 `timing.rounds` 提到 8–10） | 可選 | `--only cp4qad+h8+T8+koptT,cp4qad+h8+T8+fusedT`（同 `--out` 會跳過已完成的） | — |
| 13 | 刪 `kopt_lab/README.md` 的「EOS 移到 device」 | ✅ 已完成：`cp-opt` `2834974` | — | — |

**已完成**（供核對；分支已於 12/14 從 origin 刪除，存備份 bundle，**要跑任何 lab 腳本都須先依 [branches-and-backups](branches-and-backups.md) 還原對應分支**）：methodology bundle（`23647f5`）、arch r3（`bd7e363`）、fused 補跑 + TV、NF4（`279e171`）、`KOPT_TC_MATS` A/B（無差異）、correctness 分支（`7c379f4`，含 sanitizer round 2：memcheck／synccheck 0 errors）、batch（`8619270`）、prefill（`26b7eeb`）、speed（`800f576`）。

## 7　使用者偏好與決策紀錄

- 使用者偏好中文、專有名詞用英文；報告要詳細，偏好整理好的實驗對比表格；表現數值標 ↑／↓。
- 給組員的 README 只講我們的貢獻，不重述組員既有工作。
- 協作：coordinator 是雲端線與本機之間的接口；雲端 thread 的 push 與 GPU 需求由本機 RC thread 代辦，各自放獨立 branch，不 merge `main`。本機 threads 用較便宜的模型，雲端 threads 用 Opus high。
- 12/14 決策：F1 修正併進 `cp-opt`；streaming 採 side stream，待兩者兼得版（已實測，推薦 `fsp`）；開雲端線 prefill-ttfa、speed-tradeoff；期末報告要等所有結果齊了再整合（使用者 12/14 明確說「還沒有要寫 final report」，先做紀錄與交接）。
- 使用者問過：品質控制得不錯後，有沒有更偏向速度的 trade-off → [08-speed-tradeoff](08-speed-tradeoff.md)（候選與估算，待 GPU）。
