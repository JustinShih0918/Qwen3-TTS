# Qwen3-TTS 優化開發紀錄（`docs/dev-log/`）

> 對象：組員，以及之後接手的 agent。這裡是 2026-12-13／14 **我們**做的優化與實驗紀錄，按工作線分檔，按需閱讀；不重述團隊原有的 Triton fast path、CUDA Graph 等工作。
> **第一次來先讀 [HANDOFF.md](HANDOFF.md)（組員接手指南：怎麼跑、開關、推薦配置、限制、下一步）。**
> 硬體：RTX 5070 Ti（sm_120，70 SMs，48 MiB L2），Windows + WDDM + Docker。模型：Qwen3-TTS-12Hz-0.6B-CustomVoice（Talker 28 層、Code Predictor（CP）5 層 × 每 frame 15 步、Code2Wav）。
> 圖例：**↓** 越低越好，**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 只在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**；跨 session 約有 2% 漂移，絕對數字不可跨 run 比、小於約 2% 的差異不視為顯著。
> 證據等級：【實測】GPU 上量到；【重析】用既有檔案重算；【估算】由實測加算式；【推論】由程式碼推得。
> **12/14 起所有研究線（除 NF4）都已併入 `cp-opt`**，程式在 `benchmarks/<lab>/`，新功能全部預設關閉；分支對照見 [branches-and-backups.md](branches-and-backups.md)。

> **報告用統整**：[`docs/REPORT_zh-TW.md`](../REPORT_zh-TW.md)（原生 → 最終版本的完整數字、每項優化的原理、量測方法）。

## 0　12/15 進度（RTX 4090，sm_89，無 PDL；容器內 `*_ct.sh`）

以下全部在同一張 RTX 4090 上實測。5070 Ti 的數字（§1）不混用。koptT 在 4090 上為 **2.178 ms/frame**，對 BF16 5.773 為 **2.65×**（▼62.3%🟢，harness 2 rounds）。

| 項目 | 前 → 後 | 品質 | 詳見 |
|---|---|---|---|
| Code2Wav 整句 decode（medium 151 frames） | 28.3 → **8.5 ms（3.34×）**；short 3.38×、long 3.50× | SNR 對 fp32 高於 eager BF16 | [11](11-code2wav-kernel.md) §3 |
| + fused residual unit（cunit，C = 96） | medium 8.46 → **8.30 ms**、long 12.55 → **12.25 ms**（▼1.9–2.4%）；roofline：k7 conv 已達 bf16 峰值 80%、1×1 conv 達 DRAM 96% | SNR 不變 | [13](13-tail-head-distill-and-nsight.md) §2 |
| e2e RTF（koptT，harness） | short 0.0373 → **0.0302（▼19.0%）**、medium ▼6.9%、long ▼5.6%；對 BF16 ▼62.0–63.4% | 生成不變 | [11](11-code2wav-kernel.md) §6 |
| 串流 Code2Wav step（B = 1，首包 N = 1） | 1.786 → fused 1.383 → **fused_cf 0.962 ms（▼46%）**；B8N4 4.74 → 2.38 ms | SNR 34 → 38.5 dB | [11](11-code2wav-kernel.md) §4 |
| 首包 TTFA（koptT + prefill graph，medium） | 6.19 → **5.39 ms**（fused_cf）→ **5.13 ms**（+ W8 prefill） | W8 prefill：Talker TV +0.0015（選項） | [11](11-code2wav-kernel.md) §4、[12](12-w8-prefill-idempotent.md) |
| batch engine **帶音訊**（Bmax 8，40 req/s） | compile 1265 → **fused_cf_ov 1513 frames/s（▲19.6%，121× realtime）** | exact streaming | [11](11-code2wav-kernel.md) §5 |
| install 冪等化（F13） | 已修；positive control 驗證 | — | [12](12-w8-prefill-idempotent.md) §2 |
| Nsight Systems | serving 的 host 隱性同步已找到並修掉；生成每 frame：koptT 583 kernels、GPU 忙碌 2.194 ms（base 1127、3.098 ms），kernel 間 gap 中位數 0.03 µs → 瓶頸是小 kernel 本身的時間 | — | [11](11-code2wav-kernel.md) §5、[13](13-tail-head-distill-and-nsight.md) §3 |
| Tail heads 蒸餾 + code 條件項（速度選項的品質） | K12hc：2.000 ms/frame（對 kopt ▼8.8%）；最快 T4tc + K10hc **1.655 ms/frame（對 BF16 3.48×）** | test12 tail TV ▼10–15%（K12：0.452 → 0.391） | [13](13-tail-head-distill-and-nsight.md) §1 |

回歸：`benchmarks/regression_ct.sh all`（CPU 5 項 + GPU 11 項，含今天新增的 c2w／W8／冪等性檢查）。

## 1　總表（全部實測）

**decode 速度**（統一 harness `benchmarks/repro/`：每 round 新 process、固定 50／200 frames、marginal ms/frame）：

| 配置 | ms/frame ↓ | 相對 BF16 ↑ | RTF（medium）↓ | 品質（96 句 × 3 seed，對同 seed BF16） | 開關 | 詳見 |
|---|---:|---:|---:|---|---|---|
| BF16（團隊 fast path） | 6.574 | 1.00× | 0.0878 | 參考 | — | [00](00-metrics.md) |
| 量化：CP W4 g64 QAD + CP heads W8 + Talker W8 | 3.259 | 2.02× | 0.0466 | ≈ | quant config `cp4qad+h8+T8` | [01](01-quantization.md) |
| + fused CP／Talker（fusedT） | 2.951 | 2.23× | 0.0412 | ≈ | `FUSED_CP=1 FUSED_TALKER=1` | [03](03-fused-kopt-kernels.md) |
| **+ kopt P1–P6（koptT，預設推薦）** | **2.377** | **2.77×** | **0.0340（▼61.3%🟢）** | **≈** | `KOPT_*`（見 [HANDOFF](HANDOFF.md) §3） | [03](03-fused-kopt-kernels.md) |
| + Talker W4 + CP tail heads K12（速度選項） | 1.805【整合後 run】 | 3.57× | — | ≈（對 kopt 也 ≈） | `KOPT_TTC=1` + `SPEED_CP_PASSES=12 SPEED_TAIL=heads` | [08](08-speed-tradeoff.md) |

- 前四列出自 12/14 5-round 全量 run；最後一列出自整合後的 3-round run（同一 run 內 kopt 為 2.358，▼23.5%🟢 [−24.3, −22.7]）。整合後重測 koptT 為 **2.358 ms/frame**（3 rounds，對量化 ▼26.1%🟢），與 2.377 差 0.8%，在漂移範圍內。
- 峰值顯存 2.08 → 2.55 GiB（▲23%🔴）：量化配置為了 prefill 仍保留 BF16 權重。

**延遲與吞吐**：

| 項目 | 結果 ↓／↑ | 開關 | 詳見 |
|---|---|---|---|
| 首包 TTFA（GPU 時間軸，首包 1 frame，medium） | ref 28.8 → streaming `s1x16_fsp` 11.1 → **+ prefill graph `fp+g16` 7.4 ms**（long 7.9 ms） | `StreamingRunner`、`fast_prompt`、`prefill_graph` | [06](06-streaming-code2wav.md)、[07](07-prefill-ttfa.md) |
| 多請求（生成，不含 Code2Wav） | Bmax 8：靜態 2126 frames/s、engine 飽和 **1581 frames/s（126× realtime）**、低負載 TTFF p50 13 ms | `bserve`、`engine.py`、`BS_*` | [09](09-batch-serving.md) |
| 速度選項（相對 kopt） | `K12h` ▼8.5%、`T4tc_qg` ▼13.8%、`K10h` ▼15.3%、`T4tc_qg+K12h` ▼23.5%、`T4tc_qg+K10h` ▼29.4%（全部 🟢） | `SPEED_*`、`KOPT_TTC` | [08](08-speed-tradeoff.md) |

## 2　各工作線一覽

| 線 | 結論 | 狀態 | 位置 | 詳見 |
|---|---|---|---|---|
| A 量化 | 6.57 → 3.26 ms/frame（2.0×）；QAD 是最大品質槓桿 | ✅ 實測 | `benchmarks/quant_lab/` | [01](01-quantization.md) |
| B CP 瓶頸診斷 | 瓶頸是約 810 個小 kernel 的 latency，不是權重重讀 | ✅ 實測 | `cp_reuse_lab/`、`quant_lab/docs/` | [02](02-bottleneck-profiling.md) |
| C fused + kopt | 3.26 → 2.38 ms/frame；PDL 是最大槓桿 | ✅ 實測 | `cp_reuse_lab/`、`kopt_lab/` | [03](03-fused-kopt-kernels.md) |
| D 正確性審查 | F1 懸空指標已修（GPU 上重現＋消失）；koptT 的 sanitizer 已補齊 | ✅ 實測 | `review_lab/`、`tests/review/` | [04](04-correctness-review.md) |
| E benchmark 審查 + harness | 4 項會改變結論的問題；主結論重測後成立 | ✅ 實測 | `repro/` | [05](05-benchmark-methodology.md) |
| F streaming Code2Wav | exact streaming，`s1x16_fsp`：TTFA 28.8 → 11.1 ms | ✅ 實測 | `arch_lab/` | [06](06-streaming-code2wav.md) |
| I prefill TTFA | prefill graph + prompt cache：TTFA 11.0 → 7.4 ms，bit-identical | ✅ 實測 | `prefill_lab/` | [07](07-prefill-ttfa.md) |
| J 速度旋鈕 | Talker W4 + tail heads：▼23.5%，品質 ≈；prior／early exit 否決 | ✅ 實測 | `speed_lab/` | [08](08-speed-tradeoff.md) |
| H batch ≤ 8 | Bmax 8 生成 1581 frames/s；B = 1 與 kopt 逐 bit 相同 | ✅ 實測；Code2Wav 已接（見 [11](11-code2wav-kernel.md) §5） | `batch_lab/` | [09](09-batch-serving.md) |
| G NF4 LUT GEMV | 不採用（e2e ▲5.3%🔴） | ✅ 負面結果，未併入 | 備份 bundle | [10](10-negative-results.md) |
| K 其他負面結果 | L2 駐留、megakernel、Jacobi、host sync、split-K 等 | ✅ 實測 | 多個 | [10](10-negative-results.md) |
| L Code2Wav kernel（12/15，4090） | fused causal-conv Triton + bucket CUDA Graph：整句 decode 3.3–3.5×；koptT e2e RTF ▼5.6–19.0%；streaming step ▼23–49%（+compile_front 再 ▼8–30%）；TTFA 6.19 → 5.39 ms；engine 帶音訊 1265 → 1513 frames/s | ✅ 實測 | `c2w_lab/` | [11](11-code2wav-kernel.md) |
| M W8 prefill + install 冪等化（12/15，4090） | W8 Talker prefill：TTFA ▼1.8–4.4%，Talker TV +0.0015 → 選項、不預設；F13 已修 | ✅ 實測 | `prefill_lab/`、`review_lab/` | [12](12-w8-prefill-idempotent.md) |

## 3　文件導覽

| 檔案 | 內容 | 狀態 |
|---|---|---|
| [HANDOFF.md](HANDOFF.md) | **組員接手指南**：環境、開關總表、推薦配置、已知限制、下一步 | — |
| [00-metrics.md](00-metrics.md) | frame、ms/frame、RTF、TTFA、TV、WER／CER／SIM、標示規則 | — |
| [01-quantization.md](01-quantization.md) | 量化：QAD、W4／W8 GEMV | ✅ |
| [02-bottleneck-profiling.md](02-bottleneck-profiling.md) | CP 瓶頸診斷 | ✅ |
| [03-fused-kopt-kernels.md](03-fused-kopt-kernels.md) | fused CP／Talker、kopt P1–P6、PDL | ✅ |
| [04-correctness-review.md](04-correctness-review.md) | 正確性審查 F1–F14、sanitizer | ✅ |
| [05-benchmark-methodology.md](05-benchmark-methodology.md) | 方法審查與 repro harness | ✅ |
| [06-streaming-code2wav.md](06-streaming-code2wav.md) | exact streaming Code2Wav、side stream、TTFA | ✅ |
| [07-prefill-ttfa.md](07-prefill-ttfa.md) | prefill CUDA Graph、prompt cache | ✅ |
| [08-speed-tradeoff.md](08-speed-tradeoff.md) | 速度旋鈕：Talker W4、tail heads、品質 | ✅ |
| [09-batch-serving.md](09-batch-serving.md) | batch ≤ 8 kernels 與 engine | ✅（Code2Wav 接法見 11） |
| [10-negative-results.md](10-negative-results.md) | NF4、L2 駐留、megakernel、Jacobi、host sync 等 | ✅ |
| [11-code2wav-kernel.md](11-code2wav-kernel.md) | Code2Wav fused conv kernel、bucket CUDA Graph、streaming、engine 接音訊（4090） | ✅ |
| [12-w8-prefill-idempotent.md](12-w8-prefill-idempotent.md) | W8 Talker prefill（TTFA）與 install 冪等化（F13）（4090） | ✅ |
| [13-tail-head-distill-and-nsight.md](13-tail-head-distill-and-nsight.md) | Tail heads 蒸餾、Nsight Compute／Systems 分析（4090） | ✅ |
| [15-ablation-5070ti.md](15-ablation-5070ti.md) | **5070 Ti 組別比較（HF 原版 → team → 我們）與消融（量化／fused／kopt／速度選項各項貢獻）** | ✅ |
| [14-bottleneck-roofline.md](14-bottleneck-roofline.md) | **bottleneck 轉移（時間占比堆疊圖）與 roofline 圖** | ✅ |
| [pitfalls.md](pitfalls.md) | 已知陷阱（CRLF、F1、WDDM／OOM、`--out`、寫死路徑…） | — |
| [reproduce.md](reproduce.md) | 重現指令（含整合回歸） | — |
| [branches-and-backups.md](branches-and-backups.md) | 原分支對照、備份 bundle、共享資料夾索引 | — |

## 4　建議閱讀路徑

- **只想知道結果**：本頁 §1 → [HANDOFF](HANDOFF.md) §4。
- **要寫報告（對照、消融、瓶頸分析）**：[15](15-ablation-5070ti.md)（表格）→ [14](14-bottleneck-roofline.md)（`bottleneck_shift.png`、`roofline.png`）。
- **要用／要部署**：[HANDOFF](HANDOFF.md) §3（開關）→ [06](06-streaming-code2wav.md)、[07](07-prefill-ttfa.md)、[09](09-batch-serving.md)。
- **要接手 kernel**：[03](03-fused-kopt-kernels.md) → [04](04-correctness-review.md) → [pitfalls](pitfalls.md) → [reproduce](reproduce.md)。
- **要跑 benchmark**：[05](05-benchmark-methodology.md) → [reproduce](reproduce.md)。
- **要做新優化**：先讀 [10](10-negative-results.md) 避免重做，再看 [HANDOFF](HANDOFF.md) §6 的下一步。

## 5　決策紀錄

- 使用者偏好中文、專有名詞用英文；報告要詳細、偏好實驗對比表格；數值標 ↑／↓。給組員的文件只講我們的貢獻。
- 12/14：F1 修正併進 `cp-opt`；streaming 採用 `fsp`；開 prefill、speed 兩條線；**交接前把所有研究線整合進 `cp-opt`**（NF4 只留結論），全部新功能預設關閉。
- 速度選項只採用不改變 Talker 回饋分布的方向（tail heads）或已有 QAD 的方向（Talker W4）；prior／zero 截斷、early exit 否決。

## 6　整合回歸測試（12/14）

在整合後的樹（`integrate/cp-opt` `6a0c44e`，即合併六條線之後、文件 commit 之前）上，RTX 5070 Ti 依序跑完【實測】：

| 測試 | 結果 |
|---|---|
| `kopt_lab/kopt_test.py all` | CP exact 14/14、kv_exact 14/14；Talker 60/60 exact ✅ |
| `review_lab/check_state_rebuild.py`（F1） | base／fusedT／koptT × greedy／sampled 全部 rebuilt 且逐 frame 相同，PASS ✅ |
| `review_lab/check_pdl_graph.py 200` | PDL on／off、graph vs eager codes bit-identical，PASS ✅ |
| `arch_lab` pytest | 126 passed、1 skipped ✅ |
| `batch_lab/test_bserve_gpu.py all` | kernels 0 failures（worst rel err 0.0034）✅ |
| `batch_lab/diag_vs_kopt.py` | `bs W8=kv` 對 kopt：CP 600/600、Talker 41/41 逐 bit 相同；kopt 自己重跑 600/600 ✅ |
| `prefill_lab/test_prefill_gpu.py` | 14 passed ✅ |
| `speed_lab` smoke | 全部 config OK（deterministic、state rebuild、teacher forcing）✅ |
| repro timing（3 rounds） | BF16 6.447、量化 3.190、**koptT 2.358 ms/frame**（2.73×）；RTF medium 0.0337 ✅ |
| **codes 不變** | 品質 run 的 kopt 288 個 wav 與整合前（12/14 稍早）的 koptT 品質 run **逐 byte 相同**；BF16 也相同 ✅ |
| fusedT 的 windowed sanitizer（F4 最後一個缺口） | `kernel_census fusedT`：`cp_gemv_p` 1218、`cp_attn` 210、`attn_split` 84 次 launch；initcheck 與 racecheck 對這三個 kernel 都 completed、0 errors／0 hazards ✅（`k_sample` 在 fusedT 下 0 次 launch，該行不算） |

原始 log 摘要在 [data/integration_20261214/](data/integration_20261214/)。
