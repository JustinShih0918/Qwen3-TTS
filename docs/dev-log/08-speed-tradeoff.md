# J 線：偏速度的品質－速度 trade-off

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 僅在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**。證據等級：【實測】【重析】【估算】【推論】【待 GPU】。
> 12/14 起所有研究線（除 NF4）都已併入 `cp-opt`，程式在 `benchmarks/<lab>/`；分支對照見 [branches-and-backups.md](branches-and-backups.md)。

**狀態**：✅ 速度、TV、decoder 上界、96 句 × 3 seed 品質都已實測，已併入 `cp-opt`；所有 `SPEED_*`／`KOPT_TTC` 預設關閉｜程式：`benchmarks/speed_lab/`｜報告：[`benchmarks/speed_lab/SPEED_TRADEOFF_zh-TW.md`](../../benchmarks/speed_lab/SPEED_TRADEOFF_zh-TW.md)｜原分支頭 `exp/speed-tradeoff` `dd36c00`｜原始結果：`benchmarks/speed_lab/results/`（不含 wav）

**判斷**：瓶頸是 latency，降 bit 沒用；只有**減少依序執行的工作**才會變快。一個 frame ≈ Talker 約 1.0 ms + CP 15 個 pass。實測每少一個 CP pass 約省 0.071 ms（▼3%）。

**開關**（裝在 `kopt_cp.install` 之後：`speed_knobs.install(tts)`；不設任何 `SPEED_*` 時與 kopt 逐 bit 相同）：

| 變數 | 值 | 說明 |
|---|---|---|
| `SPEED_CP_PASSES` | `1`–`15`（預設 15） | 只跑前 K 個 CP pass |
| `SPEED_TAIL` | `heads`／`prior`／`zero` | 第 K+1–15 個 codebook 怎麼補；**只建議 `heads`**：把 CP 原本的 head j 套在最後一個完整 pass 的 hidden 上取樣（每個 tail codebook 一次 W8 GEMV + sampler，約 12 µs） |
| `SPEED_EXIT_LAYERS`、`SPEED_EXIT_FROM` | early exit | **不採用** |
| `KOPT_TTC=1`、`KOPT_TTC_MATS=qkv,gu` | Talker W4 g64 走 Tensor Core GEMV | 需要 Talker W4 QAD 權重（quant config `cp4qad+h8+T4qad`） |

## 1　速度【實測，harness，3 rounds，同一 run 內配對】

兩次 run：`timing_20261214_193021`（f44b806，15 個 config）與 12/14 整合後的 `timing_20261214_204710`（疊加配置）。下表用整合後那次；兩次的單項結果差異都在 1% 內。

| 配置 | ms/frame ↓ | Δ vs kopt（95% CI） | 相對 BF16 ↑ |
|---|---:|---|---:|
| kopt（基準） | 2.358 | — | 2.73× |
| `kopt+K12h`（12 pass + tail heads） | 2.158 | ▼8.5%🟢 [−9.3, −7.7] | 2.98× |
| `kopt+T4tc_qg`（Talker W4 QAD，TC 只用 qkv／gu） | 2.034 | ▼13.8%🟢 [−14.7, −12.8] | 3.17× |
| `kopt+K10h` | 1.997 | ▼15.3%🟢 [−15.4, −15.2] | 3.23× |
| **`kopt+T4tc_qg+K12h`** | **1.805** | **▼23.5%🟢 [−24.3, −22.7]** | **3.57×** |
| `kopt+T4tc_qg+K10h` | 1.666 | ▼29.4%🟢 [−30.2, −28.5] | 3.87× |

不採用的配置（f44b806 那次）：`K12p`／`K10p`／`K8p`（prior tail）▼9.1／▼16.6／▼24.1%、`K10z` ▼16.4%、early exit `X3@8`／`X4@4` ▼8.9／▼8.5%；速度不輸，但品質代價見 §2。

## 2　TV（teacher-forced，test12，對 BF16）【實測】

| 配置 | Talker TV ↓ | CP TV 已生成 codebooks ↓ | tail codebooks TV ↓ | 判定 |
|---|---:|---:|---:|---|
| kopt | 0.014 | 0.157（全 15） | — | 基準 |
| `T4tc_qg` | 0.063（▲4.5×） | 0.213（▲36%） | — | Talker 量化誤差，與先前 QAD 結果 0.060 一致 |
| `K12h` | **0.014（不變）** | 0.144 | 0.454 | 回饋是取樣到的真實 code，Talker 沒有偏移 |
| `K10h` | **0.014（不變）** | 0.136 | 0.529 | 同上 |
| `T4tc_qg+K12h` | 0.063（▲4.5×，與單用 T4 相同） | 0.202 | 0.476 | Talker TV 與已生成 codebooks 的 TV 都和單用 T4（0.063／0.213）同級，tail heads 沒有額外增加 |
| `T4tc_qg+K10h` | 0.063 | 0.194 | 0.546 | 同上 |
| `K12p`／`K10p`／`K8p` | 0.045／0.064／0.090 | 0.186／0.222／0.283 | 0.93 | ❌ prior 讓 Talker 偏移 3–6 倍，連保留的 codebook 都變差 |
| `X3@8`／`X4@4` | 0.014 | 0.520／0.711（全 15，▲232／354%） | — | ❌ argmax 一致率只剩 43／24% |

**decoder-only 上界**（同一組 BF16 codes，只在 decoder 端丟掉 tail codebook，96 clips）：log-mel 距離 K14 1.00／K12 1.43／K10 1.84／K8 2.34／K6 3.13／K4 4.36 dB；CER 只有 K ≤ 4 才明顯上升（+2.9 pp），SIM 從 K6 開始下降（−0.014）。prior 與 zero 在 decoder 端結果相同，**prior 的價值只在 Talker 回饋**。原始表：`results/codec_20261214_200604/codec_table.md`（WER 欄有一句 BF16 參考 runaway 造成的大負值，忽略）。

## 3　品質：96 句 × 3 seed（Whisper-large-v3-turbo + WavLM-sv，SIM centroid `loto`）【實測】

結果：`results/quality_20261214_203319/quality/`。Δ 為與**同 seed** 參考配對的差異，CI 以句子為 cluster 的 bootstrap，p 經 Holm 校正；MDE80 是這個樣本能偵測的最小差異。

**相對 kopt**（速度選項真正要比的對象；`quality_stats_vs_kopt.md`）：

| 配置 | WER en（截斷）Δ pp ↓ | CER zh（截斷）Δ pp ↓ | SIM Δ ↑ | 異常句 ↓（288 句；錯誤率 > 50% 或長度 > 2 倍同 seed 參考） | 判定 |
|---|---|---|---|---:|---|
| BF16（對照） | +1.35 [−0.10, +3.27] | +0.10 [−0.15, +0.32] | −0.000 [−0.003, +0.002] | 2 | ≈ |
| `T4tc_qg` | +0.18 [−0.35, +0.58] | +0.10 [−0.05, +0.23] | +0.000 [−0.002, +0.002] | 2 | ≈ |
| `K12h` | +0.28 [−0.22, +0.98] | +0.00 [−0.17, +0.14] | +0.001 [−0.001, +0.002] | 1 | ≈ |
| `K10h` | +1.04 [−0.01, +2.59] | −0.01 [−0.28, +0.31] | −0.001 [−0.003, +0.001] | 1 | ≈（WER 的 CI 上界貼近 0，見下） |
| **`T4tc_qg+K12h`** | **+0.03 [−0.56, +0.64]** | **−0.03 [−0.31, +0.24]** | **+0.001 [−0.001, +0.003]** | **0** | **≈** |
| `T4tc_qg+K10h`（另一次 run，`quality_20261214_210452`） | +0.65 [−0.09, +1.87] | −0.03 [−0.29, +0.24] | +0.001 [−0.001, +0.002] | 0 | ≈ |

**相對同 seed BF16**（`quality_stats.md`）：kopt、`T4tc_qg`、`K12h`、`K10h`、`T4tc_qg+K12h`、`T4tc_qg+K10h` 的 WER／CER／SIM／異常率全部 ≈（Holm p = 1.000）；`T4tc_qg+K10h` 在另一次 run 量，同一組 BF16 與 kopt 參考重生成後與第一次逐 byte 相同（決定性），兩次可以直接合併比較；kopt 的數字與 12/14 稍早的 koptT 品質 run 完全相同（288 個 wav 逐 byte 相同）。

**怎麼解讀**：
- 這個樣本的 MDE80 約是 WER 0.7–2.5 pp、CER 0.2–0.6 pp、SIM 0.002–0.004；「≈」代表**沒有大於這個量級的退化**，不代表完全等價。
- `K10h` 的 WER 差異 +1.04 pp、CI 下界 −0.01，是所有配置中最接近顯著的一項；tail TV 也最高（0.53）。建議當成最後一級的速度選項，用之前補 UTMOS 或聽測。
- `T4tc_qg` 的 TV 上升明顯（Talker ▲4.5×），但 96 × 3 的自動評分沒有偵測到差異；異常句 2 句（kopt 參考自己為 0），在這個樣本量下與 BF16 對照（也是 2 句）分不出差異。

## 4　結論與建議

| 速度選項 | ms/frame ↓ | 相對 kopt | 品質（96 × 3） | 建議 |
|---|---:|---|---|---|
| 無（kopt） | 2.358 | — | 基準 | 預設 |
| `K12h` | 2.158 | ▼8.5% | ≈ | 低風險，可直接用 |
| `T4tc_qg` | 2.034 | ▼13.8% | ≈（TV ▲） | 可用；需要 Talker W4 QAD 權重 |
| **`T4tc_qg+K12h`** | **1.805** | **▼23.5%** | **≈** | **推薦的速度選項** |
| `K10h`、`T4tc_qg+K10h` | 1.997、1.666 | ▼15.3%、▼29.4% | ≈（`K10h` 的 WER 最接近顯著、tail TV 最高） | 可當最快的選項；升為推薦前先補 UTMOS／聽測 |
| prior／zero、early exit | — | — | TV 大幅變差 | ❌ 不採用 |

**下一步**：tail heads 與 Talker W4 的蒸餾（對 BF16 teacher 做 KL，流程同 QAD），把 tail TV（0.45–0.53）與 Talker TV（0.063）拉低，速度不變；補 UTMOS／聽測，決定 `K10h` 能不能升級。
