# 偏向速度的品質 trade-off：候選方向、優先序與實驗設計

> 分支 `exp/speed-tradeoff`（基於 `review/benchmark-methodology` 7a21ac0，其上為 `cp-opt` 509f9d3 + F1 修正）· 目標硬體 RTX 5070 Ti · 日期 2026-12-14
> 圖例：**↓** 越低越好、**↑** 越高越好；▼/▲ 為相對 `kopt` 的變化。
> **狀態：§1 為本機實測（speed、TV）；§2–§4 的原始估算保留作對照；96 句品質與 codec 的 Whisper/WavLM 尚待跑（§6）。**

## 1　實測結果與更新後的優先序

> 2026-12-14 本機 RTX 5070 Ti，f44b806：smoke 全過；timing 3 rounds × 15 configs（marginal ms/frame，每個配對 CI 乾淨）；TV 為 test12、sampled（greedy 結論相同）、teacher-forced 對 BF16。**品質只量到 TV（與 decoder-only 上界），96 句 Whisper/WavLM 與聽測還沒跑**，所以下面「品質代價」是 TV，不是最終品質。

| 配置 | ms/frame ↓ | Δ vs kopt 實測（括號為原估算） | Talker TV ↓ | CP TV 已生成 codebooks ↓（kopt 同範圍） | tail codebooks TV ↓ |
|---|---:|---|---:|---:|---:|
| kopt（基準） | 2.355 | — | 0.014 | 0.157（全 15） | — |
| **T4tc_qg**（Talker W4 QAD，TC 只用 qkv/gu） | 2.040 | ▼13.4%🟢（估 6–10%） | 0.063 ▲4.5× | 0.213 ▲36% | — |
| T4tc／T4（FMA） | 2.048／2.077 | ▼13.0%／▼11.8% | 0.063／0.062 | 0.213 | — |
| K12h（12 pass + tail heads） | 2.158 | ▼8.4%🟢（估 9%） | **0.014（無變化）** | 0.144（0.143） | 0.454 |
| **K10h** | 2.006 | ▼14.8%🟢（估 16%） | **0.014（無變化）** | 0.136（0.135） | 0.529 |
| K12p（prior tail） | 2.141 | ▼9.1%🟢（估 11%） | 0.045 ▲3.2× | 0.186（0.143）▲30% | 0.934 |
| K10p | 1.965 | ▼16.6%🟢（估 19%） | 0.064 ▲4.6× | 0.222（0.135）▲64% | 0.937 |
| K8p | 1.788 | ▼24.1%🟢（估 27%） | 0.090 ▲6.4× | 0.283（0.125）▲126% | 0.938 |
| K10z（tail = 0） | 1.970 | ▼16.4%🟢 | 0.083 | 0.258 | 0.937 |
| X3@8（early exit） | 2.145 | ▼8.9%🟢 | 0.014 | **0.520（全 15）▲232%**，argmax 43% | — |
| X4@4（early exit） | 2.155 | ▼8.5%🟢 | 0.014 | **0.711 ▲354%**，argmax 24% | — |
| T4tc+K12p | 1.813 | ▼23.0%🟢 | 0.076 | 0.231 | 0.934 |
| T4tc+K10p | 1.654 | ▼29.8%🟢 | 0.086 | 0.256 | 0.937 |

重點：
1. **每少一個 CP pass 約省 0.071 ms（▼3%）**，比估算的 90 µs 小；Talker W4 的收益（▼13%）比估算大。
2. **tail heads 比 prior／zero 好得多**：速度只差約 2%（K10h ▼14.8% vs K10p ▼16.6%），但 **Talker TV 完全不變**（回饋是取樣到的真實 code，沒有偏移），而且已生成的 codebook TV 也不受影響；prior 截斷把 Talker TV 拉到 3–6 倍，連「保留的」codebook 都變差 30–126%（CP 的輸入含 Talker hidden）。prior／zero 的 tail TV 0.93 就是「幾乎沒預測」。**因此 prior／zero 被 heads 取代，K8p 不建議。**
3. **early exit 否決**：TV 3–4.5 倍、argmax 一致率 24–43%，速度只省約 8.5%。
4. **Talker W4 的代價是明確的**：Talker TV 0.014→0.063（與先前 QAD 結果 0.060 一致）、CP TV +36%。品質上是否可接受需要 96 句＋多 seed 驗證（先前 288 句中文 0 亂碼，但樣本小）。

**更新後的優先序**
| 優先 | 方向 | 速度 | 品質狀態 |
|---:|---|---|---|
| 1 | **Talker W4（T4tc_qg）** | ▼13.4% | TV 已知；先前小樣本品質 OK，待 96×3 |
| 2 | **tail heads K10h／K12h** | ▼14.8%／▼8.4% | Talker／已生成 TV 無損；**tail code 本身不準（TV 0.45–0.64）**，對音質的影響未知 → 最需要 96 句品質驗證 |
| 3 | 1+2 合併（新增 config `kopt+T4tc_qg+K10h`／`K12h`） | 預期約 ▼26%（未量） | 疊加後未量 |
| — | prior／zero 截斷、early exit | — | 不採用 |

**decoder-only 上界（`codec` 步驟）**：直接丟掉 tail codebook 的 log-mel 距離為 K14 1.00／K12 1.43／K10 1.84／K8 2.34／K6 3.13／K4 4.36 dB（只量頻譜距離，Whisper／WavLM 步驟因腳本錯誤未跑，見 §6）。丟 1 個 codebook 就有 1 dB，表示尾端並非可忽略；prior 與 zero 的 decoder 結果相同到小數兩位，表示 RVQ 殘差碼本的使用率加權平均 ≈ 0，**prior 的價值只在 Talker 回饋，不在 decoder**。

## 2　每個方向的評估（含不做的理由）

**速度模型（估算依據）**：`kopt` 一個 frame ≈ Talker 1 次（約 1.0 ms，記憶體偏向）+ CP 15 個 pass（每個約 90 µs，arch_lab 的 `cp_step_budget_us`；每 pass 約 27 個 kernel，PDL 串接）+ 其餘。CP pass 的時間不隨權重 bit 數縮短（CP W4 stack 約 42 MiB，已被 48 MiB L2 吸收，冷／暖差 1%；見 `CP_BOTTLENECK_PROFILING_zh-TW.md`）。這是**以 profile 外推的粗估，±30%**。

| 方向 | 速度收益（估） | 品質代價（估） | 判斷 |
|---|---|---|---|
| CP codebook 截斷 K<15 | 每少一個 pass 約 −90 µs（▼3.8%） | 見 §3 | **做** |
| Talker W4 QAD | 權重流量 445→225 MB；pre-kopt 實測 3.245→3.053（▼6%）；kopt 的 Talker 更貼近 latency，收益可能更小 | Talker TV 0.063→0.060（QAD 版）；W8 為 0.014 | **做**（升級為可選時需多 seed） |
| tail heads | 每個 tail codebook 約 12–15 µs（1 個 W8 GEMV + sampler） | 預期 TV ≈ prior 與完整 CP 之間，偏 prior | 做（便宜的對照） |
| early exit | 每層約 16 µs/pass × 被跳過的層數 | 高：5 層小模型淺層 hidden 的 logit lens 通常很差 | 做成對照，預期否決 |
| CP W3/W2、更大 group | **≈0**（latency-bound） | TV 倍增（W4 clip-GPTQ 0.265、QAD 0.158，W8 0.055） | **不做** |
| Talker 層剪枝／跳層 | 每層約 36 µs（跳 4 層 ≈ −0.14 ms，▼6%） | 沒有訓練過的 skip，Talker 對層數很敏感；需要 QAD 式蒸餾才有機會 | 不做（若 1、2 不夠再做） |
| KV cache 量化 | ≤200 token context 省不到 2%（已實測 FP8 KV） | TV +0.02 | 不做（已試過） |
| 降 frame rate | 模型／tokenizer 固定 12.5 Hz，無法不重訓 | — | 不可行 |
| 改 sampling（top-k 50→10、greedy） | 每次取樣約 11 µs，top-k 縮小省 ≲3 µs ×16 ≈ 0.05 ms（▼2%，在噪音內） | greedy 會讓語音單調、常見重複 | 不做 |
| CP Jacobi／speculative | 已量：平均 10.06 pass、前 frame 當 draft 接受 0.05 | 無損但無益 | 否決（見 arch_lab） |

## 3　CP codebook 截斷：做了什麼、為什麼這樣設計

Tokenizer 是 16 個 RVQ（第 0 個是 semantic，由 Talker 預測；第 1–15 個 acoustic，由 CP 的 15 個 pass 依序預測，每個 pass 的輸入是前一個 codebook 的 embedding）。**尾端 codebook 是殘差，能量最小，但不是 0**；而且有兩個消費者：

1. **Codec decoder**：把 16 個 codeword 加總再解碼。截斷 = 少加幾項；
2. **Talker 的下一步輸入**：16 個 codebook embedding 的總和（`emb.sum`）。截斷若直接當 0，Talker 看到的輸入分布就偏了。

所以尾端不給 0，而是給 **usage prior**（從 tokenizer 自帶的 `cluster_usage` 取，不需要資料）：
- `SPEED_TAIL=prior`：尾端 code = 該層最常用 code；Talker 回饋 = E_p[embedding]（常數）；decoder 加上 E_p[codeword]（常數）；
- `SPEED_TAIL=zero`：純 RVQ 截斷（對照組）；
- `SPEED_TAIL=heads`：用最後一個 pass 的 hidden 對尾端各 head 取樣（需 K≥2）。

實作：`benchmarks/speed_lab/speed_knobs.py`（約 230 行），在 `kopt_cp.install` 之後以 post-install hook 換掉 CP 迴圈；**不設任何 `SPEED_*` 時完全不動，與 koptT 位元相同**。decoder 側只 patch 單一 `ResidualVectorQuantization.decode`，可還原。

**預期（待量測的假設）**：K=12 幾乎聽不出差別；K=10 開始有細節損失；K=8 可能影響音色穩定度。理由：每個 acoustic RVQ 層的殘差能量大致逐層遞減，但 Qwen3-TTS 的 CP 與 tokenizer 沒有公開 quantizer dropout／變數 codebook 訓練（技術報告未提），所以**不能假設 decoder 對缺 codebook 特別魯棒**，一定要實測。

## 4　品質怎麼量（沿用 benchmark 審查結論）

- 速度：`benchmarks/repro` 的 harness（每 block 新 process、順序隨機、fixed frames、marginal ms/frame），3 rounds；**差異 < 1.5% 一律標 ≈**（`suite_speed.json` 的 `min_effect_pct`=1.5），不上色。
- TV：**test12（4 speaker，沒用於任何調參）**，`sampled`（使用者實際聽到的路徑）+ `greedy`，cluster bootstrap 95% CI；分「已生成 codebooks／tail」與逐 codebook。注意 **prior／zero 的 tail TV 衡量的是「丟掉多少資訊」，不是品質本身**，不可與已生成部分直接平均比較；Talker TV（teacher-forced）才反映回饋偏移。
- Decoder 上界（`codec_trunc.py`）：同一組 BF16 codes，只改 decoder 保留 K 層，量 log-mel／MR-STFT 距離與 Whisper／WavLM（同 seed 配對）。這是 prior／zero 的**最佳情況**：Talker 回饋不受影響。
- 最終：96 句 × 3 seed（`run_suite.py quality`，SIM 用 `loto` centroid，seed 對同 seed 參考），看 WER／CER／SIM 的配對 CI 是否含 0、是否新增 runaway／亂碼（BF16 本身也有，不可單句歸因）。
- **採用門檻（建議，可調）**：timing 的 CI 乾淨且 ≥1.5%；Talker TV 相對 `kopt` 增加 ≤ 0.02；decoder 上界的 CER／WER 配對 CI 含 0；96×3 品質 CI 含 0 且無新增亂碼。UTMOS／人耳聽測仍未做，若要正式採用 K≤10 應補。

## 5　實作與測試（已完成，無 GPU）

| 檔案 | 內容 |
|---|---|
| `speed_knobs.py` | `SPEED_CP_PASSES`／`SPEED_TAIL`／`SPEED_DEC_TAIL`／`SPEED_EXIT_LAYERS`／`SPEED_EXIT_FROM`；decoder patch；usage prior |
| `kopt_lab/kopt_cp.py`（+8 行，CRLF 保留） | `KOPT_TTC=1`／`KOPT_TTC_MATS`：Talker W4 g64 矩陣走 Tensor Core GEMV；暴露 `g._kopt_parts` 給 hook |
| `suite_speed.json` | 15 個 config（bf16、kopt、T4／T4tc／T4tc_qg、K12p／K10p／K8p／K10z／K12h／K10h、X3@8／X4@4、T4tc+K12p／K10p） |
| `smoke.py` | 每個 config：CUDA graph 決定性、tail code 檢查、wav 有限、state rebuild（F1 類 bug）、eager teacher forcing |
| `speed_tv.py`、`codec_trunc.py`、`tables.py`、`run_speed.sh` | TV（逐 codebook）、decoder 上界、表格（含 ↑↓）、一鍵腳本 |
| `tests/` | 32 個 CPU 測試（假 launch 驗證：pass 數、層數、每個 head 的 hidden 來源、tail 對 Talker／decoder 的值、teacher-forcing log、設定驗證；decoder patch 對真實 `SplitResidualVectorQuantizer`）；既有 `tests/review`＋`repro/tests` 60 個仍通過 |

**已知限制**：(1) Talker 各矩陣形狀與 CP 相同（qkv 4096×1024、gu 6144×1024、down 1024×3072），所以沿用 CP 已驗證的 `tc_gemv`，但 Talker 版本（28 層、不同 `PDL` 鏈）沒在 GPU 跑過，由 smoke 與 TV 把關；(2) `speed_knobs` 只支援 B=1 的 kopt CUDA sampler 路徑，其他路徑 raise `NotImplementedError`；(3) `SPEED_EXIT` 的頭沒有訓練過；(4) 未碰 batch 路徑（bserve）。

## 6　本機要跑什麼（約 3 小時 GPU，遵守 `.gpu_lock`）

```bash
cd <repo>   # 套用 exp/speed-tradeoff 之後
./benchmarks/speed_lab/run_speed.sh test      # ~5 min：CPU 測試 + 每 config 1 分鐘 smoke；任何 FAIL 先回報不要繼續
./benchmarks/speed_lab/run_speed.sh timing    # ~60–80 min：15 configs × 3 rounds → results/timing_*/summary.md
./benchmarks/speed_lab/run_speed.sh tv        # ~20–30 min：test12 逐 codebook TV → tv_speed.json + tv_table.md
./benchmarks/speed_lab/run_speed.sh codec     # ~30 min：decoder-only 截斷 + Whisper/WavLM → codec_table.md
# 依結果挑 1–2 個點，再跑 96×3 品質（hours）：
./benchmarks/speed_lab/run_speed.sh quality kopt,kopt+K12p,kopt+T4tc+K12p
python benchmarks/speed_lab/tables.py frontier <timing_dir> <tv_speed.json> [quality_dir]   # 合併 Pareto 表
```
上傳 `benchmarks/speed_lab/results/*`（wav 不用）。若 smoke 在 `T4tc` 失敗，先退回 `kopt+T4`（FMA）再比。

## 6.0　下一步（依實測更新）

1. **codec 重跑（約 10 分鐘）**：上次失敗是 `run_speed.sh` 的 `$IMPLS` 用 `ls -d codec_*`，連 `codec_trunc.json`／`codec.log` 也列進去，eval_score 拒絕含 `.` 的名稱。已改成只列目錄並加檢查。
2. **96 句品質（優先）**：`SEEDSETS=A ./benchmarks/speed_lab/run_speed.sh quality kopt,kopt+T4tc_qg,kopt+K12h,kopt+K10h,kopt+T4tc_qg+K10h`（先 seed A；差異不明顯再補 B、C）。
3. 若 tail heads 音質不夠：訓練 tail heads（KL 蒸餾），把 tail TV 從 0.45–0.64 拉低，速度不變。

## 6.1　更新（本機 smoke 第一輪）

- 800f576 在本機 smoke：bf16、kopt、T4、T4tc、T4tc_qg 等通過；`K12p／K10p／K8p／K10z／T4tc+K12p／T4tc+K10p` 失敗，訊息為 `Expected all tensors to be on the same device, cuda:0 and cpu`。
- **原因在 `smoke.py` 的檢查，不是在 `speed_knobs`**：smoke 把 CPU 上的生成 codes 與 tokenizer 所在 GPU 上的 usage prior argmax 相比。失敗發生在 prior/zero 的「tail code 檢查」那一行，之後的 wav 有限性、state rebuild、teacher forcing 檢查沒有執行，所以這 6 個 config 的那幾項仍待驗證。生成本身（兩次 CUDA graph 重放）已跑完。
- 修正：`usage_prior` 一律回傳 CPU tensor，新增 `prior_tail_codes()`；各消費者（`mean_codeword`、`tail_constants`、decoder patch 的 `tail.to(device, dtype)`）都明確搬 device。其他 tensor 逐一檢查過，無同類問題。新增 1 個 CPU 測試（共 33 個）。
- 請重跑 `run_speed.sh test`（只需要重跑 smoke）。

## 7　誠實的限制與下一步

- 所有收益／風險為估算；若 K10p 實測速度低於估算（例如 PDL 重疊使每 pass 實際成本 <90 µs），優先序可能改變。
- 若 prior tail 的 Talker TV 偏移太大：下一步是**訓練尾端 heads**（對 BF16 teacher 做小規模 KL 蒸餾，輸入 = 第 K 個 hidden 與已選 code），把 tail 品質從「prior」拉到「接近完整 CP」，成本約等於 QAD 的 CP 訓練（數分鐘）；這比 early exit 更有希望，但需要 GPU 與訓練腳本，本輪未做。
- Talker 層跳過需要蒸餾訓練，未做。
- UTMOS、人耳聽測仍缺。
