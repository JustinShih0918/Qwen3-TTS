# Qwen3-TTS 0.6B 量化獨立實驗報告(RTX 5070 Ti, sm_120)

## 0. 摘要與基準說明

- **基準**:repo 正式進度是 `origin/docker-dev-env`(`100ee98`,Justin 的 fast path:CUDA Graph + Triton,BF16)。本機工作樹裡 `5e52e3a` 之後的 commit 與未 commit 修改是 GPT Codex 的實驗,**不是**組員進度,僅作參考。
- **獨立性**:所有實驗程式在 `D:\Projects\PP\final\quant_lab`,量化透過 `F.linear` shim 掛入,**不修改 repo 任何檔案**;GEMV kernel 原始碼取自 Codex 實驗(`cp_gemv.cu`/`cp_load.cuh`,sha256 見 `VENDORED.sha256`)。最終數字已在 `origin/docker-dev-env` 乾淨副本(`git archive`,無 Codex 修改)重跑確認。
- **推薦配置**:CP stack W4 g64(clip-GPTQ)+ CP 2-token prefill 改走 GEMV + CP 15 個 heads W8 + Talker 28 層 W8(GPTQ)+ codec_head W8。repo BF16 6.50 → **3.24 ms/frame(2.0×)**;WER/CER/SIM 與 BF16 無可偵測差異(兩組 seed)。
- **激進配置**:Talker 全 W4 g64(clip-GPTQ)→ 3.05 ms/frame(2.13×),兩組 seed ASR/SIM 仍無差異,但 teacher-forced TV 0.075,建議保留為選項。
- **環境**:RTX 5070 Ti 16 GB,driver 610.88,Docker image `qwen3-tts-bench-bench`(PyTorch 2.8.0+cu128、Triton 3.4、FlashAttention 2.8.3),checkpoint `85e237c12c02…`。Whisper-large-v3-turbo / WavLM-base-plus-sv 為 pin 住的本地 snapshot。
- **方法**:先用 teacher-forced fake-quant 掃描(快、可比較),挑出配置後以真實 packed kernel 計時,最後跑 96 句×2 seed 組 ASR/SIM。

## 1. 實驗流程與檔案

| 步驟 | 腳本 | 輸出 |
|---|---|---|
| 敏感度(RTN) | `sweep1.py` | `results/sweep1_rtn_sensitivity.json` |
| 校準式量化(GPTQ/clip,g32/64/128,W4/W6/W8) | `sweep2.py` | `results/sweep2_calibrated.json` |
| GPTAQ(α=1) / Talker damping | `sweep3.py`、`sweep3b.py` | `results/sweep3*.json` |
| GPTAQ α 縮放 | `sweep3c.py` | `results/sweep3c_alpha.json` |
| FP8 KV | `sweep4.py` | `results/sweep4_fp8kv.json` |
| 真實計時 | `real_bench.py` | `results/real_bench*.json` |
| 品質 | `qual_gen.py` + `eval_score.py` | `results/quality_a/` |
| repo 乾淨副本驗證 | `validate_team.py` + `real_bench.py` | `results/validate_team_tv.json`、`results/real_bench_team100ee98.json` |
| 本報告表格 | `build_report.py` | — |

重現:`quant_lab/run.sh python <script>`(需 Docker Desktop;`REPO_HOST=<路徑>` 可切換掛載的 repo)。

## 2. 名目權重位元組 / frame(依 shape 計算,不是實測 DRAM)

CP stack 每 frame 執行 15 次,名目上讀 15×;實機 W4 stack(42 MiB)大致常駐 L2,所以另列「唯一權重」(每個權重只算一次)。

| 配置 | Talker MiB | CP stack ×15 MiB | CP heads MiB | **名目合計 MiB** | 唯一權重 MiB |
|---|---:|---:|---:|---:|---:|
| BF16 (repo baseline) | 846 | 2250 | 60 | **3156** | 1056 |
| CP W4g64 | 846 | 741 | 60 | **1647** | 948 |
| + CP prefill via GEMV | 846 | 633 | 60 | **1539** | 948 |
| + CP heads W8 | 846 | 633 | 30 | **1509** | 918 |
| + Talker W8 + codec_head W8  (recommended) | 424 | 633 | 30 | **1087** | 497 |
| Talker attn W4 / mlp W8 | 350 | 633 | 30 | **1013** | 423 |
| + Talker W4g64 (aggressive) | 239 | 633 | 30 | **902** | 312 |

Talker KV(BF16)每 token 112 KiB:context 200 token 約 22 MiB/frame、1000 token 約 112 MiB/frame。

## 3. 真實計時(CUDA Graph、batch 1、medium、7 trials 中位數)

A = 本機工作樹(Codex 實驗分支 `ae79028` + 未 commit 修改,固定 150 frames);B = **repo 正式分支 `origin/docker-dev-env`(`100ee98`)乾淨副本**(自然 EOS,以實際 frames 正規化)。兩者都用 lab 自帶 shim 掛入量化,B 完全不含 Codex 的修改。

| 配置 | A ms/frame | A 加速 | B ms/frame(repo) | B 加速 |
|---|---:|---:|---:|---:|
| BF16 | 6.632 | 1.00× | 6.497 | 1.00× |
| Codex CP W4 absmax(參考,非 repo) | 4.184 | 1.58× | - | - |
| CP W4g64 clip-GPTQ | 4.148 | 1.60× | - | - |
| + CP prefill GEMV | 4.050 | 1.64× | - | - |
| + CP heads W8 | 3.977 | 1.67× | 3.897 | 1.67× |
| + Talker W8(推薦) | 3.310 | 2.00× | 3.238 | 2.01× |
| + Talker attn W4 / mlp W8 | 3.207 | 2.07× | - | - |
| + Talker W4g64 | 3.058 | 2.17× | 3.051 | 2.13× |
| 僅 Talker W8 | 5.979 | 1.11× | - | - |

漂移檢查:A 的 BF16 重測 6.625(首測 6.632);B 的 BF16 重測 6.490(首測 6.497)。

## 4. Teacher-forced 敏感度(fake-quant,6 句 held-out、約 590 frames)

TV = 實際 top-k=50、T=0.9 抽樣分佈與 BF16 的 total variation(越小越好);噪音底線:BF16 重跑為 0。Talker 量化會透過 hidden state 影響 CP,所以 CP TV 也會上升。

### 4.1 單一元件、免校準 RTN(sweep1)

| 配置 | Talker TV | Talker argmax | CP TV | CP argmax |
|---|---:|---:|---:|---:|
| c_attn W8 rtn | 0.0000 | 1.000 | 0.0454 | 0.933 |
| c_attn W4g64 rtn | 0.0000 | 1.000 | 0.3076 | 0.564 |
| c_mlp W8 rtn | 0.0000 | 1.000 | 0.0473 | 0.927 |
| c_mlp W4g64 rtn | 0.0000 | 1.000 | 0.3070 | 0.545 |
| c_head W8 rtn | 0.0000 | 1.000 | 0.0140 | 0.979 |
| c_head W4g64 rtn | 0.0000 | 1.000 | 0.1086 | 0.809 |
| t_attn W8 rtn | 0.0141 | 0.990 | 0.0477 | 0.927 |
| t_attn W4g64 rtn | 0.0843 | 0.908 | 0.2384 | 0.644 |
| t_mlp W8 rtn | 0.0154 | 0.988 | 0.0525 | 0.921 |
| t_mlp W4g64 rtn | 0.1071 | 0.893 | 0.2799 | 0.593 |
| t_head W8 rtn | 0.0072 | 0.992 | 0.0000 | 1.000 |
| t_head W4g64 rtn | 0.0639 | 0.935 | 0.0000 | 1.000 |

### 4.2 CP stack W4:量化器與 group 比較(sweep2/3/3c)

| 配置 | Talker TV | Talker argmax | CP TV | CP argmax |
|---|---:|---:|---:|---:|
| CP W4g64 rtn | 0.0000 | 1.000 | 0.4170 | 0.428 |
| CP W4g64 clip | 0.0000 | 1.000 | 0.3662 | 0.476 |
| CP W4g64 gptq | 0.0000 | 1.000 | 0.3036 | 0.559 |
| CP W4g64 clip-gptq | 0.0000 | 1.000 | 0.2649 | 0.597 |
| CP W4g32 rtn | 0.0000 | 1.000 | 0.3732 | 0.478 |
| CP W4g32 clip-gptq | 0.0000 | 1.000 | 0.2455 | 0.627 |
| CP W4g128 rtn | 0.0000 | 1.000 | 0.4549 | 0.389 |
| CP W4g128 clip-gptq | 0.0000 | 1.000 | 0.2827 | 0.581 |
| CP W8 rtn | 0.0000 | 1.000 | 0.0549 | 0.916 |
| CP W8 gptq | 0.0000 | 1.000 | 0.0481 | 0.927 |
| CP W6g64 clip-gptq | 0.0000 | 1.000 | 0.0794 | 0.881 |
| CP W4g64 gptaq (α=1) | 0.0000 | 1.000 | 0.2676 | 0.608 |
| CP W4g64 clip-gptaq (α=1) | 0.0000 | 1.000 | 0.2494 | 0.634 |
| CP W4g32 clip-gptaq (α=1) | 0.0000 | 1.000 | 0.2293 | 0.656 |
| CP W4g64 clip-gptaq a=0.25 | 0.0000 | 1.000 | 0.2338 | 0.644 |
| CP W4g64 clip-gptaq a=0.5 | 0.0000 | 1.000 | 0.2289 | 0.645 |

### 4.3 CP heads(15 個 lm_head)

| 配置 | Talker TV | Talker argmax | CP TV | CP argmax |
|---|---:|---:|---:|---:|
| CP W4g64 clip-gptq + heads W8 rtn | 0.0000 | 1.000 | 0.2651 | 0.595 |
| CP W4g64 clip-gptq + heads W8 gptq | 0.0000 | 1.000 | 0.2650 | 0.598 |
| CP heads W4g64 clip-gptq | 0.0000 | 1.000 | 0.0497 | 0.927 |
| CP heads W6g64 clip-gptq | 0.0000 | 1.000 | 0.0163 | 0.977 |

### 4.4 Talker(28 層)

| 配置 | Talker TV | Talker argmax | CP TV | CP argmax |
|---|---:|---:|---:|---:|
| Talker W8 rtn (attn+mlp) | 0.0162 | 0.985 | 0.0561 | 0.913 |
| Talker W8 gptq | 0.0137 | 0.985 | 0.0479 | 0.927 |
| Talker W4g32 rtn | 0.1108 | 0.893 | 0.3123 | 0.539 |
| Talker W4g32 clip-gptq | 0.0663 | 0.918 | 0.1672 | 0.738 |
| Talker W4g64 rtn | 0.1314 | 0.859 | 0.3449 | 0.510 |
| Talker W4g64 clip-gptq | 0.0749 | 0.923 | 0.1847 | 0.715 |
| Talker W4g128 rtn | 0.1420 | 0.863 | 0.3836 | 0.462 |
| Talker W4g128 clip-gptq | 0.0818 | 0.906 | 0.1981 | 0.694 |
| Talker W6g64 clip-gptq | 0.0221 | 0.975 | 0.0659 | 0.900 |
| Talker attn W8 + mlp W4g64 clip-gptq | 0.0601 | 0.936 | 0.1555 | 0.761 |
| Talker attn W4g64 + mlp W8 | 0.0471 | 0.946 | 0.1164 | 0.822 |
| Talker head W8 rtn | 0.0072 | 0.992 | 0.0000 | 1.000 |
| Talker W4g64 clip-gptaq a=0 (=GPTQ) | 0.0754 | 0.921 | 0.1804 | 0.717 |
| Talker W4g64 clip-gptaq a=0.25 | 0.0722 | 0.925 | 0.1626 | 0.753 |
| Talker W8 gptaq a=0.25 | 0.0132 | 0.987 | 0.0461 | 0.931 |
| Talker W8 gptaq damp0.1 (α=1) | 0.3481 | 0.662 | 0.5281 | 0.302 |
| Talker W4g64 clip-gptaq damp0.1 (α=1) | 0.4212 | 0.554 | 0.5742 | 0.257 |
| Talker W8 gptaq damp0.5 (α=1) | 0.2454 | 0.742 | 0.4111 | 0.426 |
| Talker W4g64 clip-gptaq damp0.5 (α=1) | 0.2704 | 0.730 | 0.4397 | 0.392 |
| Talker W4g64 clip-gptaq (α=1, damp0.01) | 0.9992 | 0.000 | 0.9606 | 0.009 |
| Talker W8 gptaq (α=1, damp0.01) | 0.9960 | 0.003 | 0.9722 | 0.005 |

> GPTAQ 的非對稱項在 α=1(組員 Codex 版與論文公式的完整強度)對 CP 有些微幫助、對 Talker 會把模型破壞(TV≈1);加 α 縮放(論文官方預設 0.25 的思路)後 CP 最佳 α=0.5(0.229 vs GPTQ 0.265),Talker 僅 α=0.25 有小幅改善(CP 下游 0.163 vs 0.180)。Talker W8 用 GPTAQ 沒有增益。

### 4.5 CP 各 codebook 的 TV(誤差是否沿 15 步累積)

| codebook | W4g64 rtn | W4g64 clip-gptq | W8 rtn |
|---|---:|---:|---:|
| 1 | 0.173 | 0.106 | 0.025 |
| 2 | 0.272 | 0.164 | 0.035 |
| 3 | 0.287 | 0.179 | 0.040 |
| 4 | 0.324 | 0.195 | 0.043 |
| 5 | 0.353 | 0.218 | 0.046 |
| 6 | 0.393 | 0.234 | 0.050 |
| 7 | 0.407 | 0.256 | 0.052 |
| 8 | 0.432 | 0.267 | 0.055 |
| 9 | 0.458 | 0.287 | 0.058 |
| 10 | 0.476 | 0.306 | 0.061 |
| 11 | 0.498 | 0.325 | 0.065 |
| 12 | 0.519 | 0.336 | 0.067 |
| 13 | 0.530 | 0.352 | 0.073 |
| 14 | 0.554 | 0.365 | 0.075 |
| 15 | 0.579 | 0.383 | 0.078 |

## 5. 語音品質(96 句中英文/seed 組,Whisper-large-v3-turbo + WavLM-sv,自然 EOS)

每個 seed 組各 96 句(48 句 × 2 seeds)。runaway = 時長 > 2×HF 同句且 > 8 s。

品質 WAV 是在本機工作樹(Codex 分支)上以 lab 的 GEMV 掛入產生(數學上與後來 shim 版相同;shim 版在 repo 乾淨副本以 TV 與計時重現驗證,見 `results/validate_team_tv.json`:cp4+h8 0.2651、+T8 0.0147/0.2668、+T4g64 0.0751 與原掃描完全一致)。`repo fast` 與 `hf` 的 WAV 取自 Codex 先前的 96 句評測(同 pipeline、同 seed)。評分腳本為 `eval_score.py`(= `benchmarks/eval_quality.py` 但 WavLM batch 由 16 改 2,避免 82 s runaway 造成 OOM;SIM 因 padding 與先前報告有 ±0.003 差異)。

| 配置 | seed 組 | WER(en)% | CER(zh)% | SIM | sec/char | runaway |
|---|---|---:|---:|---:|---:|---:|
| HF 參考 | A | 2.19 [0.8,4.0] | 0.83 [0.21,1.56] | 0.970 | 0.162 | 0 |
| HF 參考 | B | 2.09 [0.8,3.6] | 0.31 [0.00,0.62] | 0.976 | 0.165 | 0 |
| repo fast BF16 | A | 37.81 [1.2,109.8] | 0.61 [0.19,1.11] | 0.973 | 0.170 | 1 |
| repo fast BF16 | B | 5.47 [0.9,13.5] | 0.73 [0.31,1.25] | 0.973 | 0.166 | 1 |
| CP W4 + heads W8 | A | 2.06 [0.8,3.5] | 2.40 [0.21,6.15] | 0.971 | 0.172 | 0 |
| CP W4 + heads W8 | B | 6.57 [1.7,15.2] | 0.83 [0.31,1.35] | 0.972 | 0.172 | 1 |
| + Talker W8 | A | 2.07 [0.8,3.6] | 0.42 [0.10,0.83] | 0.975 | 0.167 | 0 |
| + Talker W8 | B | 2.22 [0.9,3.7] | 0.73 [0.21,1.46] | 0.975 | 0.168 | 0 |
| + Talker attn4/mlp8 | A | 1.93 [0.6,3.4] | 0.62 [0.21,1.15] | 0.973 | 0.169 | 0 |
| + Talker attn4/mlp8 | B | 72.92 [1.3,215.0] | 0.82 [0.21,1.62] | 0.971 | 0.178 | 1 |
| + Talker W4g64 | A | 2.08 [0.9,3.6] | 0.62 [0.10,1.25] | 0.973 | 0.171 | 0 |
| + Talker W4g64 | B | 1.89 [0.7,3.2] | 0.62 [0.21,1.25] | 0.971 | 0.169 | 0 |

注意:BF16 的 repo `fast` 本身在 seed A、B 各出現 1 次 runaway(38.7 s、約 14 s),所以 runaway 是此 sampling 設定的既有現象。量化配置同樣有 1 次(`CP W4+heads W8` seed B、`Talker attn4/mlp8` seed B,後者 81.8 s 撞到 1024 token 上限)。每組樣本數太小,無法判斷量化是否改變 runaway 率。

## 6. Talker KV cache FP8(E4M3,fake-quant)

| 權重 | KV | Talker TV | Talker argmax | CP TV |
|---|---|---:|---:|---:|
| BF16 weights | none | 0.0000 | 1.000 | 0.0000 |
| BF16 weights | dyn | 0.0223 | 0.982 | 0.0611 |
| BF16 weights | static | 0.0250 | 0.988 | 0.0703 |
| recommended W (CP4+h8+T8) | none | 0.0147 | 0.987 | 0.2668 |
| recommended W (CP4+h8+T8) | dyn | 0.0241 | 0.978 | 0.2713 |
| recommended W (CP4+h8+T8) | static | 0.0259 | 0.975 | 0.2721 |

dyn = 每 token-head 動態 scale(樂觀上限);static = 每層固定 scale(校準 amax:K 11.5–27、V 1.3–12)。FP8 KV 的 TV 成本約 0.02,與 W8 權重同量級;而在 ≤200 token 的 context 它只省約 11 MiB/frame(< 3% of 名目位元組),目前長度不值得做,僅在長文本(≥1000 token)才有意義。

## 7. 結論、限制與下一步

1. **Talker 是 CP 變 W4 後剩餘 I/O 的最大宗**:在 CP 已 W4 + heads W8 的基礎上,再把 Talker 轉 W8 讓 3.98 → 3.31 ms;Talker W8 幾乎無損(TV 0.014,與噪音同量級)。單獨 Talker W8(CP 維持 BF16)只有 6.63 → 5.98 ms,因為 CP 的 15× 讀取仍是主要成本。
2. **CP heads W8 無損**(TV 0.014);W4 heads 成本明顯(0.05)。heads 每 frame 都是不同位址,無法靠 L2 重用,所以 W8 化有實際收益(≈0.07 ms)。
3. **CP stack W4 的 TV 偏高(0.23–0.27)但 ASR/SIM 沒受影響**:這與 Codex 先前觀察一致;TV 是保守指標,最終以 ASR/SIM 為準。clip + GPTQ 比 absmax RTN 把 TV 從 0.417 降到 0.265;GPTAQ(α=0.5)進一步到 0.229;g32 約再降 0.02 但多讀 ~5% 位元組。
4. **CP 2-token prefill 改走 GEMV**(本 lab 新增):避免每 frame 讀 BF16 stack 150 MiB,省約 0.1 ms/frame。
5. **FP8 KV、GPTAQ 在目前序列長度下收益有限**(見 §4.2、§6)。
6. **限制**:單一 GPU(5070 Ti)與單一機器;計時 7 trials 中位數;品質 2 組 seed(各 96 句)——runaway 為罕見事件,樣本不足以斷定其率;沒有 UTMOS(需從 GitHub 下載 torch.hub 程式碼,未執行);fake-quant 回存 BF16 帶來約 2^-9 相對誤差;名目位元組非 Nsight 實測 DRAM;NVFP4/QAD/SINQ 尚未做(Blackwell 小 M decode 的 FP4 路徑需另開 kernel,不確定比 INT4 更快)。
7. **建議下一步**:(a)Nsight 量 DRAM bytes 驗證 §2;(b)對推薦配置跑第三組 seed 與聽測;(c)若要追更低延遲,瓶頸已轉到 launch/attention/sampling,而非權重 I/O;(d)長文本再評估 FP8 KV。
