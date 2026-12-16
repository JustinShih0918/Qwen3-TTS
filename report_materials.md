# 報告素材索引（`report_materials.md`）

> 給組員寫期末報告用：我們（量化、fused／kopt kernels、streaming、prefill、batch、速度旋鈕、benchmark 與正確性審查）有哪些**數據、圖表、實驗**，各自證明什麼、關鍵數字、檔案在哪。不重述團隊原有的 Triton fast path／CUDA Graph 工作（只當 baseline）。
> 路徑都是 repo 內相對路徑；只在本機／Drive 的另外標註。硬體預設為 **RTX 5070 Ti（sm_120）**；數字的方向：**↓** 越低越好、**↑** 越高越好。指標定義見 [`docs/dev-log/00-metrics.md`](docs/dev-log/00-metrics.md)，總導覽見 [`docs/dev-log/README.md`](docs/dev-log/README.md)，接手與開關見 [`docs/dev-log/HANDOFF.md`](docs/dev-log/HANDOFF.md)。
> 圖表只有 2 張 PNG（下面 B、C 類）；其餘都是表格，可直接從對應 markdown 複製成報告的表。

## A　組別比較（HF 原版 → team 既有優化 → 我們）

| 素材 | 證明什麼 | 關鍵數字 | 位置 |
|---|---|---|---|
| **總表**：HF 原版／team fast path／量化／fused／kopt／速度選項 | 每一層優化的累積效果 | e2e RTF（medium）1.388 → 0.086 → 0.046 → 0.041 → **0.033** → 0.027；marginal ms/frame 6.46 → 3.23 → 2.93 → **2.33（2.78×）** → 1.82（3.55×） | [`docs/dev-log/15-ablation-5070ti.md`](docs/dev-log/15-ablation-5070ti.md) §2；精簡版在 [`00-metrics.md`](docs/dev-log/00-metrics.md) 開頭 |
| team ladder（eager → +Triton → +CUDA Graph → fast） | team 既有優化各自的貢獻（baseline） | HF 110.7 ms/step → fast 6.58；harness marginal 38.7 → 15.5 → 12.5 → 6.46 | 同上 §2.1；原始：`benchmarks/repro/results/e2e_modes_5070ti/*.json`、`benchmarks/repro/results/run_abl_5070ti/blocks/` |
| 我們 vs HF 的 RTF 倍率 | 簡報用的一句話數字 | 預設推薦約 **42×**、速度選項約 52×（e2e RTF） | 同上 §2.2 |
| 舊版（12/14）全量 5-round run | 另一個 session 的交叉驗證 | BF16 6.574／量化 3.259／fusedT 2.951／koptT 2.377 ms/frame（差 ≤ 2%） | `benchmarks/repro/results/run_20261214_053530/summary.md`、`run_integ/summary.md`；總表 [`docs/dev-log/README.md`](docs/dev-log/README.md) §1 |
| 團隊舊 ablation（hf／fast-eager／…，別台機器或 session） | 早期對照，**不要與今天數字混用** | HF 68 ms/step（舊） | `benchmarks/results/ablation_*_bs1.json`、`benchmarks/bench_e2e.py` |
| Justin 的最終版（新 Code2Wav）在 5070 Ti 上重跑 | 新 Code2Wav 在 5070 Ti 上同樣有效 | vocoder 解碼 medium 47.6 → 13.2 ms；RTF 0.0331 → **0.0303**；速度選項 0.0239 | [`15-ablation-5070ti.md`](docs/dev-log/15-ablation-5070ti.md) §8；`benchmarks/repro/results/native_5070ti/`、`run_native_5070ti.sh`、`native_report.py` |
| Justin 的 4090 全套結果（原生 HF 68.6 ms/frame、RTF 0.861 → 最終 0.0285 等） | 4090 上的完整對照與逐步消融（**不同硬體，另列**） | koptT 對 BF16 2.63×；推薦配置 RTF 約 29–30× 即時 | [`docs/REPORT_zh-TW.md`](docs/REPORT_zh-TW.md) §6；[`11`](docs/dev-log/11-code2wav-kernel.md)、[`12`](docs/dev-log/12-w8-prefill-idempotent.md)、[`13`](docs/dev-log/13-tail-head-distill-and-nsight.md)；`benchmarks/repro/results/native_vs_ours/`、`ladder_4090/` |
| 腳本 | 重跑整組 | — | `benchmarks/repro/make_suite_ablation.py`、`suite_ablation.json`、`run_e2e_modes.sh`、`ablation_report.py` |

## B　消融實驗（各項優化的獨立貢獻）

| 素材 | 證明什麼 | 關鍵數字 | 位置 |
|---|---|---|---|
| **量化逐項加上／拿掉** | 量化的收益來自哪一部分 | 只做 CP W4 QAD ▼40%；只做 Talker W8 ▼10%；只換 kernel 不減 bit ▼5.8%；heads W8 無速度貢獻（≈）；拿掉 CP prefill GEMV ▲4.5%🔴；QAD vs clip-GPTQ 速度相同 | [`15-ablation-5070ti.md`](docs/dev-log/15-ablation-5070ti.md) §3 |
| **kopt 逐項加上／拿掉（leave-one-out）** | fused／kopt 各步驟的貢獻 | fused ▼9.5%、kopt P1–P6 再 ▼20.7%；拿掉 PDL ▲8.9%🔴（最大單項）、sampler ▲7.2%、TC GEMV ▲5.3%、step-0 ▲4.3%（後三項 ≈，離群 round）；P1 不能單獨拿掉（crash） | 同上 §4、§5；逐步加上的原始解釋 [`03-fused-kopt-kernels.md`](docs/dev-log/03-fused-kopt-kernels.md) |
| **速度選項消融** | Talker W4 與 CP tail heads 各自貢獻 | Talker W4 ▼10.8%🟢、K12h ▼9.8%（≈）、疊加 ▼21.0%🟢、+K10 ▼27.1%🟢 | 同上 §6；[`08-speed-tradeoff.md`](docs/dev-log/08-speed-tradeoff.md) |
| streaming／prefill／batch 開關對照 | 獨立項目的開／關 | TTFA 28.8 → 11.1（streaming）→ **7.4 ms**（+ prefill graph）；Bmax 1 → 8：425 → 1581 frames/s | 同上 §7；原始見 F 類 |
| 原始 JSON | 每個 round／config | 130 個 block + 5 個 crash 紀錄 | `benchmarks/repro/results/run_abl_5070ti/blocks/`、`results/report/ablation_summary.json`、`results/report/frag_*.md` |

## C　Bottleneck 轉移與 roofline（**圖**）

| 素材 | 證明什麼 | 關鍵數字 | 位置 |
|---|---|---|---|
| **`bottleneck_shift.png`**：每 frame 時間堆疊圖（絕對值＋占比） | 瓶頸依序從 Python／launch（HF）→ DRAM 權重頻寬（team Graph）→ 小 kernel／idle（量化後）→ GEMV 本體與 Code2Wav（kopt 後） | GPU idle：HF 84%／team 8%；BF16 GEMV 占 73% → 量化 46% → kopt 64%；Code2Wav 占 e2e 0.3% → 4.7% → **12.2%（kopt）** → 14.7% | [`docs/dev-log/bottleneck_shift.png`](docs/dev-log/bottleneck_shift.png)；說明 [`14-bottleneck-roofline.md`](docs/dev-log/14-bottleneck-roofline.md) §2；原始 `benchmarks/repro/results/bn/kin_*.json`、`bn_summary.json` |
| **`roofline.png`**：5070 Ti roofline（ncu） | 全部 decode kernel 都在 memory 側；BF16 GEMV 貼屋頂，量化後 DRAM 流量大降、achieved 頻寬下降是因為 latency 主導 | BF16 `gemvx` 622 GB/s（DRAM 70.7%）、3340 MB/frame → 量化 1204 → kopt 1116 → 速度選項 **821 MB/frame**；kopt 之後 GEMV 383–414 GB/s（44–47%） | [`docs/dev-log/roofline.png`](docs/dev-log/roofline.png)；說明 [`14-bottleneck-roofline.md`](docs/dev-log/14-bottleneck-roofline.md) §3；原始 `benchmarks/repro/results/bn/ncu_*.csv`、`roofline_summary.json` |
| 舊版單配置診斷（fused 時） | CP 是小 kernel latency-bound，不是權重重讀 | 每 frame 810 個 CP kernel；memory 下限 0.7–0.8 ms vs 實測 2.94 ms；L2 persisting 反而 DRAM ▲186%🔴 | [`02-bottleneck-profiling.md`](docs/dev-log/02-bottleneck-profiling.md)、`benchmarks/cp_reuse_lab/BOTTLENECK_ROOFLINE_zh-TW.md`、`CP_BOTTLENECK_PROFILING_zh-TW.md` |
| 腳本 | 重畫圖／重跑 profiling | — | `benchmarks/repro/{bn_prof.py,run_bn.sh,bn_analyze.py,ncu_roofline.py}` |

## D　量化、TV 與品質

| 素材 | 證明什麼 | 關鍵數字 | 位置 |
|---|---|---|---|
| 量化器比較（RTN → GPTQ → GPTAQ → NF4／NVFP4 → **QAD**） | QAD 是最大品質槓桿且不需新 kernel | CP TV：RTN 0.417 → clip-GPTQ 0.265 → **QAD 0.158（▼62%）**；argmax 一致 0.43 → 0.75 | [`01-quantization.md`](docs/dev-log/01-quantization.md)；`benchmarks/quant_lab/RESULTS_zh-TW.md`、`benchmarks/QUANT_OPTLOG_zh-TW.md`；原始 `benchmarks/quant_lab/results/qad_*.json` |
| **QAD 權重**（不在 git） | 重現 QAD 配置必需 | `qad_cp_a_qstore.pt`、`qad_t_c_qstore.pt` | **Drive**：<https://drive.google.com/drive/folders/1dpnexl7-g6VRy8L2n5Jh8SkdYbrGaHxz?usp=sharing>；本機 `D:\Projects\PP\final\quant_lab\results\`（repo 上一層）；或 `benchmarks/quant_lab/qad_repro.sh`（約 40 分鐘） |
| **TV：速度選項與各配置（今天重跑）** | 速度選項以 TV 換速度；量化／kopt 在噪音底內 | 見 [`15-ablation-5070ti.md`](docs/dev-log/15-ablation-5070ti.md) §6 表 | `benchmarks/repro/results/tv_abl/tv/*.json`；腳本 `benchmarks/repro/tv_eval.py` |
| **品質：96 句 × 3 seed（WER／CER／SIM，同 seed 配對）** | 量化、fusedT、koptT 對同 seed BF16 無可偵測差異（≈，不是「相同」） | SIM Δ −0.001 [−0.004, +0.002]；CER Δ −0.168 [−0.349, +0.012]；MDE80 見表 | `docs/dev-log/data/run_quality/quality_stats.md`、`quality_stats.json`、`quality_report.txt`；方法 [`05-benchmark-methodology.md`](docs/dev-log/05-benchmark-methodology.md) |
| 速度選項品質 | 速度選項在 96 × 3 上對 kopt／BF16 皆 ≈ | Talker TV 0.014 → 0.063（▲）；K12h tail TV 0.45–0.53 | [`08-speed-tradeoff.md`](docs/dev-log/08-speed-tradeoff.md)；`benchmarks/speed_lab/results/quality_*/`、`tv_*/` |
| 峰值顯存 | 量化的代價 | 2.08 → 2.55 GiB（▲23%）；速度選項 2.40 | [`15-ablation-5070ti.md`](docs/dev-log/15-ablation-5070ti.md) 各表 peak GiB 欄 |
| 沒做的品質項目 | 報告限制章節要提 | 沒有 UTMOS、沒有人耳聽測；樣本 96 × 3 | [`HANDOFF.md`](docs/dev-log/HANDOFF.md) §5；`benchmarks/repro/utmos_score.py`（已備未驗證） |

## E　Kernel／系統優化

| 素材 | 證明什麼 | 關鍵數字 | 位置 |
|---|---|---|---|
| fused CP／Talker | 減少 kernel 數 | kernels 1128 → 約 700／frame；fused ▼7.9–9.5% | [`03-fused-kopt-kernels.md`](docs/dev-log/03-fused-kopt-kernels.md)；`benchmarks/cp_reuse_lab/`（`KERNEL_FUSION_zh-TW.md`、`REPORT_zh-TW.md`） |
| kopt P1–P6（128-bit GEMV、PDL、CUDA sampler、step-0、Tensor Core W4 GEMV） | 逐步優化與 PDL 是最大槓桿 | 2.350 ms/frame（逐步加上 ▼28.2%🟢）；kernels 586／frame；PDL ▼7.5%；bit-exact | `benchmarks/kopt_lab/`（`README.md`、`results/bench_p*.json`、`bench_final.json`、`prof_*.json`） |
| streaming Code2Wav | exact streaming，首包延遲 | TTFA 28.8 → **11.1 ms**（▼61%）；codes 14/14 相同；成本模型固定 2.45 ms + 0.18 ms/frame | [`06-streaming-code2wav.md`](docs/dev-log/06-streaming-code2wav.md)；`benchmarks/arch_lab/`（`ARCH_OPPORTUNITIES_zh-TW.md`、`results/stream*.json`） |
| prefill graph + prompt cache | prefill 是 host-bound | TTFA 10.99 → **7.39 ms**；prefill 4.86 → 2.35 ms；bit-identical | [`07-prefill-ttfa.md`](docs/dev-log/07-prefill-ttfa.md)；`benchmarks/prefill_lab/PREFILL_TTFA_zh-TW.md`、`results/e2e.json` |
| batch ≤ 8 + continuous batching | 多請求吞吐 | Bmax 8：靜態 2126、engine 飽和 **1581 frames/s（126× realtime）**；B = 1 與 kopt 逐 bit 相同；含 Code2Wav 為模擬 1310 | [`09-batch-serving.md`](docs/dev-log/09-batch-serving.md)；`benchmarks/batch_lab/BATCH_SERVING_zh-TW.md`、`results/bench_serve.json`、`bench_batch.json` |
| 速度旋鈕 | 用品質換速度的前緣 | `T4tc_qg+K12h` 1.81（▼23.5% vs kopt）、`K10h` 1.67（▼29.4%） | [`08-speed-tradeoff.md`](docs/dev-log/08-speed-tradeoff.md)；`benchmarks/speed_lab/SPEED_TRADEOFF_zh-TW.md`、`results/timing_*/` |

## F　正確性與方法（可信度）

| 素材 | 證明什麼 | 關鍵數字 | 位置 |
|---|---|---|---|
| 正確性審查 F1–F14 | 找到並修掉 graph 重建後的懸空指標（F1）；sanitizer 全 0 errors | PDL on/off graph 下 12/12 bit-identical；state rebuild 6/6；koptT memcheck 0 errors | [`04-correctness-review.md`](docs/dev-log/04-correctness-review.md)；`docs/REVIEW_CP_OPT_CORRECTNESS_zh-TW.md`；`benchmarks/review_lab/results/` |
| benchmark 方法審查 | 舊方法的 4 項會改結論的問題；統計單位是 round；跨 session 漂移約 2% | 撤回「zh CER −0.42」（seed 不同） | [`05-benchmark-methodology.md`](docs/dev-log/05-benchmark-methodology.md)；`benchmarks/BENCHMARK_METHODOLOGY_REVIEW_zh-TW.md` |
| 整合回歸（12/14） | 全部新功能預設關閉，行為與整合前相同 | kopt_test CP 14/14、Talker 60/60；CPU 測試 271 passed／4 環境相關 failed（見 reproduce.md） | `docs/dev-log/data/integration_20261214/`、[`README.md`](docs/dev-log/README.md) §6、[`reproduce.md`](docs/dev-log/reproduce.md) |

## G　負面結果（不要重做；報告「嘗試過但無效」章節）

| 方向 | 結論 | 位置 |
|---|---|---|
| L2 persisting window／evict hint、CP 權重駐留 | DRAM ▲186%🔴，無收益 | [`10-negative-results.md`](docs/dev-log/10-negative-results.md)、[`02`](docs/dev-log/02-bottleneck-profiling.md) |
| Persistent megakernel（CP 14 步一個 kernel） | +5%～+52%🔴（grid barrier 比 PDL 貴） | [`10`](docs/dev-log/10-negative-results.md)；原始 `D:\Projects\PP\final\persist_wt`（分支 `cp-persist` `4ed85f7`，本機） |
| CP Jacobi／speculative（`spec-s2`） | 理論上限只省 5–27% CP，no-go | [`10`](docs/dev-log/10-negative-results.md)；本機 `D:\Projects\PP\final\spec_wt`（分支 `spec-s2`） |
| NF4 LUT GEMV | e2e ▲5.3%🔴 | [`10`](docs/dev-log/10-negative-results.md)；備份 bundle `D:\Projects\PP\final\branch_backup_20261214.bundle`（`exp/nf4-lut-gemv`） |
| NVFP4、SINQ、keep-k、GPTAQ α = 1、FP8 KV、2:4 稀疏、SVD | 無收益或有風險 | [`10`](docs/dev-log/10-negative-results.md) |
| split-K、`attn_split` NSPLIT、P3 attention、Triton→CUDA 單純改寫、host sync | ≈ 或 ▲🔴 | [`10`](docs/dev-log/10-negative-results.md)、[`03`](docs/dev-log/03-fused-kopt-kernels.md) |
| early exit、CP prior／zero 截斷 | TV 大幅變差，不採用 | [`08-speed-tradeoff.md`](docs/dev-log/08-speed-tradeoff.md) |

## H　環境與重現

| 素材 | 位置 |
|---|---|
| 一頁接手指南（開關總表、推薦配置、限制、下一步） | [`docs/dev-log/HANDOFF.md`](docs/dev-log/HANDOFF.md) |
| 重現指令 | [`docs/dev-log/reproduce.md`](docs/dev-log/reproduce.md)；各 lab 的 `run.sh`／`run_all.sh` |
| 已知陷阱（CRLF、GPU 鎖、WDDM／OOM、`--out`、寫死路徑…） | [`docs/dev-log/pitfalls.md`](docs/dev-log/pitfalls.md) |
| 分支對照與備份 | [`docs/dev-log/branches-and-backups.md`](docs/dev-log/branches-and-backups.md) |
| Docker image／GPU benchmark 容器 | `docker/Dockerfile`（`benchmark` stage）、`docker/compose.benchmark.yaml` |
| 硬體／環境（今天的 run） | RTX 5070 Ti、torch 2.8.0+cu128、driver 610.88、SM 約 2.9 GHz、throttle 0%（`benchmarks/repro/results/run_abl_5070ti/summary.md` 開頭） |

> 另外：[`docs/REPORT_zh-TW.md`](docs/REPORT_zh-TW.md) 是 Justin 整理的報告用統整（原理＋4090 數字），本檔補的是 5070 Ti 的組別比較、消融、bottleneck／roofline。

## 引用時要帶的限制

1. 跨 session 漂移約 2%；今天的 run 有離群 round，所以表中數字是 round 中位數，≈ 代表「分不出」不是「等價」（[`15`](docs/dev-log/15-ablation-5070ti.md) §1）。
2. 5070 Ti 與 4090（無 PDL）的數字不可直接比；Justin 的 4090 最終版已在 5070 Ti 上用他的 `bench_native.py` 重跑（[`15`](docs/dev-log/15-ablation-5070ti.md) §8），但蒸餾 tail heads 權重不在 git，`K12hc`／`K10hc` 沒有在 5070 Ti 量。
3. TTFA 是 GPU 時間軸（不含 tokenizer／API 層）；batch engine 尚未接 Code2Wav（含 Code2Wav 的吞吐為模擬）。
4. 品質樣本 96 句 × 3 seed，Whisper／WavLM 自動評分；沒有 UTMOS／人耳聽測。
5. ncu 為逐 kernel 重放，絕對時間偏高；roofline 與堆疊圖用於比例（[`14`](docs/dev-log/14-bottleneck-roofline.md) §3 方法限制）。
