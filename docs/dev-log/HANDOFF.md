# 組員接手指南（`cp-opt`，2026-12-14）

> 給組員，以及組員用的 agent。讀完這頁就能跑、能改、知道下一步做什麼；細節再按連結往下讀。
> 只寫我們這兩天的貢獻（量化、fused／kopt kernels、streaming、prefill、batch、速度旋鈕、benchmark 與正確性審查），不重述團隊原有的 Triton fast path、CUDA Graph 等工作。
> 圖例：**↓** 越低越好、**↑** 越高越好；▼／▲ 為相對基準的變化；🟢／🔴 只在 95% CI 不含 0 且 |變化| ≥ 1% 時標示，否則 **≈**；跨 session 約有 2% 漂移，小於約 2% 的差異不視為顯著。

## 1　一分鐘看懂

- **基準**：團隊 BF16 fast path，6.57 ms/frame（1 frame = 80 ms 音訊）。
- **預設推薦（不犧牲品質）**：量化（CP W4 QAD + heads W8 + Talker W8）＋ kopt kernels → **2.38 ms/frame（2.77×）**，96 句 × 3 seed 的 WER／CER／SIM 與同 seed BF16 無可偵測差異。
- **首包延遲**：streaming Code2Wav（`s1x16_fsp`）＋ prefill graph（`fp+g16`）→ TTFA **28.8 → 7.4 ms**（medium，GPU 時間軸）。
- **多請求**：batch ≤ 8 的 kernels + continuous batching engine → Bmax 8 生成飽和 **1581 frames/s（126× realtime）**，B = 1 與 kopt 逐 bit 相同。
- **願意犧牲一點品質換速度**：`KOPT_TTC`（Talker W4）＋ `SPEED_*`（CP tail heads）疊加後 **1.81 ms/frame（相對 kopt ▼23.5%，3.57× BF16）**，96 句 × 3 seed 的自動評分沒有偵測到退化；細節見 §4。
- 所有新功能都**預設關閉**；不設任何開關時，行為與整合前的 `cp-opt` 完全相同（12/14 回歸測試確認，見 [README §6](README.md#6整合回歸測試1214)）。

> **對照與消融（寫報告用）**：HF 原版 → team → 我們各項優化的 5070 Ti 數字在 [15-ablation-5070ti.md](15-ablation-5070ti.md)，bottleneck 轉移與 roofline 圖在 [14-bottleneck-roofline.md](14-bottleneck-roofline.md)。

## 2　環境與第一次跑起來

1. **硬體與環境**：RTX 5070 Ti（sm_120）上開發與量測；RTX 4090（sm_89）可跑，但沒有 PDL（自動 no-op），數字不可直接比。Docker image `qwen3-tts-bench-bench:latest`、HF cache volume `qwen3-tts-bench_hf-cache`（checkpoint `85e237c1…`、Whisper-large-v3-turbo、WavLM-sv）。兩者都由 repo 根目錄的 `docker compose -f docker/compose.benchmark.yaml run --rm --build bench` 建立（`docker/Dockerfile` 的 `benchmark` stage；預設會跑 `verify_env.py --smoke`），各 lab 的 `run.sh` 直接用這個 image 名稱。
2. **QAD 權重不在 git**：放在 repo 上一層的 `quant_lab/results/`（`qad_cp_a_qstore.pt`、`qad_t_c_qstore.pt`），或設 `QAD_QSTORE_DIR`；權重可從 [Google Drive](https://drive.google.com/drive/folders/1dpnexl7-g6VRy8L2n5Jh8SkdYbrGaHxz?usp=sharing) 下載；沒有就跑 `benchmarks/quant_lab/qad_repro.sh`（約 40 分鐘）。
3. **GPU 鎖**：每個 `run.sh`／`run_all.sh` 會先 `mkdir ../.gpu_lock`（repo 上一層），同一張卡一次只跑一個 job，否則計時互相污染。卡住時先看 `../.gpu_lock/owner` 與 `docker ps`。
4. **先跑回歸**（約 40 分鐘，指令在 [reproduce.md](reproduce.md) §0）：kopt_test、state rebuild、PDL graph、各 lab 的 GPU 測試、speed smoke。全部 PASS 再改東西。
5. **量速度一律用 harness**：`benchmarks/repro/run_all.sh --only <configs> --out <新資料夾>`。不要拿不同 session 的絕對數字互比，引用同一個 run 內的比值。

## 3　開關總表

所有開關都是環境變數或明確的 `install()` 呼叫；harness 的 config 寫在 `benchmarks/repro/suite.json` 與 `benchmarks/speed_lab/suite_speed.json`，可直接當範例。

| 功能 | 怎麼開 | 預設 | 效果（實測） | 品質 | 文件 |
|---|---|---|---|---|---|
| 量化（CP W4 QAD + heads W8 + Talker W8） | quant_lab `real.install(tts, cfg, …)`；harness config `cp4qad+h8+T8` | 關 | 6.57 → 3.26 ms/frame | ≈ BF16 | [01](01-quantization.md) |
| fused CP／Talker | `FUSED_CP=1 FUSED_TALKER=1` | 關 | 3.26 → 2.95 | ≈ | [03](03-fused-kopt-kernels.md) |
| **kopt P1–P6** | `kopt_cp.install(tts)` + `KOPT_GEMV=v128 KOPT_NW=8 KOPT_PDL=1 KOPT_SAMPLE=cuda KOPT_STEP0=1 KOPT_TC=1`；config `cp4qad+h8+T8+koptT` | 關 | **2.38 ms/frame** | ≈ BF16 | [03](03-fused-kopt-kernels.md) |
| streaming Code2Wav | `arch_lab` 的 `StreamingRunner(tts, first_chunk=1, chunk=16, lag=2, overlap=True, first_serial=True, priority=True, snake="compile").install()` | 不裝 | TTFA 28.8 → 11.1 ms；生成 ▲4–5% | codes 相同 | [06](06-streaming-code2wav.md) |
| prefill graph＋prompt cache | `fast_prompt.install(tts)`；`prefill_graph.install(tts, mode="graph", bucket=16)` | 不裝 | TTFA 11.0 → 7.4 ms | bit-identical | [07](07-prefill-ttfa.md) |
| batch ≤ 8 | `bserve.install(tts)`、`engine.py`；`BS_W4`／`BS_W8`／`BS_TC_MATS`／`BS_PDL`／`BS_B1`／`BS_SAMPLE` | 不裝 | Bmax 8：1581 frames/s | 與 B = 1 相同 | [09](09-batch-serving.md) |
| Talker W4 + TC GEMV | quant config `cp4qad+h8+T4qad` + `KOPT_TTC=1 KOPT_TTC_MATS=qkv,gu`；config `kopt+T4tc_qg` | 關 | ▼13.8% | ≈（TV ▲） | [08](08-speed-tradeoff.md) |
| CP tail heads | `speed_knobs.install(tts)`（裝在 kopt 之後）+ `SPEED_CP_PASSES=12 SPEED_TAIL=heads`（K12h）或 `=10`（K10h） | 關（不設 = kopt） | K12h ▼8.5%、K10h ▼15.3% | ≈ | [08](08-speed-tradeoff.md) |
| CP prior／zero 截斷、early exit | `SPEED_TAIL=prior|zero`、`SPEED_EXIT_LAYERS`／`SPEED_EXIT_FROM` | 關 | — | **不採用**（TV 大幅變差） | [08](08-speed-tradeoff.md) |
| NF4 LUT GEMV | 未併入 | — | e2e ▲5.3%🔴 | — | [10](10-negative-results.md) |
| **Code2Wav fused kernel + bucket graph**（4090） | `c2w_lab/fast_c2w.install(tts)`（`C2W_MODE=graph`／`eager`）；config `…+c2w`（post_install `fast_c2w:install`） | 不裝 | 整句 decode 3.3–3.5×；koptT RTF ▼5.6–19.0% | SNR 對 fp32 高於 eager BF16 | [11](11-code2wav-kernel.md) |
| fused residual unit（cunit） | `C2W_FUSE_UNIT=96`（預設；`=96,192` 兩種都開、空字串 = 關） | 開（C = 96） | 整句 decode ▼1.9–2.4%（C = 192 會變慢，故不開） | SNR 不變 | [13](13-tail-head-distill-and-nsight.md) §2 |
| CP tail heads 蒸餾 | `SPEED_TAIL_HEADS=results/distill_tail.pt`（相對於 `speed_lab/`）搭配 `SPEED_TAIL=heads`；`SPEED_TAIL_CODE=1` 加 code 條件項；權重由 `speed_lab/distill_tail.py` 產生（約 30 分鐘，不進 git） | 關 | hd 速度同 K12h／K10h；hc 多 0.02–0.035 ms/frame | test12 tail TV：hd ▼3–6%、**hc ▼10–15%** | [13](13-tail-head-distill-and-nsight.md) §1 |
| streaming Code2Wav fused | `StreamingRunner(..., snake="fused_cf")` 或 `ARCH_SNAKE=fused_cf`（`fused` = 不 compile 前段） | `compile` | B1N1 step 1.79 → 0.96 ms；TTFA 6.19 → 5.39 ms（+W8 prefill 5.13） | SNR 高於 eager | [11](11-code2wav-kernel.md) |
| W8 Talker prefill（4090） | `prefill_lab/w8_prefill.install(tts)`（prefill graph 之前）；`PF_VARIANTS=…+w8` | 不裝 | prefill 2.05 → 1.79 ms，TTFA ▼1.8–4.4% | Talker TV +0.0015（選項） | [12](12-w8-prefill-idempotent.md) |

**不要開**：`KOPT_ATTN`（P3，負面）、`SPEED_TAIL=prior|zero`、`SPEED_EXIT_*`、prefill `prefix=True`（不是 bit-identical）、單用 `priority` 不加 `first_serial`。

## 4　推薦配置

| 用途 | 配置 | ms/frame ↓ | TTFA ↓ | 品質 |
|---|---|---:|---:|---|
| **預設（品質不變）** | `cp4qad+h8+T8+koptT` + streaming `s1x16_fsp` + prefill `fp+g16` | 2.38（streaming 下生成約 ▲4–5%） | 約 7.4 ms | 與 BF16 無可偵測差異 |
| 多請求服務 | 上面 + `bserve` engine，Bmax 8 | 3.76 ms/step（8 列） | 低負載 TTFF p50 13 ms（不含 Code2Wav） | 與 B = 1 相同 |
| **偏速度（推薦的速度選項）** | 預設 + Talker W4 QAD（`KOPT_TTC=1 KOPT_TTC_MATS=qkv,gu`）+ tail heads K12（`SPEED_CP_PASSES=12 SPEED_TAIL=heads`）；config `kopt+T4tc_qg+K12h` | 1.805（相對 kopt ▼23.5%🟢） | 同上 | 96 × 3 對 kopt 與 BF16 皆 ≈；Talker TV ▲（0.014 → 0.063） |
| 更快（先補聽測） | `kopt+T4tc_qg+K10h` | 1.666（▼29.4%🟢） | 同上 | 見 [08](08-speed-tradeoff.md) §3 |

## 5　已知限制

- **單一 GPU**：所有數字都在 RTX 5070 Ti（Windows + WDDM + Docker）上量；4090 沒有 PDL。
- **TTFA 是 GPU 時間軸**：`StreamingRunner` 只在整句結束後回傳 wav，沒有逐 chunk 的 callback／queue；不含 tokenizer（含 tokenizer 的 `ttfa_api` 多約 0.4 ms）與 API 層。
- **batch engine 還沒接 Code2Wav**：含 Code2Wav 的服務數字是用實測表的模擬；prefill 仍是每列 eager BF16，會擋住其他列。
- **品質樣本有限**：96 句 × 3 seed，Whisper／WavLM 自動評分；沒有 UTMOS、沒有人耳聽測。BF16 本身也有罕見 runaway（一句 38.7 s），異常率在這個樣本量下分不出差異。
- **sanitizer**：Windows 上全 workload 的 racecheck 會讓 Docker VM OOM、initcheck 會觸發 TDR，所以用 per-kernel windowed 版（每個 kernel 只 instrument 前 30 次 launch）；koptT 與 fusedT 都已 0 errors，見 [04](04-correctness-review.md)。
- ~~**install 不是冪等**（F13）~~ 12/15 已修：`install_fused`／`install_fused_talker`（fused_cp 與 kopt_cp）一律包原始的 `_orig_code_predictor`／`_orig_forward`，重複安裝是取代而不是串接；`review_lab/check_idempotent.py` 檢查（沒修時 FAIL、修後 PASS）。
- **quant_lab 的舊腳本寫死原作者路徑**：`quant_lab/run.sh`、`gpulock.sh`、`qad_*_runs.sh`，請用 `REPO_HOST`、`GPU_LOCK` 覆寫；新的 lab 都用相對路徑。
- **SIM 的 centroid 預設改成 `loto`**：和 12/13 以前的 SIM 數字比較要用 `--sim-centroid loo` 重算（[pitfalls](pitfalls.md)）。
- 換行：`cp_reuse_lab`／`kopt_lab` 的 `.py`／`.cu`、top `README.md`、`quant_lab/README.md` 等約 36 個檔案是 CRLF（另有 3 個混合），改檔請保留 `\r\n`。

## 6　下一步建議（依預期收益排序）

> **12/15 進度（RTX 4090，容器內 `*_ct.sh`）**：#1 ✅ 完成（[11](11-code2wav-kernel.md)：整句 decode 3.3–3.5×、koptT e2e RTF ▼5.6–19.0%、streaming step ▼23–49%）；#2 ✅ 接上（`c2w_lab/serve_audio.py`，40 req/s 帶音訊 1265 → 1513 frames/s，見 [11](11-code2wav-kernel.md) §5）；#3 ✅ 實測（[12](12-w8-prefill-idempotent.md)：TTFA ▼1.8–4.4%，TV 略升 → 選項）；#6 ✅ install 冪等化（F13，[12](12-w8-prefill-idempotent.md) §2）。#1 補充：fused residual unit（C = 96）整句 decode 再 ▼2%，roofline 與 Nsight Systems 分析見 [13](13-tail-head-distill-and-nsight.md)；#4 tail heads 蒸餾 ✅（加 code 條件項後 test12 tail TV ▼10–15%，速度只多約 1%；見 [13](13-tail-head-distill-and-nsight.md) §1；升為推薦前還要補 96 句品質評估）；#5 UTMOS 需要 `torch.hub` 下載第三方 repo，容器內的權限規則不允許，保留。

| # | 方向 | 為什麼 | 預期 | 起點 |
|---:|---|---|---|---|
| 1 | **Code2Wav 本體 kernel** | 非串流的 speech decoder 每句約 47–48 ms（medium），在 koptT 已占 e2e 約 12%（short 21%），是**最大的未優化區塊**；串流時首包也有約 2.2 ms 的固定成本（約 4 µs／graph node） | 融合 SnakeBeta＋conv、減少 graph node，固定成本與每 frame 成本都可降 | `arch_lab/stream_c2w.py`、`c2w_cost_model.py`、`bench_c2w.py` |
| 2 | **batch engine 接 Code2Wav** | engine 目前只輸出 codes；Code2Wav 固定約 2.5 ms 與 B 無關，必須所有列對齊每 K 步一次 | 模擬：Bmax 8 對齊每 4 步 1055 → 1310 frames/s（▲24%） | `batch_lab/c2w_batch.py`（`RowStreamingCode2Wav`）、`engine.py`、`sim_serve.py` |
| 3 | **prefill W8 dequant-GEMM** | prefill graph 後剩 2.35 ms，接近 BF16 cuBLAS 讀一遍權重（約 1.1 ms 下限＋GEMM 效率）；用 M ≤ 128 的 Tensor Core GEMM 直接讀 W8，權重讀取減半 | prefill 約再省 0.5–1 ms【估算】，batch engine 的 prefill 阻塞也一起變小 | `prefill_lab/prefill_graph.py`、`batch_lab/bserve.cu`（`tc8b` 的 nibble split 可沿用） |
| 4 | **Talker W4 與 tail heads 蒸餾，當速度選項** | Talker W4 ▼13.8%、K10h ▼15.3%、兩者疊加 ▼29.4% 已實測，代價是 TV 上升；tail heads 目前直接用 CP 原本的 head 套在第 K 個 hidden，tail TV 0.45–0.53 | 對 BF16 teacher 做 KL 蒸餾（與 QAD 同一套流程，數分鐘），速度不變、tail TV 降低 | `speed_lab/speed_knobs.py`、`quant_lab` 的 QAD 腳本 |
| 5 | 補 UTMOS／聽測 | 目前只有 Whisper／WavLM 自動評分 | 讓速度選項能升為推薦 | `repro/utmos_score.py`（腳本已備，未驗證） |
| 6 | install 冪等化、benchmark JSON 記錄實際路徑 | 避免 F13 類誤用 | 正確性 | `kopt_cp.py`、`fused_cp.py` |

已經證實沒用、不要重做的方向（L2 駐留、persistent megakernel、CP Jacobi／speculative、host sync、NF4、split-K、prior 截斷、early exit）見 [10-negative-results](10-negative-results.md) 與 [08](08-speed-tradeoff.md)。

## 7　檔案地圖

| 路徑 | 內容 |
|---|---|
| `benchmarks/quant_lab/` | 量化（RTN → GPTQ → QAD）、`real.install` shim、品質評分 `eval_score.py` |
| `benchmarks/cp_reuse_lab/` | fused CP／Talker kernels（`FUSED_*`） |
| `benchmarks/kopt_lab/` | kopt P1–P6（`KOPT_*`、`KOPT_TTC`）、`kopt_test.py` |
| `benchmarks/repro/` | 統一 harness：timing／TV／quality，`suite.json` |
| `benchmarks/review_lab/`、`tests/review/` | 正確性審查：state rebuild、PDL graph、sanitizer、poison、CPU 測試 |
| `benchmarks/arch_lab/` | streaming Code2Wav、`StreamingRunner` |
| `benchmarks/prefill_lab/` | prefill graph、prompt cache |
| `benchmarks/batch_lab/` | batch kernels（`bserve.cu`）、engine、Code2Wav batch 分析 |
| `benchmarks/speed_lab/` | `SPEED_*` 旋鈕、`suite_speed.json`、`run_speed.sh` |
| `benchmarks/c2w_lab/` | Code2Wav fused conv kernels、bucket CUDA Graph（`fast_c2w.install`）、`serve_audio.py`（engine + 音訊） |
| `benchmarks/ct_env.sh`、`*/run_ct.sh`、`regression_ct.sh` | 容器內直接執行的腳本（不經 docker），共用 `.gpu_lock` |
| `docs/dev-log/` | 本資料夾：各線紀錄、陷阱、重現、分支 |
| `docs/REVIEW_CP_OPT_CORRECTNESS_zh-TW.md`、`benchmarks/BENCHMARK_METHODOLOGY_REVIEW_zh-TW.md` | 正確性與方法審查完整報告 |
