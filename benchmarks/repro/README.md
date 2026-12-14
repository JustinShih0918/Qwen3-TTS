# repro：可重現的統一 benchmark harness

> 圖例：**↓** 越低越好、**↑** 越高越好；▼/▲ 為相對基準的變化；🟢/🔴 只在 95% CI 不含 0 且 |Δ| ≥ 1% 時標示，否則標 **≈**。

一條指令就能重跑 `suite.json` 裡的所有配置（BF16、量化、QAD、fused、kopt 等），並輸出帶 ↑／↓ 與信賴區間的表格。為什麼要這樣設計，見 [`../BENCHMARK_METHODOLOGY_REVIEW_zh-TW.md`](../BENCHMARK_METHODOLOGY_REVIEW_zh-TW.md)。

## 1　快速開始（本機，Git Bash／Linux）

```bash
benchmarks/repro/run_all.sh                                   # prepare + timing（含 e2e）+ summarize
benchmarks/repro/run_all.sh --only cp4+h8+T8 --rounds 1      # 試跑（自動加上 baseline）
benchmarks/repro/run_all.sh tv      --out benchmarks/repro/results/run_X   # teacher-forced TV（真實 kernel、CI）
benchmarks/repro/run_all.sh quality --out benchmarks/repro/results/run_X   # 品質（自產 BF16 參考；估計 30–60 分鐘）
benchmarks/repro/run_all.sh summarize --out benchmarks/repro/results/run_X # 只重做表格
```

- 需要：Docker（GPU）、image `qwen3-tts-bench-bench:latest`、HF cache volume `qwen3-tts-bench_hf-cache`（含 checkpoint `85e237c…`，品質評分另需 Whisper-large-v3-turbo 與 WavLM-base-plus-sv）。
- `run_all.sh` 會取得共用 GPU 鎖（預設在 repo 上一層的 `.gpu_lock`，可用 `GPU_LOCK` 覆寫），把整個 repo 掛到容器的 `/home/dev/Qwen3-TTS`，被測程式就是這個 checkout（`qwen_tts/` 自 `100ee98` 起未改動）。
- QAD 權重不在 git：預設從 `../quant_lab/results`（相對 repo 上一層，也就是 `D:/Projects/PP/final/quant_lab/results`）掛載，可用 `QAD_QSTORE_DIR` 覆寫；沒有就跑 `quant_lab/qad_repro.sh`。
- `--out`、`--suite` 的相對路徑一律相對於 **repo root** 解析（與上面的範例一致），與從哪個目錄執行無關。
- 輸出：`results/run_*/`，包含 `blocks/r{round}_{config}.json`（原始 trials、telemetry、環境）、`summary.md`、`summary.json`、`run_meta.json`、`timing.log`、`tv/`、`quality/`。

## 2　步驟與方法

| 步驟 | 腳本 | 做什麼 |
|---|---|---|
| prepare | `prepare.py` | 以 `qlab.CALIB` 收集 Gram，對每個量化配置算一次整數 codes 並存到 `cache/qstore_<hash>.pt`；QAD 取自 qfiles。`cache/index.json` 記錄 sha256 |
| timing | `run_suite.py` → `block.py` | 每個（round, config）開一個新 process；round 內隨機排序；warmup 3 次；F=50／200 frames 成對交替 × 7 trials（EOS 封鎖並檢查 frame 數）；NVML telemetry；可選 e2e |
| summarize | `summarize.py` | round 為重複單位：每個 round 的中位數 → 平均與 t 區間；與基準同 round 配對算 log ratio → Δ% 與 CI；另列 `report.pairs` 指定的配對比較 |
| tv | `tv_eval.py` | eager + `debug_force`，走真實 kernel；dev6（`qlab.EVAL`，曾用於選 QAD 超參數）與 test12（新的 12 句、4 位 speaker）；greedy 與 sampled 軌跡；以 prompt 為 cluster 做 bootstrap |
| quality | `quality_gen.py` → `../quant_lab/eval_score.py` → `quality_stats.py` →（`utmos_score.py`） | 48 項 × 2 seeds × seed 組 A／B／C；BF16 參考也由 harness 產生；SIM 用 `loto` centroid；同 seed 配對、句子 cluster bootstrap、MDE80、Holm |

失敗隔離與續跑：

- 單一 block 失敗（crash、illegal memory access、超過 `block_timeout_s`）時，會記錄在 `blocks/r{round}_{config}.failed.json`（exit code 與最後 40 行 log），其他配置照常繼續。該配置失敗達 `quarantine_after_failures` 次（預設 1）後，之後的 round 直接跳過並標為 `skipped`。`summary.md` 會另列「失敗或隔離的 block」。基準配置失敗則整體停止，因為沒有基準就無法比較。`--fail-fast` 會在第一個失敗時停止。
- 用同一個 `--out` 重跑時，已有結果的 block 會略過，所以修好 kernel 後可以只補跑：`run_all.sh timing --out <run> --only <config>`。

指標定義：

- **marginal ms/frame ↓** = (t(200) − t(50)) ÷ 150：穩態 decode 速度，扣掉 prefill 與每次呼叫的固定成本。**主要指標。**
- **amortized ms/frame ↓** = t(200) ÷ 200：與舊 `real_bench.py` 的定義相同（但舊數字的 frame 數不固定）。
- **固定開銷 ms ↓** = t(50) − 50 × marginal：prompt embedding、prefill、每次呼叫的 host 開銷。
- wall time = `perf_counter` 前後都 `torch.cuda.synchronize()`，包含 host 端成本（每 frame 一次的 `finished.all().item()` 是實作的一部分）。

## 3　新增配置（fused、PDL、kopt 等）

在 `suite.json` 的 `configs` 加一筆：

```json
{"name": "cp4qad+h8+T8+koptT", "lab": "cp4qad+h8+T8",
 "env": {"KOPT_GEMV": "v128", "KOPT_NW": "8", "KOPT_PDL": "1", "KOPT_SAMPLE": "cuda", "KOPT_STEP0": "1", "KOPT_TC": "1"},
 "post_install": ["kopt_cp:install"]}
```

| 欄位 | 意義 |
|---|---|
| `lab` 或 `cfg` | quant_lab 量化 spec（`quant_lab/configs.py` 的名稱，或直接寫 `{component: [bits, group, method]}`），可加 `cp_prefill_gemv`、`qfiles`、`skip` |
| `mode` | `fast`（預設，CUDA Graph + Triton）／`fast-graph`／`fast-eager-triton`／`fast-eager` |
| `env` | 只給這個 block 的環境變數；外部的 `FUSED_*`、`KOPT_*` 會先清掉 |
| `post_install` | `"module:function"`，在 `configure` 與量化 install 之後呼叫 `function(tts)` |
| `repo` | `repos` 的 key；要量另一份程式時，在 `repos` 加路徑並在 `run_all.sh` 掛載 |
| `enabled` | `false` 時預設不跑，用 `--only` 指名才跑 |

hook 的合約：同一個 process 只會安裝一個 config；hook 可以替換 `fast_generator` 的方法，但不要替換 `FastTalkerGenerator.generate`（`FrameControl` 包在它外面）；TV 步驟會用 `fast-eager-triton` 模式呼叫同一組 hook。

## 4　預設 suite

| 配置 | 用途 |
|---|---|
| `bf16` | 基準：團隊 fast path（CUDA Graph + Triton），BF16 權重走 cuBLAS |
| `bf16+gemv16` | 歸因 ablation：BF16 權重走與 W4／W8 GEMV 同結構的 custom kernel（`gemv16.cu`），含 CP prefill GEMV |
| `cp4+h8`、`cp4+h8+T8`、`cp4qad+h8+T8`、`cp4+h8+T4g64`、`cp4qad+h8+T4qad` | 量化系列（QAD 需要 qstore） |
| `cp4qad+h8+T8+fused`、`+fusedT` | `cp_reuse_lab` fused CP／CP + Talker |
| `cp4qad+h8+T8+koptT` | `kopt_lab` P1–P6 全開（不含負面結果 `KOPT_ATTN`、`KOPT_CH`） |

預設 5 rounds × 7 trials，10 個配置；每個 block 約 1–1.5 分鐘（含載入與 e2e），全量約 60–90 分鐘【推論，未實測】。

## 5　不需要 GPU 的工具

```bash
python benchmarks/repro/tests/test_harness_cpu.py              # 自測（設定 NVRTC_LIB 可測 kernel 編譯）
python benchmarks/repro/reanalyze_timing.py                    # 既有 real_bench*.json 的 frame 數與噪音
python benchmarks/repro/quality_stats.py benchmarks/quant_lab/results/quality_a   # 品質重析（同 seed 配對）
python benchmarks/repro/leakage_check.py                       # 各資料集之間的重複檢查
```

重析結果存放在 [`reanalysis/`](reanalysis/)。

## 6　限制

- 已在本機 GPU 上執行過：`prepare`、`timing`（含 e2e）、`tv`，以及 fused／kopt hook。`bf16+gemv16` 只跑過 TV，計時尚未跑。尚未執行過：`quality`（`quality_gen.py` 與其後的評分）、`utmos_score.py`。
- `utmos_score.py` 依賴 torch.hub（`tarepan/SpeechMOS`），雲端不允許執行下載的程式碼，所以尚未驗證。
- 不支援 `mode: hf` 的計時（HF 路徑不經過 `FastTalkerGenerator`，`FrameControl` 無法固定長度）。
- 鎖頻需要 admin 權限，harness 只記錄 clock，不會鎖頻。
