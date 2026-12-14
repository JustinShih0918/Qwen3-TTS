# 如何重現

> [← 回到總覽](README.md) · 指標與 benchmark 定義見 [00-metrics.md](00-metrics.md) · 開關總表與推薦配置見 [HANDOFF.md](HANDOFF.md)。

**在 dev／bench 容器內直接跑（12/15 新增，不需要 docker CLI）**：每個 `run.sh`／`run_all.sh`／`run_speed.sh`／`repro/run_all.sh` 都有同名的 `*_ct.sh` 版本（例如 `kopt_lab/run_ct.sh`、`repro/run_all_ct.sh`、`speed_lab/run_speed_ct.sh`），參數相同、環境變數與 `PYTHONPATH` 相同、取同一個 `.gpu_lock`；共用設定在 `benchmarks/ct_env.sh`（`MODEL_DIR` 預設取 HF cache、QAD 權重從 `../quant_lab/results` symlink 進 `benchmarks/quant_lab/results/`）。下面第 0 步整組可用 `./benchmarks/regression_ct.sh [cpu|gpu|all]` 一次跑完，log 在 `benchmarks/regression_logs/<時間>/`（RTX 4090 12/15 全部 PASS）。

**前提**：Docker（GPU）、image `qwen3-tts-bench-bench:latest`、HF cache volume `qwen3-tts-bench_hf-cache`（`docker compose -f docker/compose.benchmark.yaml run --rm --build bench` 建立）（含 checkpoint `85e237c1…`、Whisper-large-v3-turbo、WavLM-sv）。QAD 權重不在 git，預設從 repo 上一層的 `quant_lab/results` 掛載（`QAD_QSTORE_DIR` 可覆寫），沒有就跑 `benchmarks/quant_lab/qad_repro.sh`（約 40 分鐘）。所有 `run.sh`／`run_all.sh` 都會先取 repo 上一層的 `.gpu_lock`（`mkdir` 原子鎖，`GPU_LOCK` 可覆寫），一次只跑一個 GPU job。

```bash
# 0. 整合回歸（12/14 用的同一組指令；約 40 分鐘，不含品質）
(cd benchmarks/kopt_lab   && ./run.sh python kopt_test.py all)                        # CP 14/14、Talker 60/60 exact
(cd benchmarks/review_lab && ./run.sh python check_state_rebuild.py)                  # F1：6/6 PASS
(cd benchmarks/review_lab && ./run.sh python check_pdl_graph.py 200)                  # PDL on/off 在 graph 下 bit-identical
(cd benchmarks/arch_lab   && ./run.sh python -m pytest -q tests/)                     # streaming Code2Wav／runner
(cd benchmarks/batch_lab  && ./run.sh python test_bserve_gpu.py all results/x.json)   # batch kernels、B 不變性、graph = eager
(cd benchmarks/batch_lab  && ./run.sh python diag_vs_kopt.py results/y.json)          # bs W8=kv 與 kopt 600/600
(cd benchmarks/prefill_lab && ./run.sh python -m pytest -q -s test_prefill_gpu.py)    # prefill graph bit-identical
./benchmarks/speed_lab/run_speed.sh test                                              # 每個 speed config 的 smoke

# 1. 統一 harness：ms/frame（fixed 50/200 frames，每 round 新 process）、e2e、TV、品質
benchmarks/repro/run_all.sh --only cp4qad+h8+T8,cp4qad+h8+T8+koptT --rounds 3 --out benchmarks/repro/results/run_new
benchmarks/repro/run_all.sh tv --only cp4qad+h8+T8+koptT --out benchmarks/repro/results/run_new
benchmarks/repro/run_all.sh quality --only cp4qad+h8+T8+koptT --out benchmarks/repro/results/run_q   # bf16 自動當參考
# 每次新 run 用新的 --out（同一個 --out 會跳過已完成的 block）

# 2. 速度旋鈕（speed_lab；suite = benchmarks/speed_lab/suite_speed.json）
./benchmarks/speed_lab/run_speed.sh timing [--only kopt,kopt+K12h]   # 3 rounds
./benchmarks/speed_lab/run_speed.sh tv                               # 逐 codebook teacher-forced TV
./benchmarks/speed_lab/run_speed.sh codec                            # decoder-only codebook 截斷上界
./benchmarks/speed_lab/run_speed.sh quality kopt,kopt+T4tc_qg,kopt+K12h,kopt+K10h,kopt+T4tc_qg+K12h   # 96 句 × 3 seed

# 3. streaming／TTFA（arch_lab）與 prefill（prefill_lab）
KOPT='koptT:KOPT_GEMV=v128;KOPT_NW=8;KOPT_PDL=1;KOPT_SAMPLE=cuda;KOPT_STEP0=1;KOPT_TC=1'
(cd benchmarks/arch_lab && ARCH_SNAKE=compile ARCH_VARIANTS=ref,s1x16_fsp ./run.sh python bench_stream_e2e.py results/s.json "$KOPT")
(cd benchmarks/prefill_lab && ./run_all.sh)            # 正確性 → micro → e2e TTFA（約 20–30 分鐘）

# 4. batch ≤ 8（batch_lab；約 1–1.5 小時；步驟 1／2 失敗即停）
(cd benchmarks/batch_lab && ./run_all.sh)

# 5. 正確性審查全套（含 sanitizer；Windows 上 racecheck／initcheck 請用 windowed 版）
(cd benchmarks/review_lab && ./run_all.sh)

# 6. 量化（quant_lab；最早的 lab，run.sh 寫死原作者路徑，請用 REPO_HOST 覆寫）
(cd benchmarks/quant_lab && ./run.sh python real_bench.py bf16 cp4qad+h8+T8)
```

CPU 測試（不需要 GPU；12/14 在 bench image 內、不加 `--gpus` 實測）：

| 測試 | 指令（repo 根目錄） | 結果 |
|---|---|---|
| speed_lab | `python -m pytest -q benchmarks/speed_lab/tests` | 33 passed |
| batch_lab | `python -m pytest -q benchmarks/batch_lab/tests` | 31 passed（約 2 分鐘） |
| prefill_lab | `python -m pytest -q benchmarks/prefill_lab/tests` | 19 passed |
| repro | `python -m pytest -q benchmarks/repro/tests` | 9 passed |
| arch_lab | `cd benchmarks/arch_lab && python -m pytest -q tests`（要在 lab 目錄內跑，否則找不到 `stream_c2w`） | 126 passed、1 skipped |
| tests/review | `python -m pytest -q tests/review` | 53 passed、**4 failed**：`test_sample_topk_*` 在 bench image 的 Triton 3.4 interpreter 下把 Philox 的 −1 轉 uint32 時 OverflowError，【推論】是測試環境問題（numpy 2.5 對 uint32 溢位改為報錯），不是 kernel 問題；GPU 上 sampler 已逐 token 對過，speed smoke 與品質 run 也正常；要全過請照 `tests/review/README.md` 用 PyPI 的 torch／triton 建 venv |
