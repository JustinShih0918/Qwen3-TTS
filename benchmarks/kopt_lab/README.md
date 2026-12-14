# kopt_lab：CP + Talker decode kernel 優化（P0–P6）

接續 `../cp_reuse_lab`（fused CP + Talker）。所有新路徑都由 `KOPT_*` 環境變數開關，**預設全部關閉**，不設定時行為與 fused 版本相同。

## 結果（RTX 5070 Ti，B=1，CUDA Graph，cp4+h8+T8 RTN，150 frames × 7 trials × 3 輪交錯）

| 版本 | ms/frame ↓ | vs base |
|---|---|---|
| base | 3.272 | — |
| fusedT（`FUSED_CP=1 FUSED_TALKER=1`） | 2.959 | ▼9.6% |
| **kopt（P1–P6 全開）** | **2.350** | **▼28.2%** |

逐步（同一輪內比較，噪音約 ±2%）：

| 步驟 | 開關 | 效果 | 正確性 |
|---|---|---|---|
| P1 128-bit interleaved GEMV | `KOPT_GEMV=v128 KOPT_NW=8` | 單獨約 0% | bit-exact |
| P2 PDL（權重在 wait 前載入） | `KOPT_PDL=1`（cc ≥ 9 才生效） | ▼7.5% | bit-exact |
| P3 attention 改寫 | `KOPT_ATTN=2/cp/talker`、`KOPT_CH` | ▲1–3%（**負面結果，勿開**） | — |
| P4 CUDA sampler | `KOPT_SAMPLE=cuda` | ▼2.0% | 與 Triton 逐 token 相同（20000/20000） |
| P5 step 0 兩 token 融合 | `KOPT_STEP0=1`（需 v128） | ▼4.5% | TV 0.4177（fused 0.4175） |
| P6 Tensor Core W4 GEMV（mma.sync m16n8k16） | `KOPT_TC=1`，`KOPT_TC_MATS` 預設 `qkv,gu,down` | ▼5.6% | TV 0.4176；微基準 ▼15%/GEMV |

- 品質（96 句，seed set C，`results/quality_kopt/quality_report.txt`）：WER／CER／SIM／duration 相對 hf 的 paired CI 都與 fusedT 重疊，zh CER −0.42。
- compute-sanitizer memcheck／racecheck／synccheck（PDL 關閉）：0 errors（`results/sanitizer_*.log`）。
- 所有 kernel 設定以 NVRTC 編譯 sm_89（4090）與 sm_120 皆通過（`compile_check.py`，43 種）。sm_89 無 PDL，未在 4090 實測。
- Profile（`results/prof_final.json`）：每 frame 586 個 kernel。kineto 顯示約 0.47 ms 的大 gap，但 arch_lab 線實測這是 profiler 本身造成的假象，不開 profiler 時真實 host gap 約 20 µs／frame。

## 使用

```bash
./run.sh python kopt_test.py all          # 正確性（CP、STEP0、Talker）
./run.sh python kopt_bench.py results/x.json base fusedT 'koptT:KOPT_GEMV=v128;KOPT_NW=8;KOPT_PDL=1;KOPT_SAMPLE=cuda;KOPT_STEP0=1;KOPT_TC=1'
./run.sh python kopt_tv.py results/tv.json 'koptT:...'   # teacher-forced TV（eager）
./final_checks.sh                         # sanitizer + 最終 A/B + profile
./final_quality.sh                        # 96 句品質
```

程式內使用：`kopt_cp.install(tts)`（在 `enable_fast_generate` 與量化 install 之後），讀取上述環境變數。模式名稱必須以 base／fused／fusedT／kopt／koptT 開頭（`kopt_common.parse_mode`）。

`run.sh` 需要 `../../../quant_lab`（可用 `QUANT_LAB_HOST` 覆寫）與 docker image `qwen3-tts-bench-bench:latest`，並使用 repo 上一層的 `.gpu_lock`。

## 檔案

- `kopt_cp.cu`／`kopt_cp.py`：kernels 與 host 安裝（fused_cp 的延伸）。
- `kopt_test.py`、`kopt_sample_test.py`、`kopt_tv.py`、`kopt_bench.py`、`kopt_prof.py`、`compile_check.py`、`kopt_run.py`（在 quant_lab 腳本中套用 kopt）。
- `spike/`：GEMV chain 可行性 spike（`chain.cu`）與 Tensor Core 微基準（`tc.cu`、`tc_run1.txt`）。

## 未做／後續

- P7（attention + o-proj split-K）未做：P3 顯示 attention 不是瓶頸。
- 完整 persistent megakernel：spike 顯示比 PDL chain 慢，不做。
- Tensor Core 在 1024×2048（o-proj）較慢，故不用；W8 head 也尚未改 TC。
- 不建議投資「把 EOS 判斷移到 device」：真實 host gap 只有約 20 µs／frame（見上）。
