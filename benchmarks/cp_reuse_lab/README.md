# cp_reuse_lab：CP + Talker fused decode kernels

這個 lab 把 Code Predictor（CP）與 Talker 的 decode 小 kernel 合併成較少的 CUDA kernel（NVRTC 編譯），目標是降低 B=1 CUDA Graph decode 的 kernel 數與 launch 間隙。CP 的瓶頸是 latency（每 frame 上千個小 kernel），不是 DRAM 頻寬，細節見 [BOTTLENECK_ROOFLINE_zh-TW.md](BOTTLENECK_ROOFLINE_zh-TW.md)。

**所有 fused 路徑預設關閉**：不設 `FUSED_CP` / `FUSED_TALKER` / `ALIAS_FUSED*` 時，行為與 quant_lab 完全相同。

## 結果（RTX 5070 Ti，cp4+h8+T8，batch 1，CUDA Graph）

| 路徑 | ms/frame（3 次中位數） | 相對 base |
|---|---|---|
| base（quant_lab cp4+h8+T8） | 3.292 | — |
| `FUSED_CP=1` | 2.972 | ▼9.7%🟢 |
| `FUSED_CP=1 FUSED_TALKER=1` | 2.935 | ▼10.8%🟢 |

- 品質（96 句，seed set C，[results/quality_fused/quality_report.txt](results/quality_fused/quality_report.txt)）：fused 與 fusedT 相對 hf 的 WER／CER／SIM 差異 95% CI 皆含 0，無可偵測退化。
- 正確性：per-call cosine、teacher-forced TV（[results/eval_fusedT.json](results/eval_fusedT.json)），CP 範圍 memcheck／racecheck／synccheck 0 errors。
- 原始數據：[results/fused_bench_T.json](results/fused_bench_T.json)、[results/e2e_fused1.json](results/e2e_fused1.json)。

## 開關

| 變數 | 作用 |
|---|---|
| `FUSED_CP=1` | 每次 `real.install()` 之後安裝 fused CP decode（step ≥ 1 用 `cp_gemv_p` + `cp_attn`） |
| `FUSED_TALKER=1` | 搭配 `FUSED_CP=1`，再安裝 fused Talker（`attn_split` split-KV attention + `k_add_rmsnorm`） |
| `ALIAS_FUSED=a,b` | 另外註冊 `a+fused`、`b+fused` config，方便同一次執行做 A/B |
| `ALIAS_FUSEDT=a,b` | 另外註冊 `a+fusedT`（CP + Talker 皆 fused） |

## 怎麼跑

所有指令經 `run.sh`：使用團隊的 bench image（`qwen3-tts-bench-bench:latest`），掛載 repo 根目錄、`../quant_lab`（唯讀）與本 lab，並自動取得共用 GPU lock（預設在 repo 上一層的 `.gpu_lock`，可用 `GPU_LOCK` 覆寫）。

```bash
cd benchmarks/cp_reuse_lab
./run.sh python test_fused.py                 # CP 每 step logits cosine（fused vs unfused）
./run.sh python test_fused_talker.py          # Talker per-call 比對
./run.sh python fused_bench.py                # ms/frame A/B（base / fused / fusedT 交錯）
./run.sh bash -lc "FUSED_CP=1 FUSED_TALKER=1 python fused_run.py e2e_lab.py cp4+h8+T8"   # e2e
bash final_runs.sh && bash final_T.sh         # 收尾批次：e2e、ncu、96 句品質
```

`fused_run.py <quant_lab script> [args...]` 會先掛上開關，再執行 `../quant_lab` 裡的腳本，因此 quant_lab 的 e2e、profile、品質工具都能直接用在 fused 路徑。

## 檔案導覽

- `fused_cp.cu` / `fused_cp.py`：fused kernels（`cp_gemv_p`、`cp_attn`、`attn_split`、`k_add_rmsnorm`、`k_silu_mul`、`k_qk_norm_rope`）與安裝函式 `install_fused`、`install_fused_talker`。
- `fused_run.py`：開關入口。
- 測試：`test_fused.py`、`test_fused2.py`、`test_fused_talker.py`、`test_attn_split.py`、`stress_fused.py`、`eval_fused.py`。
- 量測：`fused_bench.py`、`bench_triton_vs_cuda.py`、`micro_chain.py`、`cp_only_real.py`、`prof_*.py`、`roof_*.py`、`ncu_real.py`、`run_4090.sh`（在其他 GPU 量 L2／DRAM）。
- 報告：[REPORT_zh-TW.md](REPORT_zh-TW.md)（CP 權重重讀調查）、[KERNEL_FUSION_zh-TW.md](KERNEL_FUSION_zh-TW.md)、[BOTTLENECK_ROOFLINE_zh-TW.md](BOTTLENECK_ROOFLINE_zh-TW.md)、[HANDOFF_zh-TW.md](HANDOFF_zh-TW.md)（已知問題與限制）。CP profiling 報告見 [../quant_lab/docs/CP_BOTTLENECK_PROFILING_zh-TW.md](../quant_lab/docs/CP_BOTTLENECK_PROFILING_zh-TW.md)。
- `results/`：只收小型結果（json／log／小 csv）；大型 ncu／nsys 原始檔與 96 句音檔沒有進版控。

## 限制

僅支援 B=1；Talker 權重非全 packed 時不安裝 fused Talker；KV 超過容量或 B>1／S>1 時自動回到原路徑。尚未在 sm_89（RTX 4090）實機跑過，只確認設計上可編譯。完整清單見 [HANDOFF_zh-TW.md](HANDOFF_zh-TW.md)。
