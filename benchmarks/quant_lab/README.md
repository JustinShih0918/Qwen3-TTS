# quant_lab — Qwen3-TTS 0.6B quantization experiments

Independent of the team repo (nothing in `Qwen3-TTS/` is modified). Start with `OPTLOG_quant_zh-TW.md` (decisions, ablation, e2e, profiling, quality) and `RESULTS_zh-TW.md` (sensitivity tables). Final config: `best_config.py`.

| file | role |
|---|---|
| `run.sh` | runs a command in the team's Docker image; `REPO_HOST` selects the mounted repo checkout |
| `gptq_core.py`, `gptaq.py` | symmetric W4/W8 quantizers: RTN, clip, GPTQ, GPTAQ (alpha) |
| `gemv.py`, `cp_gemv.cu`, `cp_load.cuh` | batch-1 packed GEMV (kernel source vendored from the Codex branch, see `VENDORED.sha256`) |
| `real.py` | installs packed weights through an `F.linear` shim (Talker, CP, heads) |
| `qlab.py`, `labbase.py`, `teacher_metrics.py` | teacher-forced sweep harness / helpers |
| `frontier.py`, `sweep5.py`, `sweep6.py` | SINQ, NVFP4 (+Four Over Six), NF4 grid, keep-k massive-channel retention (fake-quant TV) |
| `qad_cp.py`, `qad_talker.py`, `qad_data.py`, `qad_repro.sh` | QAD (KL distillation vs BF16 teacher) for CP and Talker; `QAD_GRID=int4|nf4`; weights are regenerated, not committed |
| `anomalies.py` | per-utterance runaway / garble scan of the quality run |
| `gpulock.sh` | cross-thread GPU lock (mkdir) used when several experiments share one GPU |
| `sweep1..4.py` | sensitivity sweeps (RTN, GPTQ/clip, GPTAQ, FP8 KV) |
| `real_bench.py`, `e2e_lab.py`, `prof_lab.py`, `profile_ncu.py` | timing, e2e, torch.profiler, Nsight Compute |
| `qual_gen.py`, `eval_score.py` | quality WAV generation and scoring (team pipeline) |
| `build_report.py`, `build_optlog.py` | regenerate the markdown tables from `results/` |

Large outputs (WAVs, ncu node CSV, qstore) live under `results/`; do not commit them.
