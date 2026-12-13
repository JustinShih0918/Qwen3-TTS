# Quantization lab — handoff (2026-12-14)

Branch: `cp-opt` (trunk for Code Predictor / inference optimizations; the quantization work is the `quant:` commits on it, later versions such as the fused CP kernel follow as further commits). Base: `origin/docker-dev-env` @ `100ee98`. This directory is self-contained: it adds no files outside `benchmarks/` and changes no existing file.
Full report (read first): [`../QUANT_OPTLOG_zh-TW.md`](../QUANT_OPTLOG_zh-TW.md). Extra analyses: [`docs/`](docs/).

## Recommended configuration (batch 1, RTX 5070 Ti, CUDA Graph)
CP stack W4 g64 **QAD** (INT4 nibbles + fp32 group scale; same GEMV as clip-GPTQ) + CP 15 heads W8 + CP 2-token prefill via GEMV + Talker W8 (GPTQ) + codec_head W8.
- 6.52 → 3.25 ms/frame (2.01x); RTF(medium) 0.086 → 0.046; DRAM read 3286 → 694 MB/frame (Nsight, graph mode).
- Quality (96 utt x 3 seeds, Whisper + WavLM): no detectable WER/CER/SIM change; rare runaway clips occur in BF16 too (see report 9.4).
- Optional aggressive: + Talker W4 QAD → 3.05 ms/frame (2.13x); 0/288 Chinese garbled clips over 3 seeds (non-QAD W4: 1/288) — sample too small to call it solved.

## What is NOT in this branch
- QAD weights (`*_qstore.pt`, ~1 GB) and WAVs / Nsight node CSVs: regenerate with `qad_repro.sh` (~40 min).
- NF4 / NVFP4 GEMV kernels: NF4+GPTQ and NF4+QAD give the best TV (CP 0.132, Talker 0.057 vs 0.265 / 0.075) but there is no LUT kernel yet → speed unmeasured.
- The CP fused-kernel prototype (kernels/frame 1128 → 820, ~-10% ms/frame) lives in another branch/thread; it is still being validated.

## Next actions (ordered)
1. LUT (NF4) or FP4-decode GEMV for batch 1, then re-run `real_bench.py` with the `qadnf4` stores.
2. More seeds / UTMOS / listening test for Talker W4 QAD before promoting it to the default.
3. Kernel-count work (see report §10–11): CP is bound by ~450 small GEMVs per frame, not by weight re-reads (L2 hints / persisting windows measured: no gain).

## How to run
`./run.sh python <script>` inside the team's benchmark image (see `README.md`); `REPO_HOST` points at a clean `100ee98` checkout for official numbers. GPU shared with other experiments → wrap runs in `./gpulock.sh`.
