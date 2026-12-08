# Benchmarks & quality evaluation

All scripts accept `QWEN_TTS_MODEL` (model id or local snapshot path) and `QWEN_TTS_MEM_CAP_GB`
(per-process GPU memory cap, default 3; `0` disables it, because the GPU may be shared).
Implementations (`--mode`): `hf` (original) | `fast-eager` | `fast-eager-triton` | `fast-graph` | `fast`.

## 1. Performance (are we faster?)

| script | metric | why |
|---|---|---|
| `bench_e2e.py --mode M [--batch B]` | ms/frame, frames/s, RTF, peak memory | headline latency / throughput; ms/frame is used because sampled outputs differ in length |
| `profile_talker.py --mode M` | GPU-busy %, kernels per frame, host launches per frame, GPU time by kernel family, chrome trace | *why* it is fast or slow (launch-bound vs bandwidth-bound) |
| `perf_summary.py` | bytes streamed per frame, measured DRAM bandwidth, memory-bound lower bound, **roofline efficiency** | how far from the hardware limit we are; tells when to stop optimizing |

## 2. Numerical fidelity (is the fast path computing the same model?)

`check_teacher_forced.py`: every implementation is forced through the *same* token history (the
HF-FA2 greedy output) and per-step logits are compared, so errors cannot compound. Reports
max |Δlogit|, argmax agreement, KL(p_hf ‖ p_impl) on the tempered softmax, and total-variation
distance of the actual top-k sampling distribution (mean and p99). **HF with SDPA attention vs
HF with FlashAttention-2 is the noise floor**: any implementation within that envelope is as
faithful as the original code is to itself.

(`check_correctness.py` does greedy diffing; it is kept only to show that greedy diffing is not a
usable criterion: even HF-FA2 vs HF-SDPA diverges after ~5 frames.)

## 3. Speech quality (does it sound the same?)

`eval_quality.py generate` then `eval_quality.py score`: 24 sentences (12 EN, 12 ZH) × 2 speakers
× 2 seeds = 96 utterances per implementation, default sampling settings.

| metric | model | meaning |
|---|---|---|
| WER (EN) / CER (ZH) | Whisper-large-v3-turbo | intelligibility / content correctness |
| SIM | WavLM-base-plus-sv x-vector, cosine to the HF centroid of the same speaker | timbre preserved |
| sec/char | — | speaking rate; catches truncation or runaway generation |

Reported as mean with 95% bootstrap CI, plus the **paired** difference vs `hf`. `hf-seedB` (HF with a
different seed set) is the run-to-run noise floor: a change is only meaningful if it exceeds what
re-sampling the original model produces.

Not included yet: UTMOS (predicted naturalness MOS) — needs `torch.hub` code from GitHub.

Outputs land in `results/` (`perf_summary.md`, `teacher_forced.json`, `quality/quality_report.*`,
`quality/transcripts.json`, wavs).
