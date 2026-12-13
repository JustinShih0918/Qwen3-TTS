"""Static-batch throughput / latency sweep (CUDA Graph, B requests decoded together, fixed length).

usage: python bench_batch.py <out.json> mode1 mode2 ...      (modes: see bcommon.py; default: bf16 q bsk bsk-kv)
env:   BB_B=1,2,4,8   BB_FA=40   BB_FB=160   BB_TRIALS=5   BB_ROUNDS=2   BB_TEXT=medium

Per (mode, B): wall time of a full generate() at FA and FB frames (same prompt for every row, min_new_tokens forces the
length). decode step time = (t(FB) - t(FA)) / (FB - FA)   (slope: removes prefill, which runs per row in BF16, and setup);
fixed = t(FA) - FA * step. Reported:
  step_ms         ms per decode step (= per-request inter-frame latency, lower is better)
  frames_per_s    B * 1000 / step_ms (aggregate generation throughput, higher is better; 12.5 frames = 1 s of audio)
  rtf_per_req     step_ms / 80 (real-time factor of each request, lower is better)
  fixed_ms        prefill + setup per generate() call
Modes are interleaved for BB_ROUNDS rounds; the median over rounds of the per-round medians is reported.
"""
import json
import os
import sys

import torch

import bcommon as BC

out = sys.argv[1]
modes = sys.argv[2:] or ["bf16", "q", "bsk", "bsk-kv:BS_W8=kv"]
Bs = [int(x) for x in os.environ.get("BB_B", "1,2,4,8").split(",")]
FA, FB = int(os.environ.get("BB_FA", 40)), int(os.environ.get("BB_FB", 160))
TR, ROUNDS = int(os.environ.get("BB_TRIALS", 5)), int(os.environ.get("BB_ROUNDS", 2))
TEXT = os.environ.get("BB_TEXT", "medium")

tts = BC.load(os.environ["MODEL_DIR"])
raw = {}
with torch.inference_mode():
    for rnd in range(ROUNDS):
        for m in modes:
            BC.install_mode(tts, m)
            for B in Bs:
                aA, aB = BC.gen_args(tts, FA, B, TEXT), BC.gen_args(tts, FB, B, TEXT)
                torch.cuda.reset_peak_memory_stats()
                BC.timed(tts, aB, 0)                             # state + graph capture for this B
                BC.timed(tts, aA, 0)
                tA, tB = [], []
                for i in range(TR):
                    tA.append(BC.timed(tts, aA, 100 + i)[0]); tB.append(BC.timed(tts, aB, 100 + i)[0])
                a, b = BC.median(tA), BC.median(tB)
                step = (b - a) / (FB - FA) * 1000
                r = dict(step_ms=step, fixed_ms=a * 1000 - FA * step, tA_ms=a * 1000, tB_ms=b * 1000,
                         peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
                raw.setdefault(f"{m}|{B}", []).append(r)
                print(f"round {rnd} {m:24s} B={B}  step {step:.3f} ms  {B * 1000 / step:7.1f} frames/s  fixed {r['fixed_ms']:.1f} ms  "
                      f"peak {r['peak_gib']:.2f} GiB", flush=True)

summary = {}
for key, rs in raw.items():
    m, B = key.split("|"); B = int(B)
    step = BC.median([r["step_ms"] for r in rs])
    summary.setdefault(m, {})[B] = dict(step_ms=round(step, 4), frames_per_s=round(B * 1000 / step, 1), rtf_per_req=round(step / 80, 4),
                                        fixed_ms=round(BC.median([r["fixed_ms"] for r in rs]), 2),
                                        peak_gib=round(max(r["peak_gib"] for r in rs), 2), rounds=[round(r["step_ms"], 4) for r in rs])
print("\n| mode | B | ms/step ↓ | frames/s ↑ | RTF/req ↓ | fixed ms ↓ | peak GiB ↓ |\n|---|---:|---:|---:|---:|---:|---:|")
for m in modes:
    for B in Bs:
        s = summary[m][B]
        print(f"| {m} | {B} | {s['step_ms']:.3f} | {s['frames_per_s']:.0f} | {s['rtf_per_req']:.4f} | {s['fixed_ms']:.1f} | {s['peak_gib']:.2f} |")
json.dump(dict(summary=summary, raw=raw, FA=FA, FB=FB, trials=TR, rounds=ROUNDS, text=TEXT, gpu=torch.cuda.get_device_name(),
               torch=torch.__version__), open(out, "w"), indent=1)
