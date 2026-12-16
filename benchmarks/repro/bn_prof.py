"""Bottleneck-shift profiling target (one fresh process per config).
  --kind kineto : torch.profiler (CUDA) over one fixed-length generate(); dumps kernel events of a steady-state slice
                  (start/dur/name/grid/block) + whole-run aggregates -> <out>.json     (offline analysis: bn_analyze.py)
  --kind ncu    : run under `ncu` (see run_bn.sh); profiler range = FRAMES decode frames.
--mode hf  = original HuggingFace generate() loop (eager, no fast generator); otherwise the config's own install (suite_ablation.json).
Frames are forced with FrameControl for fast paths; for hf the run ends at max_new_tokens (EOS not blocked, medium text is > frames)."""
import argparse, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness_common as H  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--suite", required=True); ap.add_argument("--config", required=True)
ap.add_argument("--qstore", default=None); ap.add_argument("--kind", choices=["kineto", "ncu"], required=True)
ap.add_argument("--frames", type=int, default=120); ap.add_argument("--out", default=None)
ap.add_argument("--hf", action="store_true")
a = ap.parse_args()

import torch
suite = H.load_suite(a.suite)
config = next(c for c in suite["configs"] if c["name"] == a.config)
tts = H.load_model()
qs = torch.load(a.qstore) if a.qstore else {}
if a.hf:
    H.configure(tts, "hf"); fc = None
else:
    H.install_config(tts, config, qs); fc = H.FrameControl()
text, lang, spk = H.DEFAULT_TEXTS["medium"]
ids = H.prompt_ids(tts, text)
F = a.frames

def run(seed=100):
    if fc: fc.force = F
    torch.cuda.synchronize(); t0 = time.perf_counter()
    H.generate(tts, ids, lang, spk, F + 1, seed)
    torch.cuda.synchronize(); return time.perf_counter() - t0

for i in range(4): run(90 + i)
if a.kind == "ncu":
    torch.cuda.profiler.start(); run(); torch.cuda.profiler.stop(); print("ncu range done", a.config, F); sys.exit(0)

from torch.profiler import profile, ProfilerActivity
from torch.autograd import DeviceType
wall = min(run(100 + i) for i in range(3))
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    run(100); torch.cuda.synchronize()
ks = sorted((e.time_range.start, e.time_range.end - e.time_range.start, e.name[:80]) for e in prof.events() if e.device_type == DeviceType.CUDA)
n = len(ks)
agg = {}
for s, d, nm in ks:
    x = agg.setdefault(nm, [0.0, 0]); x[0] += d; x[1] += 1
gaps = [b[0] - (a_[0] + a_[1]) for a_, b in zip(ks, ks[1:])]
span = (ks[-1][0] + ks[-1][1] - ks[0][0]) / 1000
mid = ks[n // 3: n // 3 + 4000]
out = dict(config=a.config, hf=a.hf, frames=F, wall_ms=wall * 1000, wall_ms_per_frame=wall * 1000 / F, n_kernels=n, kernels_per_frame=n / F,
           kernel_busy_ms=sum(d for _, d, _ in ks) / 1000, span_ms=span,
           gap_pos_ms=sum(g for g in gaps if g > 0) / 1000, gap_gt5us_ms=sum(g for g in gaps if g > 5) / 1000, n_gap_gt5us=sum(1 for g in gaps if g > 5),
           agg={k: dict(us=v[0], n=v[1]) for k, v in sorted(agg.items(), key=lambda kv: -kv[1][0])},
           mid=[dict(s=round(s - mid[0][0], 2), d=round(d, 2), n=nm) for s, d, nm in mid])
json.dump(out, open(a.out, "w"))
print(f"[{a.config}{' hf' if a.hf else ''}] wall {out['wall_ms_per_frame']:.3f} ms/frame  busy {out['kernel_busy_ms']/F:.3f}  span {span/F:.3f}  kernels/frame {n/F:.0f}", flush=True)
