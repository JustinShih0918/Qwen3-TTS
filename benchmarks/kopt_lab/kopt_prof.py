"""Kineto timeline of one 150-frame run: kernels/frame, kernel-sum, inter-kernel gaps (incl. the per-frame host sync gap).
usage: python kopt_prof.py <out.json> <mode>"""
import json, os, sys, time, torch
from torch.profiler import profile, ProfilerActivity
from torch.autograd import DeviceType
from kopt_common import load, install_mode, gen_args, timed
out, mode = sys.argv[1], sys.argv[2]
tts = load(os.environ["MODEL_DIR"]); install_mode(tts, mode); args = gen_args(tts, 150)
timed(tts, args, 7); wall, c = timed(tts, args, 7)
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    _, c = timed(tts, args, 7)
F = int(c.shape[0])
ks = sorted((e.time_range.start, e.time_range.end, e.name) for e in prof.events() if e.device_type == DeviceType.CUDA)
gaps = [(b[0] - a[1], a[2][:60], b[2][:60]) for a, b in zip(ks, ks[1:]) if b[0] > a[1]]
big = [g for g in gaps if g[0] > 5.0]        # > 5 us: host-side waits (sync on finished.all(), python), not graph node gaps
span = (ks[-1][1] - ks[0][0]) / 1000 / F
busy = sum(e - s for s, e, _ in ks) / 1000 / F
pairs = {}
for g in big: pairs.setdefault(f"{g[1]} -> {g[2]}", []).append(g[0])
agg = {}
for s_, e_, nm in ks:
    a = agg.setdefault(nm[:50], [0.0, 0]); a[0] += e_ - s_; a[1] += 1
kern = {k: dict(us_per_frame=v[0] / F, per_frame=v[1] / F, avg_us=v[0] / v[1]) for k, v in sorted(agg.items(), key=lambda kv: -kv[1][0])}
r = dict(mode=mode, kernels=kern, frames=F, wall_ms_per_frame=wall, span_ms_per_frame=span, kernel_busy_ms_per_frame=busy, kernels_per_frame=len(ks) / F,
         gap_ms_per_frame=sum(g[0] for g in gaps) / 1000 / F, small_gap_ms_per_frame=sum(g[0] for g in gaps if g[0] <= 5.0) / 1000 / F,
         big_gap_ms_per_frame=sum(g[0] for g in big) / 1000 / F, big_gaps_per_frame=len(big) / F,
         big_gap_pairs={k: dict(n=len(v), mean_us=sum(v) / len(v)) for k, v in sorted(pairs.items(), key=lambda kv: -sum(kv[1]))[:8]})
json.dump(r, open(out, "w"), indent=1)
print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("big_gap_pairs", "kernels")}))
for k, v in list(r["kernels"].items())[:14]: print(f"  {v['us_per_frame']:8.1f} us/frame  {v['per_frame']:6.1f} x {v['avg_us']:6.2f} us  {k}")
for k, v in r["big_gap_pairs"].items(): print(f"  {v['n']:5d} x {v['mean_us']:7.1f} us  {k}")
