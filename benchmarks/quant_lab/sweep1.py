"""Sweep 1: per-component sensitivity with data-free RTN fake-quant (teacher-forced TV vs BF16 fast path)."""
import json, sys, time
import torch
from qlab import Lab, meta

lab = Lab()
n = lab.build_eval()
print("eval frames per prompt:", n, flush=True)
rows = []
def run(name, cfg, skip=()):
    t = time.time()
    lab.apply(cfg, skip)
    r = lab.evaluate()
    by = lab.frame_bytes(cfg, skip)
    row = dict(name=name, cfg={k: list(v) for k, v in cfg.items()}, **r, bytes_MB=by)
    rows.append(row)
    print(f"{name:34s} T tv={r['talker']['tv_mean']:.4f} agree={r['talker']['argmax_agree']:.3f} | "
          f"CP tv={r['cp']['tv_mean']:.4f} agree={r['cp']['argmax_agree']:.3f} | MB/frame={by['total_MB']:.0f} ({time.time()-t:.0f}s)", flush=True)

run("bf16-repeat(noise)", {})
for comp in ("c_attn", "c_mlp", "c_head", "t_attn", "t_mlp", "t_head"):
    for bits, grp in ((8, -1), (4, 64)):
        run(f"{comp} W{bits}{'' if grp<0 else f'g{grp}'} rtn", {comp: (bits, grp, "rtn")})
json.dump(dict(meta=meta(), eval_frames=n, rows=rows), open("results/sweep1_rtn_sensitivity.json", "w"), indent=1)
