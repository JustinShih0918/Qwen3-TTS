"""Sweep 2: calibrated fake-quant (clip / GPTQ) over bits x group, for CP and Talker, + mixed configs."""
import json, sys, time
import torch
from qlab import Lab, meta

lab = Lab()
print("grams:", sum(lab.collect_grams().values()), "rows", flush=True)
n = lab.build_eval()
rows = []
def run(name, cfg, skip=()):
    t = time.time()
    lab.apply(cfg, skip)
    r = lab.evaluate()
    by = lab.frame_bytes(cfg, skip)
    rows.append(dict(name=name, cfg={k: list(v) for k, v in cfg.items()}, skip=list(skip), **r, bytes_MB=by))
    print(f"{name:46s} T tv={r['talker']['tv_mean']:.4f} ag={r['talker']['argmax_agree']:.3f} | "
          f"CP tv={r['cp']['tv_mean']:.4f} ag={r['cp']['argmax_agree']:.3f} | MB/f={by['total_MB']:.0f} ({time.time()-t:.0f}s)", flush=True)
    json.dump(dict(meta=meta(), eval_frames=n, rows=rows), open("results/sweep2_calibrated.json", "w"), indent=1)

CP = ("c_attn", "c_mlp")
def cfgof(comps, b, g, m): return {c: (b, g, m) for c in comps}

# --- Code predictor stack alone (Talker BF16)
for g in (64,):
    for m in ("rtn", "clip", "gptq", "clip-gptq"):
        run(f"CP W4g{g} {m}", cfgof(CP, 4, g, m))
for g in (32, 128):
    for m in ("rtn", "clip-gptq"):
        run(f"CP W4g{g} {m}", cfgof(CP, 4, g, m))
run("CP W8 rtn", cfgof(CP, 8, -1, "rtn"))
run("CP W8 gptq", cfgof(CP, 8, -1, "gptq"))
run("CP W6g64 clip-gptq", cfgof(CP, 6, 64, "clip-gptq"))
run("CP W4g64 clip-gptq + heads W8 rtn", {**cfgof(CP, 4, 64, "clip-gptq"), "c_head": (8, -1, "rtn")})
run("CP W4g64 clip-gptq + heads W8 gptq", {**cfgof(CP, 4, 64, "clip-gptq"), "c_head": (8, -1, "gptq")})
run("CP heads W4g64 clip-gptq", {"c_head": (4, 64, "clip-gptq")})
run("CP heads W6g64 clip-gptq", {"c_head": (6, 64, "clip-gptq")})

# --- Talker alone
TK = ("t_attn", "t_mlp")
run("Talker W8 rtn (attn+mlp)", cfgof(TK, 8, -1, "rtn"))
run("Talker W8 gptq", cfgof(TK, 8, -1, "gptq"))
for g in (32, 64, 128):
    run(f"Talker W4g{g} rtn", cfgof(TK, 4, g, "rtn"))
    run(f"Talker W4g{g} clip-gptq", cfgof(TK, 4, g, "clip-gptq"))
run("Talker W6g64 clip-gptq", cfgof(TK, 6, 64, "clip-gptq"))
run("Talker attn W8 + mlp W4g64 clip-gptq", {"t_attn": (8, -1, "rtn"), "t_mlp": (4, 64, "clip-gptq")})
run("Talker attn W4g64 + mlp W8", {"t_attn": (4, 64, "clip-gptq"), "t_mlp": (8, -1, "rtn")})
run("Talker head W8 rtn", {"t_head": (8, -1, "rtn")})
