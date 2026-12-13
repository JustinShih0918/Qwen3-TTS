"""Sweep 5: frontier fake-quant (SINQ, NVFP4, Four-Over-Six) vs clip-GPTQ baselines, CP and Talker (teacher-forced TV vs BF16)."""
import json, time
from qlab import Lab, meta
lab = Lab(); lab.collect_grams(); n = lab.build_eval(); rows = []
def run(name, cfg):
    t = time.time(); lab.apply(cfg); r = lab.evaluate(); by = lab.frame_bytes(cfg)
    rows.append(dict(name=name, cfg={k: list(v) for k, v in cfg.items()}, **r, bytes_MB=by))
    print(f"{name:40s} T tv={r['talker']['tv_mean']:.4f} | CP tv={r['cp']['tv_mean']:.4f} ag={r['cp']['argmax_agree']:.3f} | MB/f={by['total_MB']:.0f} ({time.time()-t:.0f}s)", flush=True)
    json.dump(dict(meta=meta(), eval_frames=n, rows=rows), open("results/sweep5_frontier.json", "w"), indent=1)
M = ["rtn", "clip-gptq", "sinq", "sinq-clip-gptq", "nvfp4", "nvfp4-46", "nvfp4-gptq", "nvfp4-46-gptq"]
for comps, tag in ((("c_attn", "c_mlp"), "CP"), (("t_attn", "t_mlp"), "Talker")):
    for m in M:
        run(f"{tag} W4g64 {m}", {c: (4, 64, m) for c in comps})
