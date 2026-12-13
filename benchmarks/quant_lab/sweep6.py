"""Sweep 6: massive-input-channel retention (keep-k BF16 channels) and NF4 grid vs INT4 clip-GPTQ; CP and Talker."""
import json, time
from qlab import Lab, meta
lab = Lab(); lab.collect_grams(); n = lab.build_eval(); rows = []
def run(name, cfg):
    t = time.time(); lab.apply(cfg); r = lab.evaluate(); by = lab.frame_bytes(cfg)
    rows.append(dict(name=name, cfg={k: list(v) for k, v in cfg.items()}, **r, bytes_MB=by))
    print(f"{name:40s} T tv={r['talker']['tv_mean']:.4f} | CP tv={r['cp']['tv_mean']:.4f} ag={r['cp']['argmax_agree']:.3f} | MB/f={by['total_MB']:.0f} ({time.time()-t:.0f}s)", flush=True)
    json.dump(dict(meta=meta(), eval_frames=n, rows=rows), open("results/sweep6_keep_nf4.json", "w"), indent=1)
M = ["clip-gptq", "keep4-clip-gptq", "keep8-clip-gptq", "keep16-clip-gptq", "keep8-clip", "nf4", "nf4-clip", "nf4-gptq", "keep8-nf4-gptq"]
for comps, tag in ((("c_attn", "c_mlp"), "CP"), (("t_attn", "t_mlp"), "Talker")):
    for m in M:
        run(f"{tag} W4g64 {m}", {c: (4, 64, m) for c in comps})
# massive-channel report from the GPU-calibrated Grams (share of total activation energy in the top-k channels)
rep = {}
for k, gm in lab.grams.items():
    d = gm.diagonal(); tot = d.sum()
    rep[k] = dict(top10_share=float(d.topk(10).values.sum() / tot), top1_over_median=float(d.max() / d.median()), top_idx=d.topk(8).indices.tolist())
json.dump(rep, open("results/massive_channels_gpu.json", "w"), indent=1)
print({k: round(v["top10_share"], 3) for k, v in rep.items() if k.endswith(".down") and k[1] in "04"})
