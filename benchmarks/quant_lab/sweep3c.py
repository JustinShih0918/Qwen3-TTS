"""Sweep 3c: GPTAQ asymmetric-term scale alpha (official default 0.25); alpha=0 must equal GPTQ (sanity)."""
import json, time, torch
from qlab import Lab, meta
import gptaq

lab = Lab()
lab.collect_grams()
n = lab.build_eval()
sets = gptaq.forced_calib(lab)
keys = [k for k in lab.targets if k[1].isdigit()]
ref = gptaq.capture(lab, sets, keys)
rows, qstore = [], {}
CP = ("c_attn", "c_mlp"); TK = ("t_attn", "t_mlp")
def go(name, comps, bits, g, m, mode, alpha):
    t = time.time(); gptaq.run(lab, sets, comps, bits, g, m, ref, qstore, mode=mode, alpha=alpha)
    r = lab.evaluate(); secs = time.time() - t
    rows.append(dict(name=name, alpha=alpha, secs=secs, **r))
    print(f"{name:40s} T tv={r['talker']['tv_mean']:.4f} | CP tv={r['cp']['tv_mean']:.4f} ag={r['cp']['argmax_agree']:.3f} ({secs:.0f}s)", flush=True)
    json.dump(dict(meta=meta(), rows=rows), open("results/sweep3c_alpha.json", "w"), indent=1)
go("Talker W4g64 clip-gptaq a=0 (=GPTQ)", TK, 4, 64, "clip-gptaq", "layer", 0.0)
go("Talker W4g64 clip-gptaq a=0.25", TK, 4, 64, "clip-gptaq", "layer", 0.25)
go("CP W4g64 clip-gptaq a=0.25", CP, 4, 64, "clip-gptaq", "proj", 0.25)
go("CP W4g64 clip-gptaq a=0.5", CP, 4, 64, "clip-gptaq", "proj", 0.5)
go("Talker W8 gptaq a=0.25", TK, 8, -1, "gptaq", "layer", 0.25)
torch.save(qstore, "results/qstore_alpha.pt")
