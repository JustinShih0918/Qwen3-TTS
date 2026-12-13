"""Sweep 3b: Talker GPTAQ with stronger damping (sweep3 with damping 0.01 produced a broken Talker)."""
import json, time, torch
from qlab import Lab, meta
import gptaq

lab = Lab()
lab.collect_grams()
n = lab.build_eval()
sets = gptaq.forced_calib(lab)
keys = [k for k in lab.targets if k[1].isdigit() and k[0] == "t"]
ref = gptaq.capture(lab, sets, keys)
rows, qstore = [], {}
TK = ("t_attn", "t_mlp")
def rec(name, cfgdesc, secs, **extra):
    r = lab.evaluate()
    rows.append(dict(name=name, cfg={k: list(v) for k, v in cfgdesc.items()}, secs=secs, **extra, **r))
    print(f"{name:44s} T tv={r['talker']['tv_mean']:.4f} ag={r['talker']['argmax_agree']:.3f} | CP tv={r['cp']['tv_mean']:.4f} ({secs:.0f}s)", flush=True)
    json.dump(dict(meta=meta(), rows=rows), open("results/sweep3b_talker_gptaq.json", "w"), indent=1)
for damp in (0.1, 0.5):
    for bits, g, m in ((8, -1, "gptaq"), (4, 64, "clip-gptaq")):
        t = time.time(); gptaq.run(lab, sets, TK, bits, g, m, ref, qstore, mode="layer", damping=damp)
        rec(f"Talker W{bits}{'' if g<0 else f'g{g}'} {m} damp{damp}", {c: (bits, g, m) for c in TK}, time.time() - t, damping=damp)
