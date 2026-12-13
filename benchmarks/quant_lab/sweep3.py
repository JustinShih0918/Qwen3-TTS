"""Sweep 3: GPTAQ (asymmetric calibration, sequential) vs GPTQ, fake-quant, teacher-forced TV."""
import json, time, torch
from qlab import Lab, meta
import gptaq

lab = Lab()
lab.collect_grams()
n = lab.build_eval()
sets = gptaq.forced_calib(lab)
keys = [k for k in lab.targets if k[1].isdigit()]            # all layer projections (Talker + CP)
t = time.time(); ref = gptaq.capture(lab, sets, keys); print("ref captured", f"{time.time()-t:.0f}s", flush=True)
rows, qstore = [], {}
def rec(name, cfgdesc, secs):
    r = lab.evaluate()
    bytes_ = lab.frame_bytes(cfgdesc)
    rows.append(dict(name=name, cfg={k: list(v) for k, v in cfgdesc.items()}, secs=secs, **r, bytes_MB=bytes_))
    print(f"{name:40s} T tv={r['talker']['tv_mean']:.4f} ag={r['talker']['argmax_agree']:.3f} | CP tv={r['cp']['tv_mean']:.4f} ag={r['cp']['argmax_agree']:.3f} ({secs:.0f}s)", flush=True)
    json.dump(dict(meta=meta(), eval_frames=n, rows=rows), open("results/sweep3_gptaq.json", "w"), indent=1)

CP = ("c_attn", "c_mlp"); TK = ("t_attn", "t_mlp")
for g, m in ((64, "gptaq"), (64, "clip-gptaq"), (32, "clip-gptaq")):
    t = time.time(); gptaq.run(lab, sets, CP, 4, g, m, ref, qstore, mode="proj")
    rec(f"CP W4g{g} {m}", {c: (4, g, m) for c in CP}, time.time() - t)
for g, m in ((64, "clip-gptaq"),):
    t = time.time(); gptaq.run(lab, sets, TK, 4, g, m, ref, qstore, mode="layer")
    rec(f"Talker W4g{g} {m}", {c: (4, g, m) for c in TK}, time.time() - t)
t = time.time(); gptaq.run(lab, sets, TK, 8, -1, "gptaq", ref, qstore, mode="layer")
rec("Talker W8 gptaq", {c: (8, -1, "gptaq") for c in TK}, time.time() - t)
torch.save(qstore, "results/qstore_gptaq.pt")
