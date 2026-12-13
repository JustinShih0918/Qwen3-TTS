"""Teacher-forced TV (CP + Talker) vs BF16 reference on the held-out EVAL prompts. usage: python kopt_tv.py <out.json> mode1 mode2 ..."""
import json, os, sys
from qlab import Lab
from kopt_common import install_mode
out, modes = sys.argv[1], sys.argv[2:]
lab = Lab(); lab.build_eval(); tts = lab.tts; res = {}
for m in modes:
    install_mode(tts, m, backend="fast-eager-triton")
    r = lab.evaluate(); res[m] = r
    print(f"{m:40s} CP tv_mean {r['cp']['tv_mean']:.4f} argmax {r['cp']['argmax_agree']:.4f} | Talker tv_mean {r['talker']['tv_mean']:.4f}", flush=True)
json.dump(res, open(out, "w"), indent=1)
