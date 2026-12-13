"""Teacher-forced TV of unfused vs fused CP decode (same RTN W4g64 config), reference = BF16 logs on held-out EVAL prompts."""
import json, os, torch
import real, configs as C
from qlab import Lab
from labbase import configure
import fused_cp
spec = C.CONFIGS["cp4+h8+T8"]; cfg = {k: (b, g, "rtn") for k, (b, g, m) in spec["cfg"].items()}
lab = Lab(); lab.build_eval(); tts = lab.tts; out = {}
for mode in ["unfused", "fused", "fusedT", "unfused2"]:
    real.uninstall(); configure(tts, "fast-eager-triton")
    real.install(tts, cfg, {}, cp_prefill_gemv=True)
    if mode in ("fused", "fusedT"): fused_cp.install_fused(tts)
    if mode == "fusedT": fused_cp.install_fused_talker(tts)
    r = lab.evaluate(); out[mode] = r
    print(mode, "CP tv_mean %.4f argmax %.4f | Talker tv_mean %.4f" % (r["cp"]["tv_mean"], r["cp"]["argmax_agree"], r["talker"]["tv_mean"]), flush=True)
json.dump(out, open("results/eval_fusedT.json", "w"), indent=1)
