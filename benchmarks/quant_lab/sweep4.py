"""Sweep 4: Talker KV cache FP8 (E4M3) fake-quant, alone and on top of the recommended weight config."""
import json, time, torch
from qlab import Lab, meta, CALIB
from labbase import gen_codes
import kvq

lab = Lab(); lab.collect_grams(); n = lab.build_eval()
kv = kvq.install()
# static-scale calibration: max |k|,|v| per layer over the calibration prompts (BF16 weights)
kv.mode, kv.record = "static", True
for text, lang, spk in CALIB:
    gen_codes(lab.tts, [text], [lang], [spk], max_new_tokens=90)
kv.record = False
print("static amax (min/max over layers): k", min(v for (p, kd), v in kv.amax.items() if kd == "k"), max(v for (p, kd), v in kv.amax.items() if kd == "k"),
      "v", min(v for (p, kd), v in kv.amax.items() if kd == "v"), max(v for (p, kd), v in kv.amax.items() if kd == "v"), flush=True)
rows = []
REC = {"c_attn": (4, 64, "clip-gptq"), "c_mlp": (4, 64, "clip-gptq"), "c_head": (8, -1, "rtn"),
       "t_attn": (8, -1, "gptq"), "t_mlp": (8, -1, "gptq"), "t_head": (8, -1, "rtn")}
for wname, cfg in (("BF16 weights", {}), ("recommended W (CP4+h8+T8)", REC)):
    lab.apply(cfg)
    for mode in ("none", "dyn", "static"):
        kv.mode = mode
        r = lab.evaluate()
        rows.append(dict(weights=wname, kv=mode, **r))
        print(f"{wname:28s} KV={mode:7s} T tv={r['talker']['tv_mean']:.4f} ag={r['talker']['argmax_agree']:.3f} | CP tv={r['cp']['tv_mean']:.4f}", flush=True)
json.dump(dict(meta=meta(), rows=rows), open("results/sweep4_fp8kv.json", "w"), indent=1)
