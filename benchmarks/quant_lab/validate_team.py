"""Re-run on the team's unmodified fast path (origin/docker-dev-env @100ee98, extracted without git): TV sanity of the
recommended configs (fake-quant) -- real timings come from real_bench.py run in the same checkout."""
import json, torch
from qlab import Lab, meta
import qwen_tts.core.models.fast_generate as FG
lab = Lab()
assert not hasattr(lab.g.cp_stack, "gemvs"), "expected the unmodified team fast path"
lab.collect_grams(); n = lab.build_eval()
CPW4 = {"c_attn": (4, 64, "clip-gptq"), "c_mlp": (4, 64, "clip-gptq"), "c_head": (8, -1, "rtn")}
T8 = {"t_attn": (8, -1, "gptq"), "t_mlp": (8, -1, "gptq"), "t_head": (8, -1, "rtn")}
T4 = {"t_attn": (4, 64, "clip-gptq"), "t_mlp": (4, 64, "clip-gptq"), "t_head": (8, -1, "rtn")}
rows = []
for name, cfg in (("cp4+h8", CPW4), ("cp4+h8+T8", {**CPW4, **T8}), ("cp4+h8+T4g64", {**CPW4, **T4})):
    lab.apply(cfg); r = lab.evaluate(); rows.append(dict(name=name, **r))
    print(f"{name:16s} T tv={r['talker']['tv_mean']:.4f} CP tv={r['cp']['tv_mean']:.4f}", flush=True)
json.dump(dict(meta=meta(), repo="origin/docker-dev-env@100ee98", rows=rows), open("results/validate_team_tv.json", "w"), indent=1)
