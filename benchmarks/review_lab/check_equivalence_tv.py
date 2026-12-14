"""Direct teacher-forced equivalence: TV(candidate, reference path) instead of TV(candidate, BF16) - TV(reference, BF16).

Why: the fused/kopt reports compare each path to BF16 (CP TV 0.4175 vs 0.4176). That number is dominated by the W4
quantization error, so a kernel bug that moves the logits by, say, TV 0.02 would be invisible in it. Here every path is
compared with the *unfused quantized* path ('base') on the same forced tokens, next to a numerical noise floor:
'base' with the Triton kernels replaced by the torch reference ops (same math, different rounding / reduction order).
A candidate is flagged if its CP or Talker TV mean exceeds 3x the floor (rule of thumb, see report).
usage: python check_equivalence_tv.py [modes...]"""
import sys
import torch
from qlab import Lab
from labbase import run_fast_forced
from teacher_metrics import compare
from common import install_mode, save, ALL_KOPT, ALL_KOPT_NOPDL

cands = sys.argv[1:] or ["fused", "fusedT", f"koptT_nopdl:{ALL_KOPT_NOPDL}", f"koptT:{ALL_KOPT}"]
lab = Lab(); lab.build_eval(); tts = lab.tts


def collect(mode, torch_ref_ops=False):
    install_mode(tts, mode, backend="fast-eager-triton")
    g = tts.model.fast_generator
    if torch_ref_ops:
        g.talker_stack.use_triton = g.cp_stack.use_triton = False
    logs = []
    with torch.inference_mode():
        for inputs, force, _, lengths in lab.cases:
            logs.append((run_fast_forced(tts, inputs, force), lengths))
    return logs


def tv(ref_logs, out_logs):
    acc = {"talker": [], "cp": []}
    for (ra, lengths), (ob, _) in zip(ref_logs, out_logs):
        r = compare(ra, ob, lengths)
        for k in acc:
            acc[k].append((r[k]["valid_rows"], r[k]))
    res = {}
    for k, items in acc.items():
        n = sum(v for v, _ in items)
        res[k] = dict(tv_mean=sum(v * d["tv_mean"] for v, d in items) / n, tv_p99_max=max(d["tv_p99"] for _, d in items),
                      argmax_agree=sum(v * d["argmax_agree"] for v, d in items) / n, max_abs=max(d["max_abs"] or 0 for _, d in items))
    return res


base = collect("base")
res = {"floor(base_triton vs base_torch_ops)": tv(base, collect("base", torch_ref_ops=True))}
for m in cands:
    res[m] = tv(base, collect(m))
fl = res["floor(base_triton vs base_torch_ops)"]
flags = {}
for m, r in res.items():
    bad = [k for k in ("cp", "talker") if r[k]["tv_mean"] > 3 * max(fl[k]["tv_mean"], 1e-4)]
    flags[m] = bad
    print(f"{m:60s} CP tv {r['cp']['tv_mean']:.5f} p99max {r['cp']['tv_p99_max']:.4f} argmax {r['cp']['argmax_agree']:.4f} | "
          f"Talker tv {r['talker']['tv_mean']:.5f} p99max {r['talker']['tv_p99_max']:.4f}  {'FLAG ' + ','.join(bad) if bad else ''}", flush=True)
save("equivalence_tv", dict(results=res, flags=flags))
