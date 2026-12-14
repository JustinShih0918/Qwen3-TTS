"""GPU regression for review finding F13 (install functions not idempotent).

Re-installing a decode path on the SAME FastTalkerGenerator (before its first generation) must give the same codes as a
single install (koptT twice / three times, fusedT then koptT), and the fallback (`_orig_forward`, `_orig_code_predictor`)
must be the original bound method. Before the fix the second install wrapped the first install's fused closure (chained),
whose Launch objects point into buffers the second install no longer keeps alive. The codes alone do not catch it (the
chained closure is only reached on fallback shapes, where it falls back again), hence the structural check.
usage: python check_idempotent.py"""
import os
import torch
import fused_cp
import kopt_cp
from common import load, install_mode, gen_args, greedy, run, first_diff, save, ALL_KOPT

tts = load(os.environ["MODEL_DIR"])
KOPT = f"koptT:{ALL_KOPT}"


def set_kopt_env():
    for k in kopt_cp.FLAGS:
        os.environ.pop(k, None)
    os.environ.update(dict(p.split("=", 1) for p in ALL_KOPT.split(";")))


def kopt_again(tts):
    set_kopt_env()
    kopt_cp.install(tts, talker=True)


def fused_again(tts):
    fused_cp.install_fused(tts)
    fused_cp.install_fused_talker(tts)


scen = {"koptT x2": (KOPT, kopt_again, KOPT), "fusedT -> koptT": ("fusedT", kopt_again, KOPT),
        "koptT x3": (KOPT, lambda t: (kopt_again(t), kopt_again(t)), KOPT)}
res = {}
for kind in ("greedy", "sampled"):
    B = gen_args(tts, 120, "medium")
    if kind == "greedy":
        B = greedy(B)
    refs = {}
    for name, (first, again, ref_mode) in scen.items():
        if ref_mode not in refs:
            install_mode(tts, ref_mode)
            refs[ref_mode] = run(tts, B, seed=11)
        install_mode(tts, first)
        again(tts)
        g = tts.model.fast_generator
        # invariant: what the installed path falls back to is the ORIGINAL bound method, not a previous fused closure
        st = g.talker_stack
        chained = not (getattr(st._orig_forward, "__self__", None) is st
                       and getattr(g._orig_code_predictor, "__self__", None) is g)
        got = run(tts, B, seed=11)
        fd = first_diff(refs[ref_mode], got)
        res[f"{name}|{kind}"] = dict(identical=fd is None, first_diff_frame=fd, chained_forward=chained,
                                     frames=(len(refs[ref_mode]), len(got)))
        print(f"{name:18s} {kind:8s} identical={fd is None} first_diff={fd} chained_forward={chained}", flush=True)
save("idempotent", res)
ok = all(v["identical"] and not v["chained_forward"] for v in res.values())
print("PASS" if ok else "FAIL")
