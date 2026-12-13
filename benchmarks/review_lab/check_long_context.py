"""Long-output regression check for the fused Talker attention (attn_split, NSPLIT=8).

cp_reuse_lab/KERNEL_FUSION_zh-TW.md: attn_split beats flash only for KV <= ~400 (n=400: 8.7 vs 9.0 us; n>=900: 15-16.5 vs
9.3-9.7 us). All e2e numbers so far use 150 frames (KV ~ 250), i.e. only the favourable regime. This measures the
*marginal* ms/frame between F1 and F2 frames (= cost of frames whose KV length is in the long regime) for base / fusedT /
koptT, with NSPLIT 8 (current) and 16/32 (candidate fix: more, shorter splits at long n; empty splits exit early).
usage: python check_long_context.py [F1 F2]"""
import os, statistics, sys
import torch
import fused_cp, kopt_cp
from common import load, install_mode, gen_args, save, ALL_KOPT
from kopt_common import timed

F1, F2 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (200, 1400)
TR = int(os.environ.get("TRIALS", 3))
tts = load(os.environ["MODEL_DIR"])


def setup(name):
    path, _, ns = name.partition("@")
    if path == "base":
        install_mode(tts, "base")
    elif path == "fusedT":
        install_mode(tts, "fused"); fused_cp.install_fused_talker(tts, nsplit=int(ns or 8))
    elif path == "koptT":
        install_mode(tts, f"kopt:{ALL_KOPT}"); kopt_cp.install_fused_talker(tts, nsplit=int(ns or 8))


res = {}
for rnd in range(2):                                   # 2 interleaved rounds
    for name in ("base", "fusedT@8", "fusedT@16", "fusedT@32", "koptT@8", "koptT@16", "koptT@32"):
        setup(name)
        a1, a2 = gen_args(tts, F1), gen_args(tts, F2)
        timed(tts, a2, 0)                              # warm-up + graph capture at the larger capacity
        t1 = statistics.median(timed(tts, a1, 1 + i)[0] * F1 for i in range(TR))   # total ms
        t2 = statistics.median(timed(tts, a2, 1 + i)[0] * F2 for i in range(TR))
        marg = (t2 - t1) / (F2 - F1)
        res.setdefault(name, []).append(dict(ms_per_frame_short=t1 / F1, ms_per_frame_long=t2 / F2, marginal_ms_per_frame=marg))
        print(f"round {rnd} {name:10s} {F1} fr: {t1 / F1:.3f} ms/fr   {F2} fr: {t2 / F2:.3f} ms/fr   marginal({F1}->{F2}): {marg:.3f} ms/fr", flush=True)
summ = {k: {m: statistics.median(r[m] for r in v) for m in v[0]} for k, v in res.items()}
for k, v in summ.items():
    print(f"{k:10s} " + "  ".join(f"{m} {x:.3f}" for m, x in v.items()))
save("long_context", dict(F1=F1, F2=F2, rounds=res, median=summ))
