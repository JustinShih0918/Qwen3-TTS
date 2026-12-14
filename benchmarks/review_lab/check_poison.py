"""Uninitialized-memory check without compute-sanitizer (no WDDM watchdog problem): run the same request on a clean run and on runs
where every uninitialized buffer / KV slot is poisoned (see poison.py); the generated codes must be identical.
Complements initcheck: initcheck cannot see KV-cache slots at position >= seqlen (they come from torch.zeros, i.e. are "initialized"),
this check can. usage: python check_poison.py [modes...]  (default fusedT and koptT with all switches)"""
import os, sys
import torch
from common import load, install_mode, gen_args, greedy, run, first_diff, save, ALL_KOPT
import poison
from qwen_tts.core.models.fast_generate import _Stack

modes = sys.argv[1:] or ["fusedT", f"koptT:{ALL_KOPT}"]
tts = load(os.environ["MODEL_DIR"])
FR = int(os.environ.get("POISON_FRAMES", 40))
# (name, context factory, reference kind, required?)
VARIANTS = [
    ("aten_fill NaN/INT_MAX", lambda: poison.aten_fill(), "det", True),
    ("py_empty 0xFF (NaN)", lambda: poison.py_empty(0xFF), "plain", True),
    ("py_empty 0x5A (finite)", lambda: poison.py_empty(0x5A), "plain", True),
    ("KV cache 0x5A (finite)", lambda: poison.kv_cache(_Stack, 0x5A), "plain", True),
    ("KV cache 0xFF (NaN)", lambda: poison.kv_cache(_Stack, 0xFF), "plain", False),   # may trip benign p=0 * NaN tiles: inspect only
]
res, ok_all = {}, True
for m in modes:
    out = {}
    for kind in ("greedy", "sampled"):
        A = gen_args(tts, FR, "medium")
        if kind == "greedy":
            A = greedy(A)
        refs = {}
        install_mode(tts, m); refs["plain"] = run(tts, A, seed=5)
        with poison.deterministic_no_fill():
            install_mode(tts, m); refs["det"] = run(tts, A, seed=5)
        for name, ctx, rk, required in VARIANTS:
            s0 = dict(poison.STATS)
            try:
                with ctx():
                    install_mode(tts, m)                      # state (CUDA Graph, buffers, KV) is built under the poison
                    got = run(tts, A, seed=5)
                fd = first_diff(refs[rk], got)
                ok, err = fd is None, None
            except Exception as e:                            # illegal address etc. also counts as a detection
                ok, fd, err = False, None, f"{type(e).__name__}: {str(e)[:160]}"
            fills = {k: poison.STATS[k] - s0[k] for k in s0}
            # positive control: the variant must really have poisoned something (aten_fill has no counter: it is a torch flag)
            vacuous = (name.startswith("py_empty") and fills["py_empty_filled"] == 0) or (name.startswith("KV") and fills["kv_tensors_filled"] == 0)
            out[f"{kind}/{name}"] = dict(identical=ok, first_diff_frame=fd, required=required, error=err, fills=fills, vacuous=vacuous)
            ok_all &= (ok and not vacuous) or not required
            print(f"{m[:28]:28s} {kind:8s} {name:26s} identical={ok} first_diff={fd} fills={fills} {'VACUOUS(no buffer was poisoned)' if vacuous else ''} {'(informational)' if not required else ''} {err or ''}", flush=True)
            if err:                                           # a CUDA error poisons the context: stop here
                res[m] = out; save("poison", res); print("FAIL (CUDA error, restart the process)"); sys.exit(1)
    res[m] = out
save("poison", res)
print("PASS" if ok_all else "FAIL")
sys.exit(0 if ok_all else 1)
