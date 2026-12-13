"""GPU regression for the stale cp_attn seqlen pointer (review finding F1).

For each path: (1) fresh install, request A (short, small KV capacity) builds graph state #1 and creates the cached
cp_attn Launch objects; (2) request B (long) forces FastTalkerGenerator._get_state() to rebuild (new _cp_seqlens, new
graph); (3) many small int32 tensors filled with 77 are kept alive so freed small blocks hold garbage; (4) request B is
run again (no rebuild) and must equal request B on a *fresh* install (state built once, pointers valid).
Before the fix the CP attention of the rebuilt graph read n from state #1's freed tensors -> different codes / NaN /
illegal address. Greedy and fixed-seed sampled runs are both checked.
usage: python check_state_rebuild.py [modes...]   (default: fusedT and koptT with all switches)"""
import sys
import torch
from common import load, install_mode, gen_args, greedy, run, first_diff, save, ALL_KOPT

modes = sys.argv[1:] or ["base", "fusedT", f"koptT:{ALL_KOPT}"]
tts = load(__import__("os").environ["MODEL_DIR"])
res = {}
for m in modes:
    out = {}
    for kind in ("greedy", "sampled"):
        A = gen_args(tts, 20, "short")
        B = gen_args(tts, 400, "medium")                 # need_len crosses the 256 rounding -> rebuild
        if kind == "greedy":
            A, B = greedy(A), greedy(B)
        install_mode(tts, m)
        ref = run(tts, B, seed=11)                       # fresh install: state built once
        install_mode(tts, m)
        run(tts, A, seed=10)                             # state #1 (+ cached Launch objects)
        cap1 = tts.model.fast_generator._graph_state["max_len"]
        run(tts, B, seed=11)                             # rebuild -> state #2
        cap2 = tts.model.fast_generator._graph_state["max_len"]
        junk = [torch.full((1,), 77, dtype=torch.int32, device="cuda") for _ in range(20000)]
        got = run(tts, B, seed=11)
        del junk
        fd = first_diff(ref, got)
        out[kind] = dict(rebuilt=cap2 > cap1, cap=(cap1, cap2), frames=(len(ref), len(got)), identical=fd is None, first_diff_frame=fd)
        print(f"{m:60s} {kind:8s} rebuilt={cap2 > cap1} identical={fd is None} first_diff={fd}", flush=True)
    res[m] = out
save("state_rebuild", res)
ok = all(v["identical"] and v["rebuilt"] for r in res.values() for v in r.values())
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
