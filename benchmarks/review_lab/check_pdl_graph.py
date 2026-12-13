"""PDL must not change results: the kernels are identical with KOPT_PDL=0/1, only the launch dependency differs, so any
difference in codes is a synchronization bug (a kernel touching producer data before griddepcontrol.wait, or a missing
programmatic edge in the captured graph). Checked under CUDA Graph (the production path) and eager, greedy and sampled,
on several texts. Also checks graph vs eager for the PDL build (graph capture safety).
usage: python check_pdl_graph.py [frames]"""
import sys
import torch
from common import load, install_mode, gen_args, greedy, run, first_diff, save, ALL_KOPT, ALL_KOPT_NOPDL

FR = int(sys.argv[1]) if len(sys.argv) > 1 else 200
tts = load(__import__("os").environ["MODEL_DIR"])
if torch.cuda.get_device_capability()[0] < 9:
    print("compute capability < 9.0: PDL is compiled out (pdl_on() is False); nothing to check"); sys.exit(0)
cases = [(t, k, s) for t in ("short", "medium") for k in ("greedy", "sampled") for s in (0, 1, 2)]
outs = {}
for label, mode, backend in (("pdl0_graph", f"koptT:{ALL_KOPT_NOPDL}", "fast"), ("pdl1_graph", f"koptT:{ALL_KOPT}", "fast"),
                             ("pdl1_eager", f"koptT:{ALL_KOPT}", "fast-eager-triton")):
    install_mode(tts, mode, backend=backend)
    for (t, k, s) in cases:
        a = gen_args(tts, FR, t)
        a = greedy(a) if k == "greedy" else a
        outs[(label, t, k, s)] = run(tts, a, seed=s)
    print("done", label, flush=True)
res, ok = {}, True
for (t, k, s) in cases:
    a, b, c = (outs[(x, t, k, s)] for x in ("pdl0_graph", "pdl1_graph", "pdl1_eager"))
    r = dict(pdl_on_vs_off=first_diff(a, b), graph_vs_eager=first_diff(b, c))
    res[f"{t}/{k}/seed{s}"] = r
    ok &= r["pdl_on_vs_off"] is None
    print(f"{t:7s} {k:8s} seed {s}: PDL on vs off first diff frame = {r['pdl_on_vs_off']}, graph vs eager = {r['graph_vs_eager']}", flush=True)
save("pdl_graph", res)
print("PASS (PDL on == off, bit-identical codes)" if ok else "FAIL: PDL changes results -> race")
print("note: graph vs eager may legitimately differ only if a kernel's math differs between paths; it should be identical here.")
sys.exit(0 if ok else 1)
