"""e2e ms/frame A/B (CUDA Graph, B=1, medium text, 150 frames x 7 trials), modes interleaved for 3 rounds, first mode re-run at the end (drift check).
usage: python kopt_bench.py <out.json> mode1 mode2 ...   mode = base | fusedT | koptT[:KOPT_X=1;KOPT_Y=v] (unique names)"""
import json, os, statistics, sys, torch
from kopt_common import load, install_mode, gen_args, timed
out, modes = sys.argv[1], sys.argv[2:]
FR, TR, ROUNDS = int(os.environ.get("KOPT_FRAMES", 150)), int(os.environ.get("KOPT_TRIALS", 7)), int(os.environ.get("KOPT_ROUNDS", 3))
tts = load(os.environ["MODEL_DIR"]); args = None
res, codes = {}, {}
for m in modes * ROUNDS + modes[:1]:
    install_mode(tts, m)
    args = args or gen_args(tts, FR)
    timed(tts, args, 0)
    ts = []
    for i in range(TR):
        t, c = timed(tts, args, 100 + i); ts.append(t)
        if i == 0: codes.setdefault(m, c.cpu())
    res.setdefault(m, []).append(statistics.median(ts))
    print(f"{m:40s} median {statistics.median(ts):.3f} ms/frame  min {min(ts):.3f}", flush=True)
summ = {m: round(statistics.median(v[:ROUNDS]), 3) for m, v in res.items()}
b = summ[modes[0]]
for m in modes:
    print(f"{m:40s} {summ[m]:.3f} ms/frame  {100 * (summ[m] - b) / b:+.1f}%  codes==first: {bool(torch.equal(codes[m], codes[modes[0]]))}")
print(f"drift: first mode rounds {res[modes[0]]}")
json.dump(dict(rounds=res, median=summ, frames=FR, trials=TR), open(out, "w"), indent=1)
