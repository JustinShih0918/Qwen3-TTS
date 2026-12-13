"""Discrete-event model of continuous-batching TTS serving -> throughput / latency curves (no GPU needed).

usage: python sim_serve.py [--bench results/bench_batch.json --mode bsk] [--c2w results/bench_c2w_batch.json]
                           [--bmax 1,2,4,8] [--rates 2,5,10,...] [--out results/sim_serve.json]

Without --bench / --c2w the cost tables are the ESTIMATES in DEFAULT_* below (see BATCH_SERVING_zh-TW.md §4 for how each
number is derived); with them, the measured tables from bench_batch.py / bench_c2w_batch.py are used. The simulator mirrors
engine.BatchEngine's policy:
  * Poisson arrivals at `rate` requests/s; request length ~ lognormal around `--frames` frames (default 145 = 11.6 s audio,
    the "medium" text), prompt prefill blocks the GPU for `prefill_ms` (per-row BF16 prefill, as in the engine);
  * FCFS admission into free slots (bmax), decode step time = step_ms[bucket(n)], buckets 1, 2, 4, 8;
  * streaming Code2Wav: a request emits its first chunk after `first` frames, then every `chunk` frames; all chunks that are
    ready after a step are decoded as one batch: cost = c2w_fixed + c2w_frame * frames (serialized on the GPU, or partly
    hidden with --overlap f in [0, 1]);
  * per request: TTFA (arrival -> first audio chunk ready), queue wait, underrun (a later chunk ready after its playback
    deadline = first audio time + 80 ms * frames before it).
Reported per (bmax, rate): offered load, served audio seconds per wall second (throughput), TTFA p50 / p95, wait p95,
GPU busy fraction, underrun fraction.
"""
import argparse
import json
import math
import random
import statistics

# ---- ESTIMATES (RTX 5070 Ti, cp4+h8+T8 path; see report §4). Replace with measured tables via --bench / --c2w. ----------
# decode step ms per bucket: B = 1 is kopt (measured 2.35 ms/frame, kopt_lab README); B > 1 = bserve estimate:
# CP chain ~ flat in B (mma columns are free, attention / sampler grids scale out) + Talker W8 weights ~0.6 ms flat
# + Talker KV reads 112 KiB / token / row (seqlen ~ 300 -> 34 MB per row) + per-row torch ops.
DEFAULT_STEP_MS = {1: 2.35, 2: 2.55, 4: 2.80, 8: 3.30}
DEFAULT_PREFILL_MS = 6.4            # host prep + Talker prefill per request (arch_lab §1.5: 5.9-6.7 ms)
# graphed streaming Code2Wav step = fixed + per-frame part. Least-squares fit of the MEASURED single-stream (B = 1) arch_lab
# numbers (5070 Ti, stream_graph_precompute, N = 1/2/4/8/16 frames: 2.46/2.95/3.26/3.84/5.35 ms). Using it for B rows x N
# frames (fixed part shared by the batch) is an ASSUMPTION that bench_c2w_batch.py checks.
DEFAULT_C2W = dict(fixed_ms=2.45, frame_ms=0.18)


def bucket(n, buckets):
    return next(b for b in buckets if b >= n)


def simulate(rate, bmax, step_ms, prefill_ms, c2w, n_req=400, frames=145, sigma=0.35, first=2, chunk=4, overlap=0.0, seed=0,
             every=0):
    """every = 0: per-request chunk phases (a request's chunk is decoded the step it completes, batched with whatever else
    is ready); every = K > 0: aligned Code2Wav, all pending frames of all rows are decoded together every K steps (and a
    request's first `first` frames as soon as they exist), amortizing the fixed launch cost over all rows."""
    rnd = random.Random(seed)
    buckets = [b for b in (1, 2, 4, 8, 16) if b <= bmax] or [bmax]
    if buckets[-1] != bmax:
        buckets.append(bmax)
    arrivals, t = [], 0.0
    for i in range(n_req):
        t += rnd.expovariate(rate) * 1000
        L = max(8, int(round(frames * math.exp(rnd.gauss(0, sigma) - sigma * sigma / 2))))
        arrivals.append(dict(id=i, arr=t, L=L))
    queue, active, done = list(arrivals), [], []
    now, busy, nstep = 0.0, 0.0, 0
    while queue or active:
        while queue and len(active) < bmax and queue[0]["arr"] <= now:
            r = queue.pop(0)
            r["admit"] = now
            now += prefill_ms; busy += prefill_ms
            r.update(made=0, next_chunk=first, chunks=[], decoded=0)
            active.append(r)
        if not active:
            now = max(now, queue[0]["arr"])
            continue
        B = bucket(len(active), buckets)
        dt = step_ms[B] if B in step_ms else step_ms[max(k for k in step_ms if k <= B)] * B / max(k for k in step_ms if k <= B)
        now += dt; busy += dt
        nstep += 1
        ready = []
        for r in active:
            r["made"] += 1
        for r in active:
            n = r["made"] - r["decoded"]
            if n <= 0:
                continue
            first_due = r["decoded"] == 0 and r["made"] >= first
            if every:
                due = first_due or nstep % every == 0 or r["made"] == r["L"]
            else:
                due = r["made"] >= r["next_chunk"] or r["made"] == r["L"]
            if due:
                ready.append((r, n))
        if ready:
            frames_c = sum(n for _, n in ready)
            cost = c2w["fixed_ms"] + c2w["frame_ms"] * frames_c
            now += cost * (1 - overlap); busy += cost
            for r, n in ready:
                r["chunks"].append((now, r["decoded"], n))
                r["decoded"] += n
                r["next_chunk"] = r["made"] + chunk
        for r in [r for r in active if r["made"] >= r["L"]]:
            r["done"] = now
            active.remove(r)
            done.append(r)
    out = []
    for r in done:
        t_first = r["chunks"][0][0]
        under = sum(1 for (tc, start, _) in r["chunks"][1:] if tc > t_first + start * 80.0)
        out.append(dict(ttfa=t_first - r["arr"], wait=r["admit"] - r["arr"], under=under > 0, L=r["L"], end=r["done"]))
    span = max(r["end"] for r in out) - min(a["arr"] for a in arrivals)
    q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
    tt = [r["ttfa"] for r in out]
    return dict(rate=rate, bmax=bmax, offered_audio_x=rate * frames * 0.08, served_audio_x=sum(r["L"] for r in out) * 0.08 / (span / 1000),
                frames_per_s=sum(r["L"] for r in out) / (span / 1000), ttfa_p50=q(tt, 0.5), ttfa_p95=q(tt, 0.95),
                ttfa_mean=statistics.mean(tt), wait_p95=q([r["wait"] for r in out], 0.95), busy=busy / now,
                underrun=sum(r["under"] for r in out) / len(out))


def load_steps(path, mode):
    s = json.load(open(path))["summary"][mode]
    return {int(B): v["step_ms"] for B, v in s.items()}


def load_c2w(path, snake="precompute", chunk=4):
    d = json.load(open(path))["stream"]
    pts = [(int(k.split("|")[1][1:]) * int(k.split("|")[2][1:]), v["ms_step"]) for k, v in d.items() if k.startswith(snake)]
    n = len(pts); mx = sum(p[0] for p in pts) / n; my = sum(p[1] for p in pts) / n
    slope = sum((x - mx) * (y - my) for x, y in pts) / max(1e-9, sum((x - mx) ** 2 for x, _ in pts))
    return dict(fixed_ms=max(0.0, my - slope * mx), frame_ms=slope)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench"); ap.add_argument("--mode", default="bsk"); ap.add_argument("--c2w")
    ap.add_argument("--bmax", default="1,2,4,8"); ap.add_argument("--rates", default="2,5,10,15,20,25,30,35,40")
    ap.add_argument("--frames", type=int, default=145); ap.add_argument("--first", type=int, default=2); ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--overlap", type=float, default=0.0); ap.add_argument("--prefill", type=float, default=DEFAULT_PREFILL_MS)
    ap.add_argument("--n", type=int, default=400); ap.add_argument("--out", default="results/sim_serve.json")
    ap.add_argument("--every", type=int, default=0, help="aligned Code2Wav every K steps (0 = per-request chunk phases)")
    a = ap.parse_args()
    steps = load_steps(a.bench, a.mode) if a.bench else DEFAULT_STEP_MS
    c2w = load_c2w(a.c2w) if a.c2w else DEFAULT_C2W
    src = dict(steps="measured " + a.bench if a.bench else "ESTIMATE", c2w="measured " + a.c2w if a.c2w else "ESTIMATE")
    rows = []
    for bmax in [int(x) for x in a.bmax.split(",")]:
        for rate in [float(x) for x in a.rates.split(",")]:
            r = simulate(rate, bmax, steps, a.prefill, c2w, n_req=a.n, frames=a.frames, first=a.first, chunk=a.chunk, overlap=a.overlap,
                         every=a.every)
            rows.append(r)
    print(f"step table {steps} ({src['steps']}); Code2Wav {c2w} ({src['c2w']}); prefill {a.prefill} ms; first {a.first} / chunk {a.chunk} / every {a.every} / overlap {a.overlap}")
    print("| Bmax | req/s | offered audio x | served audio x ↑ | frames/s ↑ | TTFA p50 ms ↓ | TTFA p95 ms ↓ | wait p95 ms ↓ | GPU busy | underrun ↓ |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['bmax']} | {r['rate']:g} | {r['offered_audio_x']:.0f} | {r['served_audio_x']:.0f} | {r['frames_per_s']:.0f} | {r['ttfa_p50']:.0f} | "
              f"{r['ttfa_p95']:.0f} | {r['wait_p95']:.0f} | {r['busy']:.2f} | {r['underrun']:.2f} |")
    json.dump(dict(source=src, steps=steps, c2w=c2w, prefill_ms=a.prefill, args=vars(a), rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
