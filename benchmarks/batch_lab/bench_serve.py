"""Real continuous-batching load test (GPU): engine.BatchEngine under Poisson arrivals, generation only (no Code2Wav).

usage: python bench_serve.py <out.json> [mode]      (mode default bsk)
env:   BSV_BMAX=1,4,8   BSV_RATES=2,5,10,20,40   BSV_N=48   BSV_LAG=2   BSV_MAXF=400

Requests: the 6 quant_lab EVAL prompts + the 2 labbase TEXTS, cycled; default sampling config, natural EOS (cap BSV_MAXF
frames). The prompt tensors are captured once through tts.model.generate with a recording stub in place of the fast
generator, so the engine sees exactly what FastTalkerGenerator.generate would get.
Per (bmax, rate): served frames/s and audio-seconds per second (higher is better), time to first FRAME (TTFF: arrival ->
first frame on the host; audio additionally needs Code2Wav, see sim_serve.py), queue wait, mean inter-frame time per
request, steps per bucket, mean prefill time. Use the printed step table + prefill time with sim_serve.py --c2w ... for
the end-to-end (with Code2Wav) estimate, and compare sim (c2w 0) with this run to validate the simulator.
"""
import json
import os
import random
import statistics
import sys

import torch

import bcommon as BC
import engine as E
from qlab import EVAL

out = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "bsk"
BMAX = [int(x) for x in os.environ.get("BSV_BMAX", "1,4,8").split(",")]
RATES = [float(x) for x in os.environ.get("BSV_RATES", "2,5,10,20,40").split(",")]
N = int(os.environ.get("BSV_N", 48))
LAG = int(os.environ.get("BSV_LAG", 2))
MAXF = int(os.environ.get("BSV_MAXF", 400))

tts = BC.load(os.environ["MODEL_DIR"])


def capture_inputs(texts):
    """Run the model's own preprocessing and grab the fast generator's arguments (no decoding)."""
    g = tts.model.fast_generator
    got = []
    real = g.generate

    def stub(**kw):
        got.append(kw)
        B = kw["inputs_embeds"].shape[0]
        return (torch.zeros(B, 1, 16, dtype=torch.long, device="cuda"), torch.zeros(B, 1, g.H, dtype=g.dtype, device="cuda"))
    g.generate = stub
    try:
        for t, l, s in texts:
            tts.model.generate(**BC.gen_args(tts, MAXF, 1, texts=[(t, l, s)]) | dict(min_new_tokens=2))
    finally:
        g.generate = real
    reqs = []
    for kw in got:
        m = kw["attention_mask"][0].bool()
        reqs.append(dict(emb=kw["inputs_embeds"][:, m].contiguous(), trailing=kw["trailing_text_hidden"].contiguous(),
                         pad=kw["tts_pad_embed"], eos=kw["eos_token_id"], suppress=kw["suppress_tokens"], cfg=kw["cfg"]))
    return reqs


res = dict(mode=mode, lag=LAG, n=N, runs={})
with torch.inference_mode():
    g = BC.install_mode(tts, mode)
    from labbase import TEXTS
    tmpl = capture_inputs(list(EVAL) + [TEXTS["short"], TEXTS["medium"]])
    cfg = tmpl[0]["cfg"]
    for bmax in BMAX:
        buckets = tuple(b for b in (1, 2, 4, 8) if b <= bmax)
        eng = E.BatchEngine(g, tmpl[0]["pad"], tmpl[0]["eos"], tmpl[0]["suppress"], cfg, bmax=bmax, buckets=buckets,
                            max_len=1024, max_trailing=256, use_graph=True, lag=LAG)
        eng.warmup()
        for rate in RATES:
            rnd = random.Random(int(rate * 100) + bmax)
            t, reqs = 0.0, []
            for i in range(N):
                t += rnd.expovariate(rate)
                p = tmpl[i % len(tmpl)]
                reqs.append(E.Request(rid=i, inputs_embeds=p["emb"], trailing=p["trailing"], max_frames=MAXF, arrival=t))
            for k in eng.stats:
                eng.stats[k] = {} if k == "by_bucket" else 0
            torch.manual_seed(int(rate))
            t0 = eng.clock()
            eng.serve(reqs, realtime=True)
            wall = eng.clock() - t0
            frames = sum(len(r.codes) for r in reqs)
            ttff = sorted((r.t_first - r.arrival) * 1000 for r in reqs)
            wait = sorted((r.t_admit - r.arrival) * 1000 for r in reqs)
            ift = [((r.frame_times[-1] - r.frame_times[0]) / max(1, len(r.frame_times) - 1)) * 1000 for r in reqs if len(r.frame_times) > 1]
            q = lambda v, p: v[min(len(v) - 1, int(p * len(v)))]
            span = max(r.t_done for r in reqs) - min(r.arrival for r in reqs)
            row = dict(bmax=bmax, rate=rate, wall_s=wall, frames=frames, frames_per_s=frames / span, audio_x=frames * 0.08 / span,
                       ttff_p50=q(ttff, 0.5), ttff_p95=q(ttff, 0.95), wait_p95=q(wait, 0.95), ift_ms_mean=statistics.mean(ift),
                       eos_frac=sum(r.eos for r in reqs) / N, steps=eng.stats["steps"], by_bucket=dict(eng.stats["by_bucket"]),
                       prefill_ms_mean=eng.stats["prefill_s"] * 1000 / max(1, eng.stats["prefills"]), moves=eng.stats["moves"])
            res["runs"][f"{bmax}|{rate}"] = row
            print(json.dumps(row), flush=True)
        del eng
        torch.cuda.empty_cache()
print("| Bmax | req/s | frames/s ↑ | audio x ↑ | TTFF p50 ms ↓ | TTFF p95 ms ↓ | wait p95 ms ↓ | inter-frame ms ↓ | prefill ms ↓ |")
print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for r in res["runs"].values():
    print(f"| {r['bmax']} | {r['rate']:g} | {r['frames_per_s']:.0f} | {r['audio_x']:.0f} | {r['ttff_p50']:.0f} | {r['ttff_p95']:.0f} | "
          f"{r['wait_p95']:.0f} | {r['ift_ms_mean']:.2f} | {r['prefill_ms_mean']:.1f} |")
json.dump(res, open(out, "w"), indent=1)
