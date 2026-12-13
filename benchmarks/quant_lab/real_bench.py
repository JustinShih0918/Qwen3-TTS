"""Real-kernel timing (CUDA Graph, fixed frames, batch 1) for named configs from configs.py."""
import argparse, json, statistics, sys, time
import torch
import real
from labbase import configure, TEXTS
from qlab import Lab, meta
import configs as C

ap = argparse.ArgumentParser()
ap.add_argument("names", nargs="+")
ap.add_argument("--frames", type=int, default=150)
ap.add_argument("--trials", type=int, default=7)
ap.add_argument("--case", default="medium")
ap.add_argument("--out", default="results/real_bench.json")
args = ap.parse_args()

lab = Lab()
need_gram = any(m in ("gptq", "clip", "clip-gptq") for n in args.names for _, _, m in C.CONFIGS[n]["cfg"].values())
if need_gram:
    lab.collect_grams()
tts = lab.tts
text, lang, spk = TEXTS[args.case]
ids = tts._tokenize_texts([tts._build_assistant_text(text)])
kw = tts._merge_generate_kwargs(max_new_tokens=args.frames + 1)
kw["min_new_tokens"] = args.frames + 1

def timed(seed):
    torch.manual_seed(seed)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    codes, _ = tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk],
                                  non_streaming_mode=True, **kw)
    torch.cuda.synchronize(); dt = time.perf_counter() - t0
    return dt, int(codes[0].shape[0])

results = {}
order = list(args.names) + [args.names[0]]            # first config repeated at the end: drift check
for idx, name in enumerate(order):
    spec = C.CONFIGS[name]
    real.uninstall()
    configure(tts, "fast")
    n_ops = real.install(tts, spec["cfg"], lab.grams, skip=spec.get("skip", ()),
                                    cp_prefill_gemv=spec.get("cp_prefill_gemv", False))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter(); timed(0); warm = time.perf_counter() - t0
    runs = [timed(100 + i) for i in range(args.trials)]
    ts = [d / f * args.frames for d, f in runs]; frames_seen = sorted({f for _, f in runs})   # per-frame normalized
    med = statistics.median(ts)
    tag = name if idx < len(args.names) else name + "(repeat)"
    results[tag] = dict(frames_seen=frames_seen, ms_per_frame=med / args.frames * 1000, trials_s=ts, warmup_s=warm,
                        peak_GiB=torch.cuda.max_memory_allocated() / 2**30, gemv_ops=n_ops,
                        cfg={k: list(v) for k, v in spec["cfg"].items()}, **{k: v for k, v in spec.items() if k != "cfg"})
    print(f"{tag:28s} {results[tag]['ms_per_frame']:.3f} ms/frame (min {min(ts)/args.frames*1000:.3f}) "
          f"peak {results[tag]['peak_GiB']:.2f} GiB warm {warm:.1f}s", flush=True)
    json.dump(dict(meta=meta(), case=args.case, frames=args.frames, results=results), open(args.out, "w"), indent=1)
