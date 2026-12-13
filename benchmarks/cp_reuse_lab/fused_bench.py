"""ms/frame (CUDA Graph, batch 1, medium text, 150 frames) of cp4+h8+T8: unfused vs fused CP decode. A/B interleaved to expose drift."""
import json, os, statistics, sys, time, torch
import real, configs as C
from labbase import load, configure, TEXTS
import fused_cp
name = sys.argv[1] if len(sys.argv) > 1 else "cp4+h8+T8"
frames, trials = 150, 7
spec = C.CONFIGS[name]; cfg = {k: (b, g, "rtn") for k, (b, g, m) in spec["cfg"].items()}
tts = load(os.environ["MODEL_DIR"])
text, lang, spk = TEXTS["medium"]
ids = tts._tokenize_texts([tts._build_assistant_text(text)])
kw = tts._merge_generate_kwargs(max_new_tokens=frames + 1); kw["min_new_tokens"] = frames + 1
def timed(seed):
    torch.manual_seed(seed); torch.cuda.synchronize(); t0 = time.perf_counter()
    codes, _ = tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw)
    torch.cuda.synchronize(); return (time.perf_counter() - t0) / int(codes[0].shape[0]) * 1000
res = {}
for mode in ["base", "fused", "fusedT"] * 3:
    real.uninstall(); configure(tts, "fast")
    real.install(tts, cfg, {}, cp_prefill_gemv=spec.get("cp_prefill_gemv", False))
    if mode in ("fused", "fusedT"): fused_cp.install_fused(tts)
    if mode == "fusedT": fused_cp.install_fused_talker(tts)
    timed(0); ts = [timed(100 + i) for i in range(trials)]
    res.setdefault(mode, []).append(statistics.median(ts))
    print(f"{mode:6s} median {statistics.median(ts):.3f} ms/frame  min {min(ts):.3f}", flush=True)
json.dump(res, open("results/fused_bench_T.json", "w"), indent=1)
print({k: round(statistics.median(v), 3) for k, v in res.items()})
