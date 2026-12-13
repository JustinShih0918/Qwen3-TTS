"""End-to-end latency for lab configs: natural EOS, 3 texts, batch 1, CUDA Graph. Reports TTFA proxy, talker, decoder, RTF."""
import json, os, statistics, sys, time
import torch
import real, configs as C
from labbase import load, configure, TEXTS
from qlab import meta
TEXTS = dict(TEXTS)
TEXTS["long"] = ("Parallel programming is the art of splitting a problem into pieces that can run at the same time. "
                 "On a modern GPU, thousands of threads execute together, but only if the work is large enough "
                 "to keep them busy. When each step is tiny, the cost of launching kernels and running Python "
                 "dominates, and the expensive hardware sits idle waiting for instructions.", "English", "Ryan")
names = sys.argv[1:]; ITERS = 7; CHUNK = 4
from qlab import Lab
lab = Lab(); lab.collect_grams(); tts = lab.tts; m = tts.model
def sync(): torch.cuda.synchronize()
def gen(text, lang, spk, n=None, seed=0):
    ids = tts._tokenize_texts([tts._build_assistant_text(text)])
    kw = tts._merge_generate_kwargs(max_new_tokens=n or 2048)
    if n: kw["min_new_tokens"] = n
    torch.manual_seed(seed); sync(); t = time.perf_counter()
    codes, _ = m.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw)
    sync(); return codes[0], time.perf_counter() - t
def dec(codes):
    sync(); t = time.perf_counter()
    wavs, sr = m.speech_tokenizer.decode([{"audio_codes": codes}]); sync()
    return time.perf_counter() - t, len(wavs[0]) / sr
res = {}
for name in names:
    spec = C.CONFIGS[name]
    real.uninstall(); configure(tts, "fast")
    real.install(tts, spec["cfg"], lab.grams, cp_prefill_gemv=spec.get("cp_prefill_gemv", False))
    for t in TEXTS.values(): gen(*t, seed=0); gen(*t, n=CHUNK + 1)           # warm: graph capture, kernels
    torch.cuda.reset_peak_memory_stats(); out = {}
    for case, (text, lang, spk) in TEXTS.items():
        rows = []
        for it in range(ITERS):
            codes, tg = gen(text, lang, spk, seed=100 + it); td, audio = dec(codes)
            first, tf = gen(text, lang, spk, n=CHUNK + 1, seed=100 + it); tdf, _ = dec(first)
            rows.append(dict(frames=int(codes.shape[0]), audio_s=audio, talker_s=tg, decode_s=td, total_s=tg + td,
                             ttfa_ms=(tf + tdf) * 1000, first_gen_ms=tf * 1000))
        med = lambda k: statistics.median(r[k] for r in rows)
        out[case] = dict(frames=med("frames"), audio_s=med("audio_s"), talker_ms=med("talker_s") * 1000, decode_ms=med("decode_s") * 1000,
                         total_ms=med("total_s") * 1000, ttfa_ms=med("ttfa_ms"), first_gen_ms=med("first_gen_ms"),
                         rtf=statistics.median(r["total_s"] / r["audio_s"] for r in rows),
                         talker_ms_per_frame=statistics.median(r["talker_s"] / r["frames"] for r in rows) * 1000, trials=rows)
        print(f"{name:20s} {case:6s} frames={out[case]['frames']:.0f} talker={out[case]['talker_ms']:.0f}ms dec={out[case]['decode_ms']:.0f}ms "
              f"RTF={out[case]['rtf']:.4f} TTFA@{CHUNK}f={out[case]['ttfa_ms']:.0f}ms ({out[case]['talker_ms_per_frame']:.2f} ms/frame)", flush=True)
    res[name] = dict(cases=out, peak_GiB=torch.cuda.max_memory_allocated() / 2**30)
    json.dump(dict(meta=meta(), chunk_frames=CHUNK, results=res), open(os.environ.get("E2E_OUT", "results/e2e_lab.json"), "w"), indent=1)
