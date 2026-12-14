# coding=utf-8
"""End-to-end streaming benchmark: TTFA, generation ms/frame, time-to-last-audio, codes identity.

Variants (all batch 1, CUDA Graph, natural EOS, same seeds):
  ref           reference loop (FastTalkerGenerator.generate) + tokenizer.decode afterwards; TTFA proxy as in
                quant_lab/e2e_lab.py (generate CHUNK+1 frames, decode them)
  gen_item      our loop, blocking EOS check per frame, no decode      -> must match ref ms/frame and codes
  gen_lag       our loop, EOS flag read LAG frames later, no decode    -> isolates the host-sync bubble
  s{F}x{C}_ov   streaming: first packet F frames, then C-frame chunks, Code2Wav on a side stream (overlap)
  s{F}x{C}_ser  same, Code2Wav on the main stream (no overlap)          -> isolates the overlap effect
  s{F}x{C}_ovp  overlap, generation on a highest-priority stream
  s{F}x{C}_fs   first packet decoded on the generation stream, later chunks overlapped
  s{F}x{C}_fsp  fs + priority

usage: python bench_stream_e2e.py <out.json> [path modes...]
  path mode = base | fusedT | koptT:KOPT_...   (kopt_lab/kopt_common.install_mode; needs kopt_lab + cp_reuse_lab on
  PYTHONPATH). With no mode: plain fast path + the quant config named by ARCH_CFG (default: none = BF16).
env: ARCH_TRIALS (7), ARCH_ROUNDS (2), ARCH_TEXTS (medium,long), ARCH_VARIANTS (comma list), ARCH_LAG (2),
     ARCH_SNAKE (precompute|module|compile|fused = c2w_lab fused vocoder), ARCH_NONSTREAM (1 = non_streaming_mode=True as in e2e_lab; 0 = the
     model's simulated streaming-text input, shorter prefill)
"""
import json, os, statistics, sys, time

import torch

from labbase import load, configure, TEXTS
from stream_generate import StreamingRunner, generate_timed

TEXTS = dict(TEXTS)
TEXTS["long"] = ("Parallel programming is the art of splitting a problem into pieces that can run at the same time. "
                 "On a modern GPU, thousands of threads execute together, but only if the work is large enough "
                 "to keep them busy. When each step is tiny, the cost of launching kernels and running Python "
                 "dominates, and the expensive hardware sits idle waiting for instructions.", "English", "Ryan")
OUT = sys.argv[1]
MODES = sys.argv[2:] or ["fast"]
TRIALS = int(os.environ.get("ARCH_TRIALS", 7))
ROUNDS = int(os.environ.get("ARCH_ROUNDS", 2))
CASES = os.environ.get("ARCH_TEXTS", "medium,long").split(",")
LAG = int(os.environ.get("ARCH_LAG", 2))
PROXY_CHUNK = 4
VARIANTS = os.environ.get("ARCH_VARIANTS", "ref,gen_item,gen_lag,s1x4_ov,s1x4_ser,s2x8_ov,s4x4_ov").split(",")


def install_path(tts, mode):
    if mode == "fast":
        configure(tts, "fast")
        cfg = os.environ.get("ARCH_CFG")
        if cfg:
            import real, configs as C
            spec = C.CONFIGS[cfg]
            real.uninstall(); configure(tts, "fast")
            real.install(tts, spec["cfg"], {}, cp_prefill_gemv=spec.get("cp_prefill_gemv", False), qstore=C.load_qstore(spec))
        return
    from kopt_common import install_mode
    install_mode(tts, mode)


def gen_kwargs(tts, case, n=None):
    text, lang, spk = TEXTS[case]
    ids = tts._tokenize_texts([tts._build_assistant_text(text)])
    kw = tts._merge_generate_kwargs(max_new_tokens=(n or 2048))
    if n:
        kw["min_new_tokens"] = n
    return dict(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk],
                non_streaming_mode=os.environ.get("ARCH_NONSTREAM", "1") == "1", **kw)


def make_runner(tts, v):
    if v == "ref":
        return None
    if v == "gen_item":
        return StreamingRunner(tts, decode=False, sync="item")
    if v == "gen_lag":
        return StreamingRunner(tts, decode=False, sync="lag", lag=LAG)
    # s{F}x{C}_{mode}: mode = ser | ov | ovp (overlap + high-priority generation stream) | fs (first packet serial,
    # rest overlapped) | fsp (fs + priority)
    head, mode = v[1:].split("_")
    f, c = head.split("x")
    assert mode in ("ser", "ov", "ovp", "fs", "fsp"), v
    return StreamingRunner(tts, first_chunk=int(f), chunk=int(c), lag=LAG, overlap=mode != "ser",
                           priority=mode in ("ovp", "fsp"), first_serial=mode in ("fs", "fsp"),
                           snake=os.environ.get("ARCH_SNAKE", "precompute"))


def run_ref(tts, case, seed):
    tok = tts.model.speech_tokenizer
    codes, info = generate_timed(tts, gen_kwargs(tts, case), None, seed)
    torch.cuda.synchronize(); t = time.perf_counter()
    tok.decode([{"audio_codes": codes}]); torch.cuda.synchronize()
    dec_ms = (time.perf_counter() - t) * 1000
    first, finfo = generate_timed(tts, gen_kwargs(tts, case, PROXY_CHUNK + 1), None, seed)
    torch.cuda.synchronize(); t = time.perf_counter()
    tok.decode([{"audio_codes": first}]); torch.cuda.synchronize()
    fdec = (time.perf_counter() - t) * 1000
    F = int(codes.shape[0])
    return codes, dict(frames=F, wall_ms=info["wall_ms"], gen_ms_per_frame=info["wall_ms"] / F, decode_ms=dec_ms,
                       last_audio_ms=info["wall_ms"] + dec_ms, ttfa_ms=finfo["wall_ms"] + fdec,
                       ttfa_gen_ms=finfo["wall_ms"], ttfa_dec_ms=fdec)


def main():
    tts = load(os.environ["MODEL_DIR"])
    res, ref_codes = {}, {}
    for rnd in range(ROUNDS):
        for mode in MODES:
            install_path(tts, mode)
            for v in VARIANTS:
                r = make_runner(tts, v)
                if r is not None:
                    r.install()
                try:
                    for case in CASES:  # warm-up (graph capture for this state size)
                        (run_ref(tts, case, 0) if r is None else generate_timed(tts, gen_kwargs(tts, case), r, 0))
                    for case in CASES:
                        rows = []
                        for i in range(TRIALS):
                            seed = 100 + i
                            if r is None:
                                codes, row = run_ref(tts, case, seed)
                                ref_codes[(mode, case, seed)] = codes.cpu()
                            else:
                                codes, row = generate_timed(tts, gen_kwargs(tts, case), r, seed)
                                row = {k: x for k, x in row.items() if k not in ("wav", "t_entry", "t_end")}
                                rc = ref_codes.get((mode, case, seed))
                                row["codes_equal_ref"] = None if rc is None else bool(torch.equal(codes.cpu(), rc))
                            rows.append(row)
                        key = f"{mode}|{v}|{case}"
                        res.setdefault(key, []).extend(rows)
                        med = lambda k: statistics.median(x[k] for x in rows if x.get(k) is not None)
                        eq = [x.get("codes_equal_ref") for x in rows]
                        print(f"[r{rnd}] {mode[:24]:24s} {v:10s} {case:6s} frames={med('frames'):.0f} "
                              f"ms/frame={med('gen_ms_per_frame'):.3f} TTFA={med('ttfa_ms') if any('ttfa_ms' in x for x in rows) else float('nan'):.1f}ms "
                              f"last_audio={med('last_audio_ms') if any(x.get('last_audio_ms') for x in rows) else float('nan'):.0f}ms "
                              + (f"codes==ref {sum(e is True for e in eq)}/{len(eq)}" if r is not None else "(reference)"), flush=True)
                finally:
                    if r is not None:
                        r.uninstall()
    summary = {}
    for key, rows in res.items():
        s = {}
        for k in ("frames", "gen_ms_per_frame", "ttfa_ms", "last_audio_ms", "wall_ms", "prefill_ms", "host_pre_ms", "decode_ms",
                  "ttfa_gen_ms", "ttfa_dec_ms", "frames_computed"):
            vals = [x[k] for x in rows if x.get(k) is not None]
            if vals:
                s[k] = statistics.median(vals)
        eq = [x.get("codes_equal_ref") for x in rows if "codes_equal_ref" in x]
        if eq:
            s["codes_equal_ref"] = f"{sum(e is True for e in eq)}/{len(eq)}"
        summary[key] = s
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    json.dump(dict(modes=MODES, variants=VARIANTS, trials=TRIALS, rounds=ROUNDS, lag=LAG, summary=summary, rows=res),
              open(OUT, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
