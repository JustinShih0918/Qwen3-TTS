# coding=utf-8
"""End-to-end TTFA with the prefill changes, on top of arch_lab's streaming runner (side stream, first packet on the
generation stream = s1x16_fs, the configuration recommended by arch_lab).

variants (see pcommon.variant_spec):
  base            arch_lab streaming path as it is (reference for TTFA and for codes)
  fp              + cached prompt builder (host)
  fp+e            + engine, eager prefill (isolates the host-side trims: no mask .tolist(), no per-request one-hot rebuilds)
  fp+g0           + CUDA Graph prefill, exact length  (bit-identical to base for the same seed)
  fp+g16          + CUDA Graph prefill, bucket 16
  fp+g16+pre      + prefix K/V reuse
  fp+g16+pre+tok  + tokenizer cache (only visible in ttfa_api_ms, and only for repeated texts)

TTFA definitions (all in ms, lower is better):
  ttfa_ms      arch_lab definition: from entry of ``tts.model.generate`` to the first audio chunk being ready on the GPU
  ttfa_api_ms  adds the host work before it that a real request pays: tokenizer + _build_assistant_text
columns: host_pre_ms (generate entry -> generator entry), prefill_ms (generator entry -> first token sampled), first_ms
(first token -> first audio).

usage: python bench_prefill.py <out.json> [mode]       mode = fast | koptT:... (default: the arch_lab kopt mode)
env: PF_TRIALS (7) PF_ROUNDS (2) PF_TEXTS (medium,long) PF_VARIANTS (comma list) PF_SWEEP (1: also run the 12-sentence
     length sweep: every request has a new prompt length; reports cold = first pass, warm = later passes)
     PF_NONSTREAM (1 = non_streaming_mode=True, the default of generate_custom_voice; 0 = simulated streaming text)
"""
import json, os, statistics, sys, time

import torch

from pcommon import load, TEXTS, SWEEP, KOPT, install_path, gen_kwargs, apply_variant
from stream_generate import StreamingRunner

OUT = sys.argv[1]
MODE = sys.argv[2] if len(sys.argv) > 2 else KOPT
TRIALS = int(os.environ.get("PF_TRIALS", 7))
ROUNDS = int(os.environ.get("PF_ROUNDS", 2))
CASES = os.environ.get("PF_TEXTS", "medium,long").split(",")
VARIANTS = os.environ.get("PF_VARIANTS", "base,fp,fp+e,fp+g0,fp+g16,fp+g16+pre,fp+g16+pre+tok").split(",")
SWEEP_ON = os.environ.get("PF_SWEEP", "1") == "1"
NONSTREAM = os.environ.get("PF_NONSTREAM", "1") == "1"
LAG = 2


def one(tts, runner, item, seed, tok_in_timing=True):
    """One request through tokenizer -> model.generate -> first audio. Returns (codes, row)."""
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    t_req = time.perf_counter()
    text, lang, spk = item
    ids = tts._tokenize_texts([tts._build_assistant_text(text)])            # real API: tokenizer is part of the request
    t_tok = time.perf_counter()
    kw = tts._merge_generate_kwargs(max_new_tokens=2048)
    kw = dict(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=NONSTREAM, **kw)
    t0 = time.perf_counter()
    codes, _ = tts.model.generate(**kw)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    info = dict(runner.last)
    row = dict(frames=info["frames"], tokenize_ms=(t_tok - t_req) * 1000, wall_ms=(t1 - t0) * 1000,
               gen_ms_per_frame=info.get("gen_ms_per_frame"), prefill_ms=info["prefill_ms"],
               host_pre_ms=(info["t_entry"] - t0) * 1000, L=int(kw["input_ids"][0].shape[1]))
    row["first_ms"] = info["first_audio_ms"] - info["prefill_ms"]
    row["ttfa_ms"] = row["host_pre_ms"] + info["first_audio_ms"]
    row["ttfa_api_ms"] = (t0 - t_req) * 1000 + row["ttfa_ms"]
    row["last_audio_ms"] = info["last_audio_ms"]
    return codes[0], row


def summarize(rows):
    s = {}
    for k in ("frames", "L", "tokenize_ms", "host_pre_ms", "prefill_ms", "first_ms", "ttfa_ms", "ttfa_api_ms",
              "gen_ms_per_frame", "last_audio_ms"):
        v = [r[k] for r in rows if r.get(k) is not None]
        if v:
            s[k] = statistics.median(v)
            if len(v) > 1:
                s[k + "_iqr"] = statistics.quantiles(v, n=4)[2] - statistics.quantiles(v, n=4)[0]
    eq = [r["codes_equal_ref"] for r in rows if "codes_equal_ref" in r]
    if eq:
        s["codes_equal_ref"] = f"{sum(eq)}/{len(eq)}"
    return s


def main():
    tts = load(os.environ["MODEL_DIR"])
    res, ref_codes = {}, {}
    for rnd in range(ROUNDS):
        install_path(tts, MODE)
        for v in VARIANTS:
            undo = apply_variant(tts, v)
            runner = StreamingRunner(tts, first_chunk=1, chunk=16, lag=LAG, overlap=True, first_serial=True,
                                     snake=os.environ.get("ARCH_SNAKE", "compile")).install()
            gen = tts.model.fast_generator
            eng = getattr(getattr(gen, "_g", None), "engine", None)
            try:
                for case in CASES:                                      # warm-up: graphs for this state, 2x for prefix hits
                    for _ in range(2):
                        one(tts, runner, TEXTS[case], 0)
                for case in CASES:
                    rows = []
                    for i in range(TRIALS):
                        seed = 100 + i
                        codes, row = one(tts, runner, TEXTS[case], seed)
                        key = (case, seed)
                        if v == "base":
                            ref_codes[key] = codes.cpu()
                        elif key in ref_codes:
                            row["codes_equal_ref"] = bool(torch.equal(codes.cpu(), ref_codes[key]))
                        rows.append(row)
                    res.setdefault(f"{v}|{case}", []).extend(rows)
                    s = summarize(rows)
                    print(f"[r{rnd}] {v:16s} {case:6s} L={s['L']:.0f} host_pre={s['host_pre_ms']:.2f} prefill={s['prefill_ms']:.2f} "
                          f"first={s['first_ms']:.2f} TTFA={s['ttfa_ms']:.2f} TTFA_api={s['ttfa_api_ms']:.2f} "
                          f"{'codes==base ' + s['codes_equal_ref'] if 'codes_equal_ref' in s else ''}", flush=True)
                if SWEEP_ON:
                    # new state per variant => graphs are dropped by apply_variant (fresh=True): pass 0 is the cold pass
                    for p in range(3):
                        rows = []
                        for j, item in enumerate(SWEEP):
                            seed = 200 + j
                            codes, row = one(tts, runner, item, seed)
                            key = ("sweep", j, seed)
                            if v == "base":
                                ref_codes[key] = codes.cpu()
                            elif key in ref_codes:
                                row["codes_equal_ref"] = bool(torch.equal(codes.cpu(), ref_codes[key]))
                            rows.append(row)
                        tag = "sweep_cold" if p == 0 else "sweep_warm"
                        res.setdefault(f"{v}|{tag}", []).extend(rows)
                    s = summarize(res[f"{v}|sweep_warm"][-2 * len(SWEEP):])
                    c = summarize(res[f"{v}|sweep_cold"][-len(SWEEP):])
                    print(f"[r{rnd}] {v:16s} sweep  cold TTFA={c['ttfa_ms']:.2f} (max {max(r['ttfa_ms'] for r in res[f'{v}|sweep_cold'][-len(SWEEP):]):.1f})  "
                          f"warm TTFA={s['ttfa_ms']:.2f} prefill={s['prefill_ms']:.2f} "
                          f"{'codes==base ' + s['codes_equal_ref'] if 'codes_equal_ref' in s else ''}", flush=True)
                if eng is not None:
                    res.setdefault(f"{v}|engine_stats", []).append(dict(eng.stats))
            finally:
                runner.uninstall(); undo()
    summary = {k: summarize(r) for k, r in res.items() if not k.endswith("engine_stats")}
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    json.dump(dict(mode=MODE, variants=VARIANTS, trials=TRIALS, rounds=ROUNDS, nonstream=NONSTREAM, summary=summary,
                   engine_stats={k: v for k, v in res.items() if k.endswith("engine_stats")},
                   rows={k: v for k, v in res.items() if not k.endswith("engine_stats")}), open(OUT, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
