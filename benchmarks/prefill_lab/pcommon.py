# coding=utf-8
"""Shared helpers for the GPU scripts of prefill_lab (same conventions as arch_lab/bench_stream_e2e.py)."""
import os

import torch

from labbase import load, configure, TEXTS as _TEXTS

TEXTS = dict(_TEXTS)
TEXTS["long"] = ("Parallel programming is the art of splitting a problem into pieces that can run at the same time. "
                 "On a modern GPU, thousands of threads execute together, but only if the work is large enough "
                 "to keep them busy. When each step is tiny, the cost of launching kernels and running Python "
                 "dominates, and the expensive hardware sits idle waiting for instructions.", "English", "Ryan")
# prompt-length sweep: 12 different sentences (7 .. ~90 text tokens), so every request has a new prompt length
SWEEP_TEXTS = [
    "Hello there.",
    "She said she would be here by noon.",
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "Please remember to turn off the lights before you leave the office tonight.",
    "Parallel programming is the art of splitting a problem into pieces that can run at the same time.",
    "On a modern GPU, thousands of threads execute together, but only if the work is large enough to keep them busy.",
    "When each step is tiny, the cost of launching kernels and running Python dominates, and the expensive hardware sits idle.",
    "Latency matters most for the first packet: a listener perceives the delay before the voice starts, not the total time.",
    "The weather forecast for tomorrow predicts light rain in the morning, clearing up by the afternoon, with a gentle breeze from the west.",
    "In the quiet hours before dawn, the city seemed to hold its breath, and even the distant trains sounded softer than they ever did during the day.",
    "A good benchmark isolates exactly one change at a time, repeats it enough times to see the noise, and reports the spread together with the median.",
    "Although the engineers had warned that the schedule was optimistic, the team pressed on, and by the end of the quarter the first prototype was running on real hardware in the lab.",
]
SWEEP = [(t, "English", "Ryan") for t in SWEEP_TEXTS]


def install_path(tts, mode):
    """mode = fast | koptT:KOPT_... | fusedT (arch_lab convention; kopt_lab + cp_reuse_lab on PYTHONPATH)."""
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


def gen_kwargs(tts, item, n=None, nonstream=True, greedy=False):
    text, lang, spk = item
    ids = tts._tokenize_texts([tts._build_assistant_text(text)])
    kw = tts._merge_generate_kwargs(max_new_tokens=(n or 2048))
    if greedy:
        kw.update(do_sample=False, subtalker_dosample=False)
    return dict(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=nonstream, **kw)


# the kopt mode used by every arch_lab / batch_lab measurement
KOPT = ("koptT:KOPT_GEMV=v128;KOPT_NW=8;KOPT_PDL=1;KOPT_SAMPLE=cuda;KOPT_STEP0=1;KOPT_TC=1")


def variant_spec(v: str):
    """'base' | 'fp' | 'fp+e' | 'fp+g0' | 'fp+g16+pre' | 'fp+g16+pre+tok': host builder (fp), engine (e = eager engine,
    gN = CUDA Graph with bucket N, 0 = exact length), prefix-KV reuse (pre), tokenizer cache (tok), W8 dequant-GEMM for the
    Talker prefill (w8, needs a ...+T8 quant config: w8_prefill.py)."""
    parts = v.split("+")
    spec = dict(fp="fp" in parts or any(p.startswith("g") or p == "e" for p in parts), engine=None, bucket=0,
                prefix="pre" in parts, tok="tok" in parts, w8="w8" in parts)
    for p in parts:
        if p == "e":
            spec["engine"] = "eager"
        elif p.startswith("g") and p[1:].isdigit():
            spec["engine"], spec["bucket"] = "graph", int(p[1:])
    assert spec["engine"] or not spec["prefix"], "pre needs an engine (e or gN)"
    return spec


def apply_variant(tts, v, snake_runner=None):
    """Install the variant on top of whatever path is installed. Returns an undo callable."""
    import fast_prompt as FP
    import prefill_graph as PG
    spec = variant_spec(v)
    undo = []
    if spec["fp"]:
        FP.install(tts, tok_cache=256 if spec["tok"] else 0)
        undo.append(lambda: FP.uninstall(tts))
    if spec["w8"]:  # before the prefill graph capture, so the graph records the W8 GEMMs
        import w8_prefill as W8
        n8 = W8.install(tts)
        print(f"[w8_prefill] {n8} Talker W8 matrices on the int8 GEMM", flush=True)
        assert n8 > 0, "w8 variant needs a W8 Talker (…+T8 quant config)"
        undo.append(W8.uninstall)
    if spec["engine"]:
        PG.install(tts, mode=spec["engine"], bucket=spec["bucket"], prefix=spec["prefix"])
        undo.append(lambda: PG.uninstall(tts))
    return lambda: [f() for f in reversed(undo)]
