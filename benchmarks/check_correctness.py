# coding=utf-8
"""Correctness check: fast path vs the original HF path.

Greedy decoding (do_sample=False for both talker and code predictor): compare generated codec
tokens frame-by-frame and the talker hidden states over the identical prefix. Single requests and a
mixed-length batch (exercises left-padding / per-sequence KV-cache handling).

Usage: python benchmarks/check_correctness.py [--modes fast-eager,fast]
"""
import argparse
import sys
import os

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import configure, load  # noqa: E402
from bench_e2e import TEXTS  # noqa: E402


def gen_codes(tts, text, lang, spk, batch=1, max_new_tokens=300):
    ids = tts._tokenize_texts([tts._build_assistant_text(t) for t in text])
    kw = tts._merge_generate_kwargs(max_new_tokens=max_new_tokens)
    kw.update(do_sample=False, subtalker_dosample=False)
    codes, hid = tts.model.generate(input_ids=ids, instruct_ids=[None] * len(text), languages=lang,
                                    speakers=spk, non_streaming_mode=True, **kw)
    return codes, hid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="fast-eager,fast-eager-triton,fast-graph,fast")
    ap.add_argument("--max-new-tokens", type=int, default=300)
    args = ap.parse_args()
    tts = load()

    cases = [TEXTS["short"], TEXTS["medium"]]
    batch_case = ([TEXTS["short"][0], TEXTS["medium"][0]], ["English", "Chinese"], ["Ryan", "Vivian"])

    configure(tts, "hf")
    ref = {}
    for i, (t, l, s) in enumerate(cases):
        ref[i] = gen_codes(tts, [t], [l], [s], max_new_tokens=args.max_new_tokens)
    ref["batch"] = gen_codes(tts, *batch_case, max_new_tokens=args.max_new_tokens)

    ok = True
    for mode in args.modes.split(","):
        configure(tts, mode)
        for key in list(range(len(cases))) + ["batch"]:
            if key == "batch":
                out = gen_codes(tts, *batch_case, max_new_tokens=args.max_new_tokens)
            else:
                t, l, s = cases[key]
                out = gen_codes(tts, [t], [l], [s], max_new_tokens=args.max_new_tokens)
            for b, (rc, fc) in enumerate(zip(ref[key][0], out[0])):
                n = min(len(rc), len(fc))
                eq = (rc[:n] == fc[:n]).all(-1)
                first_div = int((~eq).nonzero()[0]) if (~eq).any() else n
                cb0 = (rc[:n, 0] == fc[:n, 0]).float().mean().item()
                allc = (rc[:n] == fc[:n]).float().mean().item()
                h = torch.nn.functional.cosine_similarity(
                    ref[key][1][b][:first_div].float(), out[1][b][:first_div].float(), dim=-1).min().item() \
                    if first_div > 0 else float("nan")
                status = "EXACT" if (len(rc) == len(fc) and first_div == n) else "diverged"
                print(f"[{mode:18s}] case={key!s:5s} b={b} len ref/fast={len(rc)}/{len(fc)} "
                      f"identical-prefix={first_div} frames, token agreement cb0={cb0:.3f} all={allc:.3f}, "
                      f"hidden cos(min, prefix)={h:.5f} -> {status}")
                ok &= first_div >= min(n, 20)
    print("PASS" if ok else "CHECK DIVERGENCE")


if __name__ == "__main__":
    main()
