# coding=utf-8
"""Teacher-forced numerical comparison: fast path vs the original HF implementation.

Greedy-decoding comparisons are not a usable correctness test for this model: even swapping HF's
own attention kernel (flash_attention_2 -> sdpa) changes the greedy output after ~5 frames, because
bf16 rounding noise flips near-tied argmaxes and the error then compounds.

Instead we *force* every implementation to consume the same token history (the HF-FA2 greedy
output) and compare the logits each produces at every step: talker codebook-0 logits (after
repetition penalty / suppression) and the 15 code-predictor logits per frame. Errors cannot
compound, so this isolates per-step numerical error. HF-SDPA vs HF-FA2 gives the noise floor.

Usage: python benchmarks/check_teacher_forced.py
"""
import functools
import json
import os
import sys

import torch
from transformers import LogitsProcessor, LogitsProcessorList

sys.path.insert(0, os.path.dirname(__file__))
from bench_e2e import TEXTS  # noqa: E402
from check_correctness import gen_codes  # noqa: E402
from common import configure, load  # noqa: E402


class _Force(LogitsProcessor):
    def __init__(self, forced_fn, log):
        self.forced_fn, self.log = forced_fn, log

    def __call__(self, input_ids, scores):
        self.log.append(scores.float().clone())
        forced = self.forced_fn(input_ids.shape[1])  # [B]
        out = torch.full_like(scores, float("-inf"))
        out.scatter_(1, forced.view(-1, 1), 0.0)
        return out


def run_hf_forced(tts, inputs, force):
    m = tts.model
    log = dict(talker=[], cp=[])
    frame = [0]
    orig_t, orig_c = m.talker.generate, m.talker.code_predictor.generate

    def cp_gen(*a, **kw):
        f = frame[0]
        frame[0] += 1
        kw["logits_processor"] = LogitsProcessorList([_Force(lambda j: force["cp"][:, f, j], log["cp"])])
        return orig_c(*a, **kw)

    m.talker.generate = functools.partial(
        orig_t, logits_processor=LogitsProcessorList([_Force(lambda i: force["tok"][:, i], log["talker"])]))
    m.talker.code_predictor.generate = cp_gen
    try:
        gen_codes(tts, *inputs, max_new_tokens=force["tok"].shape[1])
    finally:
        m.talker.generate, m.talker.code_predictor.generate = orig_t, orig_c
    return log


def run_fast_forced(tts, inputs, force):
    g = tts.model.fast_generator
    g.debug_force, g.debug_log, g._dbg_tok, g._dbg_frame = force, dict(talker=[], cp=[]), 0, 0
    try:
        gen_codes(tts, *inputs, max_new_tokens=force["tok"].shape[1])
        return g.debug_log
    finally:
        g.debug_force = None


def _sampling_dist(logits, temperature=0.9, top_k=50):
    """The distribution actually sampled from (default generation config)."""
    l = logits / temperature
    kth = torch.topk(l, top_k, dim=-1).values[..., -1:]
    return l.masked_fill(l < kth, float("-inf")).softmax(-1)


def compare(ref, out):
    """Per-step stats: max |logit diff|, argmax agreement, and divergence between the actual
    sampling distributions: KL(p_ref || p_impl) on the full tempered softmax and total-variation
    distance on the top-k sampling distribution (TV = max probability that one sample differs)."""
    res = {}
    for k in ("talker", "cp"):
        a, b = torch.stack(ref[k]), torch.stack(out[k])  # [steps, B, V]
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        fin = torch.isfinite(a) & torch.isfinite(b)
        d = (a - b).abs().where(fin, torch.zeros_like(a))
        scale = a.where(fin, torch.zeros_like(a)).abs().amax()
        res[k] = dict(
            steps=n,
            max_abs=d.amax().item(),
            mean_abs=(d.sum() / fin.sum()).item(),
            rel=(d.amax() / scale).item(),
            argmax_agree=(a.argmax(-1) == b.argmax(-1)).float().mean().item(),
        )
        la, lb = (a / 0.9).log_softmax(-1), (b / 0.9).log_softmax(-1)
        pa = la.exp()
        kl = (pa * (la - lb)).nan_to_num(0.0).sum(-1)  # -inf*0 for suppressed tokens -> 0
        tv = 0.5 * (_sampling_dist(a) - _sampling_dist(b)).abs().sum(-1)
        res[k].update(kl_mean=kl.mean().item(), tv_mean=tv.mean().item(), tv_p99=tv.flatten().quantile(0.99).item())
    return res


def _set_attn(tts, impl):
    for mod in tts.model.modules():
        if hasattr(mod, "config") and hasattr(mod.config, "_attn_implementation"):
            mod.config._attn_implementation = impl


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-attn", default="flash_attention_2",
                    help="HF attention of the reference run (AMD: sdpa, flash-attn is not available)")
    ap.add_argument("--floor-attn", default="sdpa",
                    help="HF attention of the noise-floor run (AMD: eager)")
    ap.add_argument("--impls", default="fast-eager,fast-eager-triton",
                    help="fast-path modes to compare, optionally with @attn (see benchmarks/common.py)")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results", "teacher_forced.json"))
    args = ap.parse_args()
    tts = load(attn=args.ref_attn)
    eos = tts.model.config.talker_config.codec_eos_token_id
    cases = {
        "short": ([TEXTS["short"][0]], ["English"], ["Ryan"]),
        "medium": ([TEXTS["medium"][0]], ["Chinese"], ["Vivian"]),
        "batch2": ([TEXTS["short"][0], TEXTS["medium"][0]], ["English", "Chinese"], ["Ryan", "Vivian"]),
    }
    floor_name = f"hf-{args.floor_attn}(noise floor)"
    impls = [floor_name] + args.impls.split(",")
    print(f"{'case':7s} {'impl':22s} | {'talker max|d|':>13s} {'argmax':>7s} {'KL':>9s} {'TV':>7s} {'TVp99':>7s} | "
          f"{'cp max|d|':>9s} {'argmax':>7s} {'KL':>9s} {'TV':>7s} {'TVp99':>7s}")
    results = {}
    for name, inputs in cases.items():
        configure(tts, "hf")
        codes, _ = gen_codes(tts, *inputs, max_new_tokens=300)
        F = max(len(c) for c in codes)
        B = len(codes)
        tok = torch.full((B, F + 1), eos, dtype=torch.long, device="cuda")
        cp = torch.zeros((B, F, 15), dtype=torch.long, device="cuda")
        for b, c in enumerate(codes):
            tok[b, : len(c)] = c[:, 0]
            cp[b, : len(c)] = c[:, 1:]
        force = dict(tok=tok, cp=cp)
        ref = run_hf_forced(tts, inputs, force)
        for impl in impls:
            if impl == floor_name:
                _set_attn(tts, args.floor_attn)
                out = run_hf_forced(tts, inputs, force)
                _set_attn(tts, args.ref_attn)
            else:
                configure(tts, impl)
                out = run_fast_forced(tts, inputs, force)
                configure(tts, "hf")
            r = compare(ref, out)
            t, c = r["talker"], r["cp"]
            print(f"{name:7s} {impl:22s} | {t['max_abs']:13.4f} {t['argmax_agree']:7.4f} {t['kl_mean']:9.2e} "
                  f"{t['tv_mean']:7.4f} {t['tv_p99']:7.4f} | {c['max_abs']:9.4f} {c['argmax_agree']:7.4f} "
                  f"{c['kl_mean']:9.2e} {c['tv_mean']:7.4f} {c['tv_p99']:7.4f}")
            results.setdefault(name, {})[impl] = r

    with open(args.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
