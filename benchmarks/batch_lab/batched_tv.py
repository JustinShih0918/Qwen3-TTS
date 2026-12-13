"""Teacher-forced quality of the batched path vs BF16, on the held-out quant_lab EVAL prompts.

usage: python batched_tv.py <out.json> [mode ...]        (default: bs bs-kv:BS_W8=kv)

The 6 EVAL prompts (3 en, 3 zh) are decoded as ONE batch (B = 6, rows of different prompt lengths and frame counts) under
teacher forcing with BF16 codes; the per-step logits of the Talker and of all 15 CP heads are compared with the BF16 batch run
(same B, eager) through quant_lab teacher_metrics.compare (TV, KL, argmax agreement; padded frames masked by length).
The same mode is also evaluated as 6 separate B = 1 runs (BS_B1=1) to show that batching itself changes nothing beyond the
kernel choice: expected tv(batch) == tv(6 x B=1) up to float noise. Reference numbers for kopt B = 1 come from
kopt_lab/kopt_tv.py (CP tv_mean 0.4176 on the RTN codes, kopt README).
"""
import json
import os
import sys

import torch

import bcommon as BC
from labbase import gen_codes
from qlab import EVAL, MAXTOK
from teacher_metrics import compare

out = sys.argv[1]
modes = sys.argv[2:] or ["bs", "bs-kv:BS_W8=kv"]
tts = BC.load(os.environ["MODEL_DIR"])
eos = tts.model.config.talker_config.codec_eos_token_id


def forced(texts, langs, spks, force):
    g = tts.model.fast_generator
    g.debug_force, g.debug_log, g._dbg_tok, g._dbg_frame = force, dict(talker=[], cp=[]), 0, 0
    try:
        gen_codes(tts, texts, langs, spks, max_new_tokens=force["tok"].shape[1])
        return g.debug_log
    finally:
        g.debug_force = None


def summ(r):
    return dict(cp_tv=r["cp"]["tv_mean"], cp_argmax=r["cp"]["argmax_agree"], talker_tv=r["talker"]["tv_mean"],
                talker_argmax=r["talker"]["argmax_agree"], cp_tv_p99_max=r["cp"]["tv_p99"])


with torch.inference_mode():
    texts, langs, spks = [e[0] for e in EVAL], [e[1] for e in EVAL], [e[2] for e in EVAL]
    BC.install_mode(tts, "bf16", backend="fast-eager-triton")
    codes, _ = gen_codes(tts, texts, langs, spks, max_new_tokens=MAXTOK)       # BF16 batch, greedy: the forced codes
    lengths = [len(c) for c in codes]
    Fm = max(lengths); B = len(texts)
    tok = torch.full((B, Fm + 1), eos, dtype=torch.long, device="cuda"); cp = torch.zeros((B, Fm, 15), dtype=torch.long, device="cuda")
    for b, c in enumerate(codes):
        tok[b, :len(c)] = c[:, 0]; cp[b, :len(c)] = c[:, 1:]
    force = dict(tok=tok, cp=cp)
    ref = forced(texts, langs, spks, force)
    ref1 = [forced([texts[b]], [langs[b]], [spks[b]], dict(tok=tok[b:b + 1, :lengths[b] + 1], cp=cp[b:b + 1, :lengths[b]])) for b in range(B)]
    res = dict(lengths=lengths)
    for m in modes:
        BC.install_mode(tts, m, backend="fast-eager-triton")
        r = compare(ref, forced(texts, langs, spks, force), lengths)
        res[m + " | batch B=6"] = summ(r)
        name, env = BC.parse_mode(m)
        BC.install_mode(tts, f"{name}:" + ";".join([f"{k}={v}" for k, v in {**env, 'BS_B1': '1'}.items()]), backend="fast-eager-triton")
        per = [compare(ref1[b], forced([texts[b]], [langs[b]], [spks[b]], dict(tok=tok[b:b + 1, :lengths[b] + 1], cp=cp[b:b + 1, :lengths[b]])),
                       [lengths[b]]) for b in range(B)]
        w = [l for l in lengths]
        res[m + " | 6 x B=1"] = {k: sum(wi * summ(p)[k] for wi, p in zip(w, per)) / sum(w) for k in ("cp_tv", "cp_argmax", "talker_tv", "talker_argmax")}
        print(m, json.dumps(res[m + " | batch B=6"]), json.dumps(res[m + " | 6 x B=1"]), flush=True)
json.dump(res, open(out, "w"), indent=1)
