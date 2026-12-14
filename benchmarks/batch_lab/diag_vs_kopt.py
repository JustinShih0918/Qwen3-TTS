"""Where does bserve (B = 1 through the batched kernels) stop being bit-identical to kopt? Teacher-forced localisation.

usage: python diag_vs_kopt.py <out.json>        env: DG_FRAMES=40
Why: with sampling, ONE flipped near-tie makes the rest of a sequence a different draw, so the e2e "codes agree" number cannot say
where the paths differ (test_bserve_gpu e2e: bs W8=kv vs kopt first mismatch at frame 10 although every kernel is bit-exact in
isolation). Here both paths are forced onto the SAME codes (taken from a kopt free run), so there is no cascade, and the logits
of every CP step (frame f, step j = 0..14) and of every Talker step are compared bit for bit.
Controls: kopt vs kopt again (run-to-run determinism), bs vs bs again.
Output per variant: number of bit-identical CP / Talker logits rows, the first differing (frame, step), max abs difference,
and a histogram of differing rows per CP step j (step 0 = the 2-token prefill chain, j >= 1 = decode chain) and per Talker step.
Reading: only step 0 differs -> step-0 chain / head0 (token layout, kv_gemv2 vs kvb BM = 2, cp_attn_pre); only j >= 1 -> decode
chain; Talker differs -> Talker chain (talkb_attn / final norm / head); nothing differs but e2e codes do -> sampler / host side.
"""
import json
import os
import sys
from collections import Counter

import torch

import bcommon as BC

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/diag_vs_kopt.json"
FRAMES = int(os.environ.get("DG_FRAMES", 40))
tts = BC.load(os.environ["MODEL_DIR"])
eos = tts.model.config.talker_config.codec_eos_token_id


def forced_run(force, mode):
    g = BC.install_mode(tts, mode, backend="fast-eager-triton")
    g.debug_force, g.debug_log, g._dbg_tok, g._dbg_frame = force, dict(talker=[], cp=[]), 0, 0
    try:
        BC.timed(tts, BC.gen_args(tts, FRAMES, 1), seed=123)
        return g.debug_log
    finally:
        g.debug_force = None


def same(a, b):
    return torch.equal(a.float().flatten(), b.float().flatten())


def maxdiff(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    m = torch.isfinite(a) & torch.isfinite(b)
    return float((a[m] - b[m]).abs().max()) if m.any() else 0.0


def compare(ref, got):
    res = {}
    for key in ("cp", "talker"):
        r, q = ref[key], got[key]
        n = min(len(r), len(q))
        bad = [i for i in range(n) if not same(r[i], q[i])]
        d = dict(total=n, exact=n - len(bad), len_ref=len(r), len_got=len(q))
        if bad:
            i = bad[0]
            d["first_diff"] = dict(index=i, frame=i // 15 if key == "cp" else i, step=i % 15 if key == "cp" else None,
                                   max_abs_diff=maxdiff(r[i], q[i]), max_abs_diff_overall=max(maxdiff(r[k], q[k]) for k in bad))
            if key == "cp":
                d["differing_per_step"] = dict(sorted(Counter(i % 15 for i in bad).items()))
                d["differing_per_frame"] = dict(sorted(Counter(i // 15 for i in bad).items()))
            else:
                d["differing_steps"] = bad[:40]
        res[key] = d
    return res


with torch.inference_mode():
    BC.install_mode(tts, "bsk")
    _, ck = BC.timed(tts, BC.gen_args(tts, FRAMES, 1), seed=123)                  # free kopt run: the codes to force
    c = ck[0]
    n = len(c)
    tok = torch.full((1, n + 1), eos, dtype=torch.long, device="cuda"); tok[0, :n] = c[:, 0]
    force = dict(tok=tok, cp=c[:, 1:].unsqueeze(0).contiguous().clone())
    ref = forced_run(force, "bsk")
    res = dict(frames=n, gpu=torch.cuda.get_device_name(), variants={})
    res["variants"]["control kopt again"] = compare(ref, forced_run(force, "bsk"))
    for tag, mode in (("bs W8=kv", "bs:BS_B1=1;BS_W8=kv"), ("bs default (tc8b)", "bs:BS_B1=1"),
                      ("bs W8=kv again", "bs:BS_B1=1;BS_W8=kv")):
        res["variants"][tag] = compare(ref, forced_run(force, mode))
    for k, v in res["variants"].items():
        print(k, json.dumps(v))
    json.dump(res, open(OUT, "w"), indent=1)
