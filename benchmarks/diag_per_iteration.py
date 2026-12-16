"""Why is the default quant (cp4qad+h8+T8r) on the medium clip ~0.6 ms/frame slower than long with the tuned attention
config? Per-iteration talker time / frames for medium and long, sampled and greedy, in one process.
Run once with QWEN_TTS_ATTN_TUNED=1 and once with =0.
Usage: python benchmarks/diag_per_iteration.py <mode>   (output for 2026-12-16: results/rx9070/per_iteration_T8r_rx9070_20261216.txt)"""
import sys

import torch

sys.path.insert(0, "benchmarks")
from bench_e2e import TEXTS, run_once  # noqa: E402
from common import configure, load  # noqa: E402

mode = sys.argv[1]
tts = configure(load(attn="sdpa"), mode)
torch.manual_seed(0)
run_once(tts, *TEXTS["short"], 1, tts._merge_generate_kwargs())  # warmup / capture
for greedy in (False, True):
    kw = tts._merge_generate_kwargs()
    if greedy:
        kw.update(do_sample=False, subtalker_dosample=False)
    for case in ("medium", "long"):
        out = []
        for it in range(5):
            torch.manual_seed(it)
            r, *_ = run_once(tts, *TEXTS[case], 1, kw)
            out.append(f"{r['talker'] / r['frames'][0] * 1000:.2f}ms/{r['frames'][0]}f")
        print(f"{'greedy' if greedy else 'sampled'} {case:6s} " + " ".join(out), flush=True)
