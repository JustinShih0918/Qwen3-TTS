"""Kernel-time breakdown per decode step for each batch size (torch.profiler over CUDA Graph replays).

usage: python prof_batch.py <out.json> [mode]        (mode default bsk; env BP_B=1,2,4,8 BP_FRAMES=60)
Groups kernels by name into: W4 GEMV (tcb/tc/kv), W8 GEMV (tc8b/kvb/kv), attention, sampler, norm, torch/other, and reports
GPU-busy time per step, kernel count per step and the step wall time without the profiler (for the CUPTI overhead caveat,
see arch_lab report §2.2).
"""
import json
import os
import sys
from collections import defaultdict

import torch
from torch.profiler import ProfilerActivity, profile

import bcommon as BC

out = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "bsk"
Bs = [int(x) for x in os.environ.get("BP_B", "1,2,4,8").split(",")]
FR = int(os.environ.get("BP_FRAMES", 60))
GROUPS = [("gemv_tc", ("tcb_gemv", "tc_gemv", "tc8b_gemv")), ("gemv_cuda_core", ("kvb_gemv", "kv_gemv", "cp_gemv")),
          ("attention", ("attn",)), ("sampler", ("sample",)), ("norm", ("rmsnorm",)), ("cublas", ("gemm", "gemv", "cutlass", "sm80", "sm90"))]


def group(name):
    n = name.lower()
    for g, keys in GROUPS:
        if any(k in n for k in keys):
            return g
    return "other"


tts = BC.load(os.environ["MODEL_DIR"])
res = dict(mode=mode, frames=FR, per_B={})
with torch.inference_mode():
    BC.install_mode(tts, mode)
    for B in Bs:
        args = BC.gen_args(tts, FR, B)
        BC.timed(tts, args, 0)
        wall = BC.median([BC.timed(tts, args, 1 + i)[0] for i in range(3)])
        with profile(activities=[ProfilerActivity.CUDA]) as p:
            BC.timed(tts, args, 9)
        agg, cnt = defaultdict(float), defaultdict(int)
        for e in p.key_averages():
            if e.device_type.name != "CUDA" and getattr(e, "self_device_time_total", 0) == 0:
                continue
            t = getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0)
            agg[group(e.key)] += t / 1000 / FR
            cnt[group(e.key)] += e.count / FR
        tot = sum(agg.values())
        res["per_B"][B] = dict(gpu_ms_per_step=round(tot, 4), wall_ms_per_frame_incl_prefill=round(wall * 1000 / FR, 4),
                               ms_per_step={k: round(v, 4) for k, v in sorted(agg.items(), key=lambda x: -x[1])},
                               kernels_per_step={k: round(v, 1) for k, v in cnt.items()})
        print(B, json.dumps(res["per_B"][B]), flush=True)
json.dump(res, open(out, "w"), indent=1)
