# coding=utf-8
"""Profile one talker generation with torch.profiler and a coarse stage breakdown.

Outputs:
  * GPU-busy vs wall-clock ratio (how much the GPU is actually working)
  * kernel launch count per generated frame
  * top CPU / CUDA ops
  * chrome trace (open in https://ui.perfetto.dev)
  * time split: talker forward (28 layers) vs code-predictor generate (15 x 5 layers)

Usage:
  python benchmarks/profile_talker.py --trace benchmarks/results/trace_baseline.json
"""
import argparse
import os
import sys
import time
from collections import defaultdict

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, os.path.dirname(__file__))
from common import DEFAULT_MODEL, configure, load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--mode", default="hf")
    ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--trace", default=None)
    ap.add_argument("--attn", default="flash_attention_2")
    args = ap.parse_args()

    tts = configure(load(args.model, args.attn), args.mode)
    m = tts.model
    text = "Parallel programming is the art of splitting a problem into pieces that can run at the same time."
    input_ids = tts._tokenize_texts([tts._build_assistant_text(text)])
    gen_kwargs = tts._merge_generate_kwargs(max_new_tokens=args.max_new_tokens)
    # force fixed length so every run does the same amount of work
    gen_kwargs.update(min_new_tokens=args.max_new_tokens)

    def run():
        return m.generate(input_ids=input_ids, instruct_ids=[None], languages=["English"], speakers=["Ryan"],
                          non_streaming_mode=True, **gen_kwargs)

    # ---- stage timing via hooks ---------------------------------------------------------
    stage = defaultdict(float)
    cnt = defaultdict(int)
    talker = m.talker
    cp = talker.code_predictor

    orig_cp_generate = cp.generate
    orig_talker_model_fwd = talker.model.forward

    def timed(name, fn):
        def wrapper(*a, **kw):
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = fn(*a, **kw)
            torch.cuda.synchronize()
            stage[name] += time.perf_counter() - t
            cnt[name] += 1
            return out
        return wrapper

    run()  # warmup
    run()
    if args.mode != "hf":
        stage.clear()
    cp.generate = timed("code_predictor.generate (15 steps x 5 layers)", orig_cp_generate)
    talker.model.forward = timed("talker.model.forward (28 layers)", orig_talker_model_fwd)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    codes, _ = run()
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    cp.generate = orig_cp_generate
    talker.model.forward = orig_talker_model_fwd
    n = codes[0].shape[0]
    print(f"\n=== Stage breakdown (synchronized, {n} frames, wall {wall*1000:.1f} ms, {wall/n*1000:.2f} ms/frame) ===")
    for k, v in stage.items():
        print(f"  {k:50s} {v*1000:9.1f} ms  ({v/wall*100:5.1f}%)  calls={cnt[k]}  {v/cnt[k]*1000:.2f} ms/call")
    other = wall - sum(stage.values())
    print(f"  {'other (HF generate loop, sampling, glue)':50s} {other*1000:9.1f} ms  ({other/wall*100:5.1f}%)")

    # ---- torch.profiler -----------------------------------------------------------------
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        codes, _ = run()
        torch.cuda.synchronize()
        wall_p = time.perf_counter() - t0
    n = codes[0].shape[0]

    events = prof.key_averages()
    kernels = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
    cuda_total_us = sum(e.device_time for e in kernels)
    launches = sum(e.count for e in events if e.key in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC",
                                                       "cudaGraphLaunch",
                                                       # ROCm/HIP runtime names
                                                       "hipLaunchKernel", "hipModuleLaunchKernel",
                                                       "hipExtModuleLaunchKernel", "hipExtLaunchKernel",
                                                       "hipGraphLaunch"))
    print(f"\n=== torch.profiler ({n} frames) ===")
    print(f"  wall (with profiler overhead): {wall_p*1000:.1f} ms")
    print(f"  sum of GPU kernel time:        {cuda_total_us/1000:.1f} ms  -> GPU busy ~{cuda_total_us/1000/(wall*1000)*100:.1f}% of un-profiled wall")
    print(f"  GPU kernel time per frame:     {cuda_total_us/1000/n:.2f} ms (wall {wall/n*1000:.2f} ms/frame)")
    print(f"  kernels executed:              {len(kernels)}  ({len(kernels)/n:.0f} per frame)")
    print(f"  host launch calls:             {launches}  ({launches/n:.1f} per frame)")
    # group GPU time by kernel family
    fam = defaultdict(float)
    for e in kernels:
        k = e.name
        key = ("gemv/gemm" if any(x in k for x in ("gemv", "gemm", "cutlass", "sm80_xmma", "sm89", "ampere",
                                                    "Cijk_", "wvSplitK", "LLGemm")) else  # + ROCm Tensile/hipBLASLt
               "flash-attn" if "flash" in k else
               "triton:" + k.split("_kernel")[0].lstrip("_") if "kernel" in k and k.startswith("_") else
               "topk/sort" if ("topk" in k.lower() or "sort" in k.lower() or "radix" in k.lower()) else
               "softmax/reduce" if ("softmax" in k.lower() or "reduce" in k.lower()) else
               "elementwise/other")
        fam[key] += e.device_time
    print("  GPU time by kernel family (per frame):")
    for k, v in sorted(fam.items(), key=lambda kv: -kv[1]):
        print(f"    {k:28s} {v/1000/n:7.3f} ms  ({v/cuda_total_us*100:5.1f}%)")
    print(f"  cudaStreamSynchronize / item(): {sum(e.count for e in events if 'Synchronize' in e.key or e.key=='aten::item')} calls")
    print("\nTop ops by self CUDA time:")
    print(events.table(sort_by="self_device_time_total", row_limit=15, max_name_column_width=60))
    print("\nTop ops by self CPU time:")
    print(events.table(sort_by="self_cpu_time_total", row_limit=20, max_name_column_width=60))
    if args.trace:
        prof.export_chrome_trace(args.trace)
        print(f"chrome trace -> {args.trace}")


if __name__ == "__main__":
    main()
