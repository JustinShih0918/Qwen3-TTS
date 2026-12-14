"""Kernel-level profile of the W8 Talker prefill GEMM (w8_prefill.py) vs BF16 cuBLAS, per matrix shape and prompt length.

Talker layer = qkv [4096, 1024], o [1024, 2048], gate/up [6144, 1024], down [1024, 3072]; x 28 layers.
Reports per-shape time, effective weight bandwidth (weight bytes / time) and the 28-layer total, CUDA-event timed over
CUDA-Graph replays of 28 back-to-back calls (distinct weights, so nothing stays in L2 between layers).
usage: python bench_w8_gemm.py [out.json]   env: W8B_M=16,37,77,128,256
"""
import json
import os
import sys

import torch
import torch.nn.functional as TF

from w8_prefill import w8_gemm

SHAPES = {"qkv": (4096, 1024), "o": (1024, 2048), "gu": (6144, 1024), "down": (1024, 3072)}
MS = [int(m) for m in os.environ.get("W8B_M", "16,37,77,128,256").split(",")]
NL = 28


def timed_graph(fn, reps=50):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(5):
        g.replay()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        a.record()
        g.replay()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    ts.sort()
    return ts[len(ts) // 2]


@torch.inference_mode()
def main():
    torch.manual_seed(0)
    res = {}
    for name, (N, K) in SHAPES.items():
        wb = [torch.randn(N, K, device="cuda").bfloat16() for _ in range(NL)]
        q = [torch.randint(-127, 128, (N, K), device="cuda", dtype=torch.int8) for _ in range(NL)]
        sc = [torch.rand(N, device="cuda") * 1e-3 for _ in range(NL)]
        for M in MS:
            x = torch.randn(M, K, device="cuda").bfloat16()
            tb = timed_graph(lambda: [TF.linear(x, w) for w in wb]) / NL
            t8 = timed_graph(lambda: [w8_gemm(x, qi, si) for qi, si in zip(q, sc)]) / NL
            r = dict(N=N, K=K, M=M, bf16_us=tb * 1e3, w8_us=t8 * 1e3, speedup=tb / t8,
                     bf16_GBs=N * K * 2 / (tb * 1e-3) / 1e9, w8_GBs=N * K / (t8 * 1e-3) / 1e9)
            res[f"{name}|M{M}"] = r
            print(f"{name:5s} [{N:5d},{K:5d}] M={M:4d}  bf16 {r['bf16_us']:7.1f} us ({r['bf16_GBs']:5.0f} GB/s)  "
                  f"w8 {r['w8_us']:7.1f} us ({r['w8_GBs']:5.0f} GB/s)  x{r['speedup']:.2f}", flush=True)
        del wb, q, sc
    print("\n28-layer Talker GEMM total (ms):")
    for M in MS:
        tb = sum(res[f"{n}|M{M}"]["bf16_us"] for n in SHAPES) * NL / 1e3
        t8 = sum(res[f"{n}|M{M}"]["w8_us"] for n in SHAPES) * NL / 1e3
        res[f"total|M{M}"] = dict(bf16_ms=tb, w8_ms=t8, saved_ms=tb - t8)
        print(f"  M={M:4d}  bf16 {tb:.3f}  w8 {t8:.3f}  saved {tb - t8:.3f}", flush=True)
    if len(sys.argv) > 1:
        json.dump(dict(gpu=torch.cuda.get_device_name(), results=res), open(sys.argv[1], "w"), indent=1)


if __name__ == "__main__":
    main()
