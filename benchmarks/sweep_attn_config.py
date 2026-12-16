"""Decode-attention launch configs (BLOCK_N, num_warps, splits) at the code-predictor and talker shapes, timed under
graph replay, checked against the default config's output. The kernel used to ship one config (BLOCK_N=64,
num_warps=4) tuned for the talker's long cache, though the code predictor calls it 75x per frame on 2..17 keys; this
sweep picked the per-capacity configs in attn_backends._launch_cfg / _num_splits.

Usage: python benchmarks/sweep_attn_config.py [out.json]
"""
import itertools, json, sys

import torch
import triton

from qwen_tts.core.models import attn_backends as A

A.TUNED = False  # "default" below = the earlier single config (BLOCK_N 64, 4 warps, cdiv(L, 256) splits)
dev, dt = "cuda", torch.bfloat16
NH, NKV, HD = 16, 8, 128
G = NH // NKV


def launch(q, kc, vc, k, v, sl, BLOCK_N, num_warps, nsplit):
    B, S = q.shape[0], q.shape[1]
    o = torch.empty_like(q)
    BLOCK_M = max(16, triton.next_power_of_2(G * S))
    if nsplit > 1:
        mbuf = torch.empty(B * NKV * nsplit * BLOCK_M, device=dev, dtype=torch.float32)
        lbuf = torch.empty_like(mbuf)
        obuf = torch.empty(B * NKV * nsplit * BLOCK_M * HD, device=dev, dtype=torch.float32)
    else:
        mbuf = lbuf = obuf = o
    A._decode_attn_kernel[(B * NKV, nsplit)](
        q, kc, vc, k, v, sl, o, mbuf, lbuf, obuf,
        q.stride(0), q.stride(1), q.stride(2), kc.stride(0), kc.stride(1), kc.stride(2),
        o.stride(0), o.stride(1), o.stride(2),
        k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
        S, NKV, (1.0 / HD**0.5) * 1.4426950408889634, q, q, q, q, 0.0,
        G=G, HD=HD, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, NSPLIT=nsplit, SB=max(16, triton.next_power_of_2(S)),
        QKNORM=False, num_warps=num_warps)
    if nsplit > 1:
        A._combine_kernel[(B * NKV,)](mbuf, lbuf, obuf, o, o.stride(0), o.stride(1), o.stride(2), S, NKV,
                                      G=G, HD=HD, BLOCK_M=BLOCK_M, NSPLIT=nsplit, num_warps=4)
    return o


def graph_time(fn, reps=100, replays=20):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s), torch.cuda.graph(g, stream=s):
        for _ in range(reps):
            fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(replays):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / reps)
    return sorted(ts)[len(ts) // 2]


SHAPES = {  # name: (S, L, seqlen, split options)
    "cp_S2_L17_sl0": (2, 17, 0, [1]),
    "cp_S1_L17_sl5": (1, 17, 5, [1]),
    "cp_S1_L17_sl15": (1, 17, 15, [1]),
    "talker_S1_L2304_sl300": (1, 2304, 300, [1, 2, 4, 9, 16]),
    "talker_S1_L2304_sl1500": (1, 2304, 1500, [1, 4, 9, 16]),
}
res = {}
for name, (S, L, slv, splits) in SHAPES.items():
    torch.manual_seed(0)
    kc0 = torch.randn(1, NKV, L, HD, device=dev, dtype=dt)
    vc0 = torch.randn(1, NKV, L, HD, device=dev, dtype=dt)
    q = torch.randn(1, S, NH, HD, device=dev, dtype=dt)
    k = torch.randn(1, S, NKV, HD, device=dev, dtype=dt)
    v = torch.randn(1, S, NKV, HD, device=dev, dtype=dt)
    sl = torch.tensor([slv], device=dev, dtype=torch.int32)
    ref = launch(q, kc0.clone(), vc0.clone(), k, v, sl, 64, 4, A._num_splits(L)).float()
    rows = []
    for bn, nw, ns in itertools.product([16, 32, 64, 128], [1, 2, 4, 8], splits):
        kc, vc = kc0.clone(), vc0.clone()
        try:
            out = launch(q, kc, vc, k, v, sl, bn, nw, ns)
            err = (out.float() - ref).abs().max().item()
            us = graph_time(lambda: launch(q, kc, vc, k, v, sl, bn, nw, ns))
        except Exception as e:  # noqa: BLE001  (e.g. out of shared memory / registers)
            rows.append({"BLOCK_N": bn, "num_warps": nw, "nsplit": ns, "error": repr(e)[:120]})
            continue
        rows.append({"BLOCK_N": bn, "num_warps": nw, "nsplit": ns, "us": us, "max_err": err})
    ok = sorted([r for r in rows if "us" in r and r["max_err"] < 2e-2], key=lambda r: r["us"])
    default = next(r for r in rows if r["BLOCK_N"] == 64 and r["num_warps"] == 4 and r["nsplit"] == A._num_splits(L))
    res[name] = {"default": default, "best5": ok[:5], "all": rows}
    print(f"{name}: default {default.get('us', 0):.2f} us | best " +
          ", ".join(f"bn{r['BLOCK_N']}/w{r['num_warps']}/s{r['nsplit']} {r['us']:.2f}" for r in ok[:5]))
if len(sys.argv) > 1:
    json.dump(res, open(sys.argv[1], "w"), indent=1)
