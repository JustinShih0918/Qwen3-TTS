"""Per-call GPU time of the fused vs unfused kernels under graph replay (the `fast` path replays a HIP graph per
frame), plus the cost of an empty graph node. Answers: why does folding q/k norm + RoPE into the decode attention
kernel (QWEN_TTS_FUSE_QK=1) make the e2e frame slower, where does folding add + RMSNorm into the packed GEMV
(qgemv_norm) pay off, and what does one removed kernel save? Attention is timed with QWEN_TTS_ATTN_TUNED as set.

Usage: python benchmarks/microbench_fused_kernels.py [out.json]
"""
import json, sys

import torch
import triton
import triton.language as tl

from qwen_tts.core.models import attn_backends as A  # noqa: E402
from qwen_tts.core.models import fast_kernels as K  # noqa: E402
from qwen_tts.core.models import gemv_kernels as GK  # noqa: E402

dev, dt = "cuda", torch.bfloat16


def _qw(N, K, bits, group=64, max_rows=1, seed=0):
    """Random packed weight, symmetric absmax RTN (same as tests/test_quant_gemv.py)."""
    torch.manual_seed(seed)
    w = (torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16)
    qmax = 2 ** (bits - 1) - 1
    g = K if bits == 8 else group
    Gw = w.float().view(N, K // g, g)
    s = (Gw.abs().amax(-1) / qmax).clamp_min(1e-12)
    codes = (Gw / s[..., None]).round().clamp(-qmax, qmax).to(torch.int8).view(N, K)
    s = s[:, 0] if bits == 8 else s
    return w, GK.QWeight(w, codes, s, group if bits == 4 else 0, max_rows=max_rows)


NH, NKV, HD = 16, 8, 128
REPS, REPLAYS = 100, 20
res = {}


def graph_time(fn, reps=REPS, replays=REPLAYS):
    """us per fn() call: capture reps calls in one graph, replay it, median over replays."""
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        with torch.cuda.graph(g, stream=s):
            for _ in range(reps):
                fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(replays):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / reps)
    ts.sort()
    return ts[len(ts) // 2]


@triton.jit
def _nop_kernel(p):
    pass


# 1. empty graph node
buf = torch.zeros(1, device=dev)
res["empty_triton_node_us"] = graph_time(lambda: _nop_kernel[(1,)](buf))
res["aten_add1_node_us"] = graph_time(lambda: buf.add_(1))

# 2. attention: talker decode (L=2304 slots, 1500 valid) and code predictor (L=17)
for name, (S, L, sl) in {"talker_S1_L2304_sl1500": (1, 2304, 1500), "cp_S1_L17_sl5": (1, 17, 5),
                         "cp_S2_L17_sl0": (2, 17, 0)}.items():
    torch.manual_seed(0)
    kc = torch.randn(1, NKV, L, HD, device=dev, dtype=dt)
    vc = torch.randn(1, NKV, L, HD, device=dev, dtype=dt)
    qkv = torch.randn(1, S, (NH + 2 * NKV) * HD, device=dev, dtype=dt)
    seql = torch.tensor([sl], device=dev, dtype=torch.int32)
    qn = (1 + 0.1 * torch.randn(HD, device=dev)).to(dt)
    kn = (1 + 0.1 * torch.randn(HD, device=dev)).to(dt)
    P = 4096
    inv = 1.0 / (1000000 ** (torch.arange(0, HD, 2, device=dev, dtype=torch.float32) / HD))
    emb = torch.arange(P, device=dev, dtype=torch.float32)[:, None] * inv[None]
    emb = torch.cat([emb, emb], -1)
    cos_t, sin_t = emb.cos().to(dt), emb.sin().to(dt)
    pos = seql.long().view(1, 1) + torch.arange(S, device=dev).view(1, S)

    def views():
        q, k, v = qkv.split([NH * HD, NKV * HD, NKV * HD], dim=-1)
        return q.view(1, S, NH, HD), k.view(1, S, NKV, HD), v.view(1, S, NKV, HD)

    def unfused():
        q, k, v = views()
        c, s_ = cos_t[pos], sin_t[pos]
        q, k = K.qk_norm_rope(q, k, qn, kn, c, s_, 1e-6)
        return A.attn_with_kvcache_triton(q, kc, vc, k, v, seql)

    def unfused_nogather():
        q, k, v = views()
        q, k = K.qk_norm_rope(q, k, qn, kn, cos_t[:S].unsqueeze(0), sin_t[:S].unsqueeze(0), 1e-6)
        return A.attn_with_kvcache_triton(q, kc, vc, k, v, seql)

    def attn_only():
        q, k, v = views()
        return A.attn_with_kvcache_triton(q, kc, vc, k, v, seql)

    def fused():
        q, k, v = views()
        return A.attn_with_kvcache_triton(q, kc, vc, k, v, seql, qk_norm=(qn, kn, cos_t, sin_t, 1e-6))

    for fn in (unfused, unfused_nogather, attn_only, fused):
        res[f"attn_{name}_{fn.__name__}_us"] = graph_time(fn)

# register use of the compiled decode attention variants
try:
    for dev_id, cache in A._decode_attn_kernel.device_caches.items():
        for key, ck in cache[0].items():
            md = ck.metadata
            res.setdefault("attn_kernel_variants", []).append(
                {"n_regs": getattr(ck, "n_regs", None), "n_spills": getattr(ck, "n_spills", None),
                 "QKNORM": "QKNORM" in str(key) and "True" in str(key), "key": str(key)[-200:],
                 "shared": getattr(md, "shared", None)})
except Exception as e:  # noqa: BLE001
    res["attn_kernel_variants_error"] = repr(e)

# 3. GEMV: add_rmsnorm + qgemv vs qgemv_norm (talker/CP shapes, W8 and W4 dot2)
K_, eps = 1024, 1e-6
for bits in (8, 4):
    for silu, N in ((False, 4096), (True, 6144)):
        w, qw = _qw(N, K_, bits, max_rows=2)
        GK.register_quant(qw)
        x = torch.randn(1, 1, K_, device=dev).to(dt)
        r = torch.randn(1, 1, K_, device=dev).to(dt)
        nw = (1 + 0.1 * torch.randn(K_, device=dev)).to(dt)
        gem = GK.qgemv_silu_mul if silu else GK.qgemv
        tag = f"W{bits}_{'gateup_silu' if silu else 'qkv'}_N{N}"
        res[f"gemv_{tag}_sep_us"] = graph_time(lambda: gem(K.add_rmsnorm(x, r, nw, eps)[1], qw))
        res[f"gemv_{tag}_gemv_only_us"] = graph_time(lambda: gem(x, qw))
        res[f"gemv_{tag}_fused_us"] = graph_time(lambda: GK.qgemv_norm(x, r, nw, eps, qw, silu=silu))
        res[f"addrmsnorm_only_us"] = graph_time(lambda: K.add_rmsnorm(x, r, nw, eps))

for k, v in res.items():
    print(f"{k:55s} {v if not isinstance(v, float) else round(v, 2)}")
if len(sys.argv) > 1:
    json.dump(res, open(sys.argv[1], "w"), indent=1, default=str)
