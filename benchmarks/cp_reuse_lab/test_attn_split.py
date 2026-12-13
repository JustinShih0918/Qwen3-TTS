"""attn_split (CUDA) vs flash_attn_with_kvcache + Triton qk_norm_rope on Talker-like long KV; plus per-call time (graph)."""
import ctypes as ct, os, sys, statistics, torch
from qwen_tts.core.models import fast_kernels as K
from flash_attn import flash_attn_with_kvcache
dev = torch.device("cuda:0"); torch.manual_seed(0); torch.zeros(1, device=dev)
NSPLIT, MAXCH, MAXLEN = 8, 512, 1024
from fused_cp import _fn, Launch
drv, fn = _fn(dev, "attn_split", [("K", 1024), ("GROUP", 0), ("NSPLIT", NSPLIT), ("MAXCH", MAXCH)])
inv = 1.0 / (1000000.0 ** (torch.arange(0, 128, 2, device=dev).float() / 128)); fr = torch.arange(MAXLEN, device=dev).float()[:, None] * inv[None]
emb = torch.cat([fr, fr], -1); cosT = emb.cos().bfloat16().contiguous(); sinT = emb.sin().bfloat16().contiguous()
qn = torch.randn(128, device=dev).bfloat16() * 0.5 + 1; kn = torch.randn(128, device=dev).bfloat16() * 0.5 + 1
ws = torch.zeros(8 * NSPLIT * 2 * 130, device=dev); cnt = torch.zeros(8, dtype=torch.int32, device=dev)
def one(n, time=False):
    kA = (torch.randn(1, MAXLEN, 8, 128, device=dev) * 2).bfloat16(); vA = torch.randn_like(kA); kB, vB = kA.clone(), vA.clone()
    qkv = (torch.randn(1, 1, 4096, device=dev) * 2).bfloat16(); out = torch.zeros(2048, dtype=torch.bfloat16, device=dev)
    sl = torch.full((1,), n, dtype=torch.int32, device=dev)
    q, k, v = qkv.clone().split([2048, 1024, 1024], -1)
    q, k = K.qk_norm_rope(q.view(1, 1, 16, 128), k.view(1, 1, 8, 128), qn, kn, cosT[n][None, None], sinT[n][None, None], 1e-6)
    ref = flash_attn_with_kvcache(q, kA, vA, k=k, v=v.view(1, 1, 8, 128), cache_seqlens=sl, causal=True, num_splits=0).view(-1)
    L = Launch(drv, fn, 1, [qkv.view(-1), qn, kn, cosT, sinT, kB, vB, sl, out, ws, cnt, ct.c_float(1e-6), ct.c_float(128 ** -0.5)])
    def go(): drv.cuLaunchKernel(fn, NSPLIT, 8, 1, 128, 1, 1, 0, ct.c_void_p(torch.cuda.current_stream().cuda_stream), L.params, None)
    go(); torch.cuda.synchronize()
    d = (ref.float() - out.float()).abs().max().item(); cos = torch.nn.functional.cosine_similarity(ref.float(), out.float(), dim=0).item()
    kd = (kA[0, n].float() - kB[0, n].float()).abs().max().item()
    res = dict(n=n, maxabs=d, cos=cos, kvdiff=kd)
    if time:
        g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream()
        with torch.cuda.graph(g, stream=s):
            for _ in range(100): go()
        gf = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gf, stream=s):
            for _ in range(100): flash_attn_with_kvcache(q, kA, vA, k=k, v=v.view(1, 1, 8, 128), cache_seqlens=sl, causal=True, num_splits=0)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]; ts = {}
        for nm, gg in (("cuda_us", g), ("flash_us", gf)):
            for _ in range(5): gg.replay()
            ev[0].record(); gg.replay(); ev[1].record(); torch.cuda.synchronize(); ts[nm] = ev[0].elapsed_time(ev[1]) * 10
        res.update(ts)
    return res
for n in (0, 1, 17, 150, 400, 900, 1020):
    print(one(n, time=True), flush=True)
