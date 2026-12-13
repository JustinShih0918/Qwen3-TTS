"""Triton (fast_kernels) vs NVRTC CUDA ports of the small fused ops: correctness (bit-exactness) + graph-timed µs + effective BW."""
import ctypes as ct, json, sys, torch
from fused_cp import _fn, _check
from qwen_tts.core.models import fast_kernels as K
dev = torch.device("cuda"); torch.manual_seed(0); torch.zeros(1, device=dev)
drv, f_add = _fn(dev, "k_add_rmsnorm", [("K", 1024), ("GROUP", 0)])
_, f_silu = _fn(dev, "k_silu_mul", [("K", 1024), ("GROUP", 0)])
_, f_qkr = _fn(dev, "k_qk_norm_rope", [("K", 1024), ("GROUP", 0)])
P = lambda t: ct.c_void_p(t.data_ptr() if t is not None else 0)
def launch(fn, grid, block, args):
    a = [x if isinstance(x, (ct.c_void_p, ct.c_int, ct.c_float)) else P(x) for x in args]
    pr = (ct.c_void_p * len(a))(*(ct.addressof(x) for x in a))
    s = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
    _check(drv.cuLaunchKernel(fn, grid[0], grid[1], 1, block, 1, 1, 0, s, pr, None), "launch")
def gtime(f, n=200, reps=20):
    f(); torch.cuda.synchronize(); g = torch.cuda.CUDAGraph(); s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): f()
    torch.cuda.current_stream().wait_stream(s)
    with torch.cuda.graph(g):
        for _ in range(n): f()
    g.replay(); torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(reps):
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1000 / n)
    return sorted(ts)[len(ts) // 2]
bf = torch.bfloat16; eps = 1e-6; res = []
def row(name, rows, tri, cu, bytes_, exact):
    tt, tc = gtime(tri), gtime(cu)
    res.append(dict(op=name, rows=rows, triton_us=tt, cuda_us=tc, speedup=tt / tc, triton_GBs=bytes_ / tt / 1e3, cuda_GBs=bytes_ / tc / 1e3, exact=exact))
    print(f"{name:14s} rows={rows:4d}  triton {tt:6.2f} us ({bytes_/tt/1e3:6.1f} GB/s)  cuda {tc:6.2f} us ({bytes_/tc/1e3:6.1f} GB/s)  x{tt/tc:.2f}  {exact}", flush=True)
cosT = torch.randn(4096, 128, device=dev).to(bf); sinT = torch.randn(4096, 128, device=dev).to(bf)
for R in (1, 16, 128):
    x = torch.randn(R, 1024, device=dev).to(bf); r = torch.randn(R, 1024, device=dev).to(bf); w = torch.randn(1024, device=dev).to(bf)
    s_o = torch.empty_like(x); y_o = torch.empty_like(x)
    ts, ty = K.add_rmsnorm(x, r, w, eps)
    launch(f_add, (R, 1), 128, [x, r, w, s_o, y_o, ct.c_float(eps)])
    ex = f"s {'==' if torch.equal(ts, s_o) else '!='} y {'==' if torch.equal(ty, y_o) else '!=' } (max|d| {(ty.float()-y_o.float()).abs().max().item():.3g})"
    row("add_rmsnorm", R, lambda: K.add_rmsnorm(x, r, w, eps), lambda: launch(f_add, (R, 1), 128, [x, r, w, s_o, y_o, ct.c_float(eps)]), R * 1024 * 2 * 4, ex)
    yr = K.rmsnorm(x, w, eps); y2 = torch.empty_like(x); launch(f_add, (R, 1), 128, [x, None, w, None, y2, ct.c_float(eps)])
    row("rmsnorm", R, lambda: K.rmsnorm(x, w, eps), lambda: launch(f_add, (R, 1), 128, [x, None, w, None, y2, ct.c_float(eps)]), R * 1024 * 2 * 2, f"y {'==' if torch.equal(yr, y2) else '!='}")
    gu = torch.randn(R, 6144, device=dev).to(bf); o2 = torch.empty(R, 3072, device=dev, dtype=bf); ot = K.silu_mul(gu)
    launch(f_silu, (R, 3), 128, [gu, o2, ct.c_int(3072)])
    row("silu_mul", R, lambda: K.silu_mul(gu), lambda: launch(f_silu, (R, 3), 128, [gu, o2, ct.c_int(3072)]), R * (6144 + 3072) * 2, f"{'==' if torch.equal(ot, o2) else '!='} (max|d| {(ot.float()-o2.float()).abs().max().item():.3g})")
    qkv = torch.randn(R, 4096, device=dev).to(bf); qn = torch.randn(128, device=dev).to(bf); kn = torch.randn(128, device=dev).to(bf)
    pos = torch.arange(R, device=dev).long().unsqueeze(0) + 17
    q0 = qkv.clone().view(1, R, 4096); qq, kk, _ = q0.split([2048, 1024, 1024], -1)
    K.qk_norm_rope(qq.view(1, R, 16, 128), kk.view(1, R, 8, 128), qn, kn, cosT[pos], sinT[pos], eps)
    q1 = qkv.clone()
    launch(f_qkr, (R, 24), 64, [q1, qn, kn, cosT, sinT, pos.view(-1), ct.c_int(4096), ct.c_int(16), ct.c_float(eps)])
    d = (q0.view(R, 4096)[:, :3072].float() - q1[:, :3072].float()).abs().max().item()
    qk_t = qkv.clone().view(1, R, 4096); a, b, _ = qk_t.split([2048, 1024, 1024], -1)
    qk_c = qkv.clone()
    row("qk_norm_rope", R, lambda: K.qk_norm_rope(a.view(1, R, 16, 128), b.view(1, R, 8, 128), qn, kn, cosT[pos], sinT[pos], eps),
        lambda: launch(f_qkr, (R, 24), 64, [qk_c, qn, kn, cosT, sinT, pos.view(-1), ct.c_int(4096), ct.c_int(16), ct.c_float(eps)]), R * 3072 * 2 * 2, f"{'==' if d == 0 else '!='} (max|d| {d:.3g})")
json.dump(res, open("results/bench_triton_vs_cuda.json", "w"), indent=1)
