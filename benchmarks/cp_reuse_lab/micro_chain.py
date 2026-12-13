"""Synthetic frame = Talker W8 stream (28 layers) + CP chain (W4g64 stack x16 passes + 15 W8 heads), real shapes, random weights.
Measures per-frame time and (under ncu) DRAM bytes for CP vs Talker graphs under different L2 policies.
usage: python micro_chain.py [--ncu] [variants...]"""
import argparse, ctypes as ct, json, statistics, sys, os
import torch
from gemv2 import Gemv2

ap = argparse.ArgumentParser()
ap.add_argument("variants", nargs="*", default=["base"])
ap.add_argument("--ncu", action="store_true"); ap.add_argument("--iters", type=int, default=200)
ap.add_argument("--out", default="results/micro_chain.json")
ap.add_argument("--cp_group", type=int, default=64); ap.add_argument("--cp_bits", type=int, default=4)
ap.add_argument("--head_bits", type=int, default=8)
args = ap.parse_args()
dev = torch.device("cuda:0"); torch.manual_seed(0)
drv = ct.CDLL("libcuda.so.1")
SH = [(4096, 1024), (1024, 2048), (6144, 1024), (1024, 3072)]   # qkv, o, gu, down (rows, K)
MB = 2**20


class Arena:
    def __init__(self, nbytes):
        self.buf = torch.zeros(nbytes, dtype=torch.uint8, device=dev); self.off = 0
    def take(self, n, dtype=torch.uint8):
        self.off = (self.off + 255) // 256 * 256
        sz = n * torch.empty(0, dtype=dtype).element_size()
        v = self.buf[self.off:self.off + sz].view(dtype); self.off += sz; return v


def mk(arena, rows, k, bits, group):
    if bits == 4:
        q = arena.take(rows * k // 2).view(rows, k // 2); sc = arena.take(rows * (k // group), torch.float32).view(rows, k // group)
        q.copy_(torch.randint(0, 256, q.shape, dtype=torch.uint8, device=dev)); sc.fill_(0.01)
        return Gemv2(rows, k, group, q, sc)
    q = arena.take(rows * k).view(rows, k); sc = arena.take(rows, torch.float32)
    q.copy_(torch.randint(0, 256, q.shape, dtype=torch.uint8, device=dev)); sc.fill_(0.01)
    return Gemv2(rows, k, 0, q, sc)


# --- build weights --------------------------------------------------------------------------------------------
cp_arena = Arena(160 * MB)       # CP stack first (contiguous => one access-policy window), then heads
cp_layers = [[mk(cp_arena, r, k, args.cp_bits, args.cp_group) for r, k in SH] for _ in range(5)]
stack_bytes = cp_arena.off
heads = [mk(cp_arena, 2048, 1024, args.head_bits, 0) for _ in range(15)]
tk_arena = Arena(560 * MB)
tk_layers = [[mk(tk_arena, r, k, 8, 0) for r, k in SH] for _ in range(28)]
tk_head = mk(tk_arena, 3072, 1024, 8, 0)
X = {k: torch.randn(k, dtype=torch.bfloat16, device=dev) for k in (1024, 2048, 3072)}
Y = {(r, k): torch.empty(r, dtype=torch.bfloat16, device=dev) for r, k in SH + [(2048, 1024), (3072, 1024)]}
cp_ops = [o for L in cp_layers for o in L]; tk_ops = [o for L in tk_layers for o in L] + [tk_head]
print(f"CP stack {stack_bytes/MB:.2f} MiB (W{args.cp_bits}g{args.cp_group}), heads {sum(h.nbytes for h in heads)/MB:.2f} MiB, Talker {sum(o.nbytes for o in tk_ops)/MB:.1f} MiB", flush=True)


def talker_pass():
    for L in tk_layers:
        for o in L: o(X[o.k], Y[(o.rows, o.k)])
    tk_head(X[1024], Y[(3072, 1024)])


def cp_pass():
    for step in range(15):
        reps = 2 if step == 0 else 1                   # 2-token prefill = two GEMV passes
        for L in cp_layers:
            for o in L:
                for _ in range(reps): o(X[o.k], Y[(o.rows, o.k)])
        heads[step](X[1024], Y[(2048, 1024)])


class Cfg:
    def __init__(s, talker_hint=0, cp_hint=0, head_hint=0, window=None):  # window: (set_aside_MiB, hit_ratio)
        s.th, s.ch, s.hh, s.window = talker_hint, cp_hint, head_hint, window

VARIANTS = {
    "base": Cfg(),
    "cp_last": Cfg(cp_hint=2),
    "cp_last+heads_first": Cfg(cp_hint=2, head_hint=1),
    "talker_first": Cfg(talker_hint=1),
    "talker_first+cp_last": Cfg(talker_hint=1, cp_hint=2),
    "talker_first+cp_last+heads_first": Cfg(talker_hint=1, cp_hint=2, head_hint=1),
    "heads_first": Cfg(head_hint=1),
    "persist30": Cfg(window=(30, None)),
    "persist_auto": Cfg(window=(None, None)),            # 4090 path: set-aside = device max persisting size (whole stack if it fits)
    "persist_auto+talker_first": Cfg(talker_hint=1, window=(None, None)),
    "persist30+talker_first": Cfg(talker_hint=1, window=(30, None)),
    "persist30+talker_first+heads_first": Cfg(talker_hint=1, head_hint=1, window=(30, None)),
}


class Win(ct.Structure):
    _fields_ = [("base_ptr", ct.c_void_p), ("num_bytes", ct.c_size_t), ("hitRatio", ct.c_float), ("hitProp", ct.c_int), ("missProp", ct.c_int), ("pad", ct.c_ubyte * 32)]


def set_window(stream, base, nbytes, ratio, hit=2, miss=1):
    w = Win(); w.base_ptr = base; w.num_bytes = nbytes; w.hitRatio = ratio; w.hitProp = hit; w.missProp = miss
    r = drv.cuStreamSetAttribute(ct.c_void_p(stream.cuda_stream), 1, ct.byref(w)); assert r == 0, f"cuStreamSetAttribute {r}"


def build(v):
    for o in tk_ops: o.set_hint(v.th)
    for o in cp_ops: o.set_hint(v.ch)
    for o in heads: o.set_hint(v.hh)
    s = torch.cuda.Stream(); gs = []
    drv.cuCtxResetPersistingL2Cache()
    win = v.window
    if win:
        mx = ct.c_int(); drv.cuDeviceGetAttribute(ct.byref(mx), 108, 0)
        aside = win[0] if win[0] is not None else min(mx.value / MB, stack_bytes / MB)
        drv.cuCtxSetLimit(6, ct.c_size_t(int(aside * MB))); win = (aside, win[1])
    for fn, use_win in ((talker_pass, False), (cp_pass, True)):
        with torch.cuda.stream(s):
            if use_win and win:
                ratio = win[1] or min(1.0, win[0] * MB / stack_bytes)
                set_window(s, cp_arena.buf.data_ptr(), stack_bytes, ratio)
            elif use_win is False:
                set_window(s, cp_arena.buf.data_ptr(), 0, 0.0, 0, 0) if False else None
            fn(); fn()                               # warm (eager)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            fn()
        gs.append(g)
    return gs


def timeit(gs):
    for _ in range(20): gs[0].replay(); gs[1].replay()
    torch.cuda.synchronize()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    tt, tc = [], []
    for _ in range(args.iters):
        ev[0].record(); gs[0].replay(); ev[1].record(); gs[1].replay(); ev[2].record(); torch.cuda.synchronize()
        tt.append(ev[0].elapsed_time(ev[1])); tc.append(ev[1].elapsed_time(ev[2]))
    return statistics.median(tt), statistics.median(tc)


res = {}
for name in args.variants:
    v = VARIANTS[name]; gs = build(v)
    if args.ncu:
        for _ in range(3): gs[0].replay(); gs[1].replay()
        torch.cuda.synchronize()
        with torch.cuda.profiler.profile():
            for _ in range(6): gs[0].replay(); gs[1].replay()
            torch.cuda.synchronize()
        print("profiled", name, flush=True); continue
    t, c = timeit(gs)
    res[name] = dict(talker_ms=t, cp_ms=c, frame_ms=t + c)
    print(f"{name:40s} talker {t:.3f}  cp {c:.3f}  frame {t+c:.3f} ms", flush=True)
    drv.cuCtxResetPersistingL2Cache()
if not args.ncu:
    json.dump(res, open(args.out, "w"), indent=1)
