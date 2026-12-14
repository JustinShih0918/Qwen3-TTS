# coding=utf-8
"""Talker prefill alone, per prompt length: eager vs CUDA Graph (exact / bucket / prefix). span = GPU-timeline time from before the call to after it (for eager this includes waiting for the host to launch ~600 kernels), host-launch = CPU time the call takes.

No tokenizer, no text, no decode: random bf16 prompt rows of the given length go straight into PrefillEngine.prefill, so
the numbers are the prefill block and nothing else. Also prints the weight-read floor (bytes of the 28-layer bf16 stack
and codec head / measured copy bandwidth), the ceiling any prefill implementation of this Talker cannot beat.

usage: python bench_prefill_micro.py <out.json> [mode]
env: PF_LENS (24,48,64,96,128,192) PF_ITERS (50)
"""
import json, os, statistics, sys, time

import torch

from pcommon import load, KOPT, install_path
import prefill_graph as PG
from qwen_tts.core.models.fast_generate import SamplingCfg

OUT = sys.argv[1]
MODE = sys.argv[2] if len(sys.argv) > 2 else KOPT
LENS = [int(x) for x in os.environ.get("PF_LENS", "24,48,64,96,128,192").split(",")]
ITERS = int(os.environ.get("PF_ITERS", 50))
VARS = [("eager", dict(mode="eager")), ("g0", dict(mode="graph", bucket=0)), ("g16", dict(mode="graph", bucket=16)),
        ("g0+pre9", dict(mode="graph", bucket=0, prefix=True)), ("g16+pre9", dict(mode="graph", bucket=16, prefix=True))]
PREFIX = 9


def copy_bw(nbytes=1 << 30):
    a = torch.empty(nbytes, dtype=torch.uint8, device="cuda"); b = torch.empty_like(a)
    for _ in range(3):
        b.copy_(a)
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(10):
        b.copy_(a)
    e1.record(); torch.cuda.synchronize()
    return 2 * nbytes * 10 / (e0.elapsed_time(e1) / 1000) / 1e9      # GB/s (read + write)


def main():
    tts = load(os.environ["MODEL_DIR"])
    install_path(tts, MODE)
    g = tts.model.fast_generator
    H = g.H
    wbytes = sum(w.numel() * w.element_size() for L in g.talker_stack.layers for w in (L.w_qkv, L.w_o, L.w_gu, L.w_down)) \
        + g.codec_head.numel() * g.codec_head.element_size()
    bw = copy_bw()
    floor = wbytes / (bw * 1e9) * 1000                          # copy bw counts read + write traffic on the same bus
    print(f"talker weights {wbytes / 1e6:.0f} MB, copy bw {bw:.0f} GB/s (r+w) -> read floor {floor:.2f} ms", flush=True)
    cfg = SamplingCfg()
    res = dict(weights_mb=wbytes / 1e6, copy_bw_gbs=bw, read_floor_ms=floor, rows={})
    pad = torch.zeros(1, 1, H, dtype=g.dtype, device="cuda")
    EOS = g.talker.config.codec_eos_token_id
    suppress = [i for i in range(g.V - 1024, g.V) if i != EOS]
    torch.manual_seed(0)
    for name, kw in VARS:
        gen = PG.install(tts, **kw)
        eng = gen.engine
        for L in LENS:
            x = (torch.randn(1, L, H, device="cuda") * 0.5).to(g.dtype)
            tr = torch.zeros(1, 1, H, dtype=g.dtype, device="cuda")
            st = g._get_state(1, L + 400, 300, 64, cfg)
            mask = torch.ones(1, L, dtype=torch.long, device="cuda")
            key = ("k", name)                                    # prefix runs pretend every request shares the first 9 rows
            gpu, host = [], []
            for i in range(ITERS + 5):
                eng.set_meta(dict(prefix_key=key, prefix_len=PREFIX, L=L, trailing_is_pad=True))
                torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                t0 = time.perf_counter(); e0.record()
                eng.prefill(st, x, mask, tr, pad, EOS, suppress, cfg)
                t1 = time.perf_counter(); e1.record(); torch.cuda.synchronize()
                if i >= 5:
                    gpu.append(e0.elapsed_time(e1)); host.append((t1 - t0) * 1000)
            res["rows"][f"{name}|{L}"] = dict(span_ms=statistics.median(gpu), span_iqr=statistics.quantiles(gpu, n=4)[2] - statistics.quantiles(gpu, n=4)[0],
                                              host_launch_ms=statistics.median(host), graphs=eng.stats["graphs"],
                                              capture_ms=eng.stats["capture_ms"], prefix_hits=eng.stats["prefix_hits"])
            r = res["rows"][f"{name}|{L}"]
            print(f"{name:10s} L={L:4d}  span {r['span_ms']:.3f} ms (iqr {r['span_iqr']:.3f})  host-launch {r['host_launch_ms']:.3f} ms", flush=True)
        PG.uninstall(tts)
    os.makedirs(os.path.dirname(OUT) or ".", exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
