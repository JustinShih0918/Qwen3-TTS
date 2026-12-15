# coding=utf-8
"""Per-layer timing of the FastVocoder kernels (real decoder weights, T frames, B=1), production calls (epilogue
SnakeBeta, residual) vs a plain conv of the same shape, vs the eager module ops of the same layer. usage: python layer_prof.py [frames] (env MODEL_DIR)"""
import os, sys, statistics
import torch
import fast_c2w as F
from qwen_tts.core.tokenizer_12hz import modeling_qwen3_tts_tokenizer_v2 as M

T = int(sys.argv[1]) if len(sys.argv) > 1 else 151


def ms(fn, rep=20):
    for _ in range(3):
        fn()
    ts = []
    for _ in range(rep):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def main():
    from qwen_tts import Qwen3TTSModel
    tts = Qwen3TTSModel.from_pretrained(os.environ["MODEL_DIR"], device_map="cuda:0", dtype=torch.bfloat16)
    dec = tts.model.speech_tokenizer.model.decoder
    fv = F.FastVocoder(dec)
    rows = 4 * T
    tot = dict(fused=0.0, nosnake=0.0, flop=0.0, unit2=0.0, unitf=0.0)
    print(f"{'layer':28s} {'rows':>7s} {'Cin':>5s} {'N':>5s} {'taps':>4s}  fused ms   plain conv ms  TFLOPS")
    def run(name, x, c, **kw):
        w = c["w"]
        f = ms(lambda: F.cconv(x, w, c["b"], dil=c.get("dil", 1), **kw))
        g = ms(lambda: F.cconv(x, w, c["b"], dil=c.get("dil", 1)))  # plain conv: no snake, no residual
        flop = 2 * x.shape[1] * w.numel()
        tot["fused"] += f; tot["nosnake"] += g; tot["flop"] += flop
        print(f"{name:28s} {x.shape[1]:7d} {w.shape[1]:5d} {w.shape[2]:5d} {w.shape[0]:4d}  {f:8.3f}  {g:13.3f}  {flop / f / 1e9:6.1f}")
        return f
    with torch.inference_mode():
        x = torch.randn(1, rows, fv.conv0["w"].shape[1], device="cuda", dtype=torch.bfloat16) * 0.1
        run("conv0", x, fv.conv0, act=fv.blocks[0]["s"], raw=False)
        x = torch.randn(1, rows, fv.conv0["w"].shape[2], device="cuda", dtype=torch.bfloat16) * 0.1
        for bi, blk in enumerate(fv.blocks):
            t = blk["t"]
            run(f"b{bi}.tconv s={t['s']}", x, t, act=blk["units"][0]["s1"], out_rep=t["cout"])
            rows *= t["s"]
            x = torch.randn(1, rows, t["cout"], device="cuda", dtype=torch.bfloat16) * 0.1
            for ui, u in enumerate(blk["units"]):
                t1 = run(f"b{bi}.u{ui}.conv1 d={u['c1']['dil']}", x, u["c1"], act=u["s2"], raw=False)
                nact, need_raw = fv._next_act(bi, ui)
                t2 = run(f"b{bi}.u{ui}.conv2 1x1", x, u["c2"], res=x, act=nact, raw=need_raw)
                if F.fusable_unit(t["cout"], x.dtype):
                    tf = ms(lambda: F.cunit(x, u, res=x, act=nact, raw=need_raw))
                    tot["unit2"] += t1 + t2; tot["unitf"] += tf
                    print(f"{'  -> fused unit (cunit)':28s} {x.shape[1]:7d} {'':5s} {'':5s} {'':4s}  {tf:8.3f}"
                          f"  (conv1 + conv2 = {t1 + t2:.3f}, {(t1 + t2) / tf:.2f}x)")
        run("final conv", x, fv.conv_f)
    print(f"TOTAL fused {tot['fused']:.2f} ms  plain conv {tot['nosnake']:.2f} ms  "
          f"({tot['flop'] / tot['fused'] / 1e9:.1f} / {tot['flop'] / tot['nosnake'] / 1e9:.1f} TFLOPS)")
    if tot["unitf"]:
        print(f"fused units: {tot['unit2']:.2f} ms (two kernels) -> {tot['unitf']:.2f} ms (cunit); "
              f"TOTAL fused with cunit {tot['fused'] - tot['unit2'] + tot['unitf']:.2f} ms")


if __name__ == "__main__":
    main()
