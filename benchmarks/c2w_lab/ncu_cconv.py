# coding=utf-8
"""Nsight Compute target: one call of each representative FastVocoder layer (real weights, T frames, B = 1).

Autotuning / warm-up happen before torch.cuda.profiler.start(), so with ``ncu --profile-from-start off`` only the
measured calls are profiled (one kernel each, in the order printed below).
usage: ncu --profile-from-start off --section SpeedOfLight --section MemoryWorkloadAnalysis ... python ncu_cconv.py [T]
"""
import os
import sys

import torch

import fast_c2w as F

T = int(sys.argv[1]) if len(sys.argv) > 1 else 151


def main():
    from qwen_tts import Qwen3TTSModel
    tts = Qwen3TTSModel.from_pretrained(os.environ["MODEL_DIR"], device_map="cuda:0", dtype=torch.bfloat16)
    fv = F.FastVocoder(tts.model.speech_tokenizer.model.decoder)
    calls = []
    rows = 4 * T
    x = torch.randn(1, rows, fv.conv0["w"].shape[2], device="cuda", dtype=torch.bfloat16) * 0.1
    for bi, blk in enumerate(fv.blocks):
        t = blk["t"]
        if bi >= 1:
            calls.append((f"b{bi}.tconv s={t['s']}", lambda x=x, t=t, blk=blk: F.cconv(
                x, t["w"], t["b"], act=blk["units"][0]["s1"], out_rep=t["cout"])))
        rows *= t["s"]
        x = torch.randn(1, rows, t["cout"], device="cuda", dtype=torch.bfloat16) * 0.1
        u = blk["units"][0]
        nact, need_raw = fv._next_act(bi, 0)
        calls.append((f"b{bi}.u0.conv1 k7", lambda x=x, u=u: F.cconv(x, u["c1"]["w"], u["c1"]["b"], dil=u["c1"]["dil"],
                                                                     act=u["s2"], raw=False)))
        calls.append((f"b{bi}.u0.conv2 1x1", lambda x=x, u=u, nact=nact, need_raw=need_raw: F.cconv(
            x, u["c2"]["w"], u["c2"]["b"], res=x, act=nact, raw=need_raw)))
    with torch.inference_mode():
        for _, fn in calls:  # autotune + warm-up (not profiled)
            fn(); fn()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        for name, fn in calls:
            torch.cuda.nvtx.range_push(name)
            fn()
            torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    for i, (name, _) in enumerate(calls):
        print(i, name)


if __name__ == "__main__":
    main()
