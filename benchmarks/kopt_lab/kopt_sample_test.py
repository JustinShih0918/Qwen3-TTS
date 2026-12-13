"""P4 sampler check: CUDA k_sample vs Triton sample_topk on the same logits / seed / call_id (token equality), per LOGMODE.
usage: python kopt_sample_test.py [trials]"""
import ctypes as ct, json, sys, torch
from qwen_tts.core.models import fast_kernels as K
import kopt_cp
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
dev = torch.device("cuda"); V, topk, temp = 2048, 50, 0.9
table = torch.randn(V, 1024, device=dev).bfloat16()
emb = torch.zeros(1024, dtype=torch.bfloat16, device=dev); xo = torch.zeros_like(emb)
code = torch.zeros(1, dtype=torch.long, device=dev); seed = torch.zeros(1, dtype=torch.long, device=dev)
res = {}
for mode in (0, 1, 2):
    drv, fn = kopt_cp._fn(dev, "k_sample", [("K", 1024), ("GROUP", 0), ("SV", V), ("LOGMODE", mode)])
    g = torch.Generator(device="cpu").manual_seed(1)
    bad = 0; bad_emb = 0
    for i in range(N):
        scale = [1.0, 3.0, 8.0][i % 3]
        lg = (torch.randn(1, V, generator=g) * scale).to(dev).bfloat16()
        if i % 7 == 0: lg[0, :64] = lg[0, 0]                                   # ties
        seed.fill_(int(torch.randint(0, 2**40, (1,), generator=g))); cid = i % 15
        ref = K.sample_topk(lg, temp, topk, seed, cid)
        L = kopt_cp.Launch(drv, fn, 1, [lg, seed, ct.c_int(cid), ct.c_float(1.0 / temp), ct.c_int(topk), table, emb, xo, code], block=256)
        L()
        if int(code) != int(ref): bad += 1
        if i < 200 and not torch.equal(emb, table[int(code)]): bad_emb += 1
    torch.cuda.synchronize()
    res[mode] = dict(trials=N, mismatches=bad, emb_mismatch=bad_emb)
    print(f"LOGMODE {mode}: token mismatches {bad}/{N}  embedding mismatches {bad_emb}/200", flush=True)
json.dump(res, open("results/sample_test.json", "w"), indent=1)
