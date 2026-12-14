"""GPU correctness of the batched path (run on the local RTX 5070 Ti through ./run.sh; nothing here has run yet).

usage: python test_bserve_gpu.py [kernels|attn|sample|e2e|graph|all] [out.json]

kernels : every batched GEMV (tcb_gemv W4, tc8b_gemv W8, kvb_gemv W4/W8) on real checkpoint weights (RTN cp4+h8+T8 codes)
          for BM in 1,2,3,8,16 and the PRO each weight uses: error vs fp32 reference of the dequantized weight; batch
          invariance (row m of a BM launch == the BM = 1 launch on row m, bit for bit); xout (residual) bit-exact;
          tcb BM=1 == kopt tc_gemv MT=1 and kvb BM=1 == kopt kv_gemv (NW 8, SK 1), kvb BM=2 == kopt kv_gemv2 (bit for bit).
attn    : cpb_attn / cpb_attn_pre / talkb_attn on B = 8 rows (different seqlens) == kopt cp_attn / cp_attn_pre / attn_split
          run row by row (outputs and KV writes bit for bit).
sample  : kb_sample on [B, 2048] logits == Triton sample_topk (same seed, call_id) for every row; strided code / embedding /
          next-input writes.
e2e     : batch invariance of the whole decode: row 0 of B = 2 / 4 / 8 == the B = 1 run (BS_B1=1, same prompt, seed),
          all frames bit for bit; plus bsk (kopt at B = 1) vs bs row 0 agreement (not expected identical: W8 kernels differ).
graph   : CUDA Graph replay == eager (same mode, same seed) for B = 1, 2, 4, 8 (pointer re-binding / graph safety).
"""
import ctypes as ct
import json
import os
import sys

import torch
import torch.nn.functional as TF

import bcommon as BC
import bserve
import bserve_ref as R
import kopt_cp
from qwen_tts.core.models import fast_generate as FG
from qwen_tts.core.models import fast_kernels as K

what = sys.argv[1] if len(sys.argv) > 1 else "all"
out = sys.argv[2] if len(sys.argv) > 2 else f"results/test_gpu_{what}.json"
dev = torch.device("cuda")
cos = lambda a, b: TF.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
res = dict(what=what, gpu=torch.cuda.get_device_name(), torch=torch.__version__)
tts = BC.load(os.environ["MODEL_DIR"])


def report(key, val):
    res[key] = val
    print(key, val, flush=True)


# ------------------------------------------------------------------------------------------------------------------------
def kernels():
    os.environ["KOPT_KEEPQ"] = "1"
    g = BC.install_mode(tts, "bs")
    inner = FG.F.inner
    st_c, st_t = g.cp_stack, g.talker_stack
    L0, T0 = st_c.layers[0], st_t.layers[0]
    cases = [("cp.qkv", L0.w_qkv, 1, L0.ln1), ("cp.o", L0.w_o, 0, None), ("cp.gu", L0.w_gu, 1, L0.ln2), ("cp.down", L0.w_down, 2, None),
             ("t.qkv", T0.w_qkv, 1, T0.ln1), ("t.o", T0.w_o, 0, None), ("t.gu", T0.w_gu, 1, T0.ln2), ("t.down", T0.w_down, 2, None),
             ("cp.head0", g.cp_heads[0], 1, st_c.final_norm), ("t.head", g.codec_head, 0, None)]
    rows, bad = [], 0
    gen = torch.Generator(device="cuda").manual_seed(0)
    for name, w, pro, nw in cases:
        op = inner.ops[id(w)]
        Wd = (R.dequant_w4(op.q, op.scale) if op.group else R.dequant_w8(op.q, op.scale)).float()
        for kind in ("tc", "kv"):
            bop = bserve.BOp(op, kind)
            kin = 2 * op.k if pro == 2 else op.k
            X = (torch.randn(16, kin, device=dev, generator=gen) * (1.0 if pro != 2 else 2.0)).bfloat16()
            Rr = (torch.randn(16, op.k, device=dev, generator=gen) * 0.5).bfloat16() if pro == 1 else None
            ys = {}
            for bm in (1, 2, 3, 8, 16):
                y = torch.zeros(bm, op.rows, dtype=torch.bfloat16, device=dev)
                xo = torch.zeros(bm, op.k, dtype=torch.bfloat16, device=dev) if pro == 1 else None
                bop.launch(bm, pro, X[:bm].contiguous(), None if Rr is None else Rr[:bm].contiguous(), nw, xo, y, st_c.eps, pdl=False)()
                torch.cuda.synchronize()
                act = R.prologue_ref(pro, X[:bm], None if Rr is None else Rr[:bm], nw, st_c.eps)
                ref = act.float() @ Wd.T
                err = ((y.float() - ref).abs().max() / ref.abs().max()).item()
                xo_ok = True if xo is None else bool(torch.equal(xo, (X[:bm].float() + Rr[:bm].float()).bfloat16()))
                ys[bm] = y
                rows.append(dict(w=name, kind=kind, bm=bm, pro=pro, rel_err=err, cos=cos(y, ref), xout_exact=xo_ok))
                if err > 2e-2 or not xo_ok:
                    bad += 1
            # batch invariance: launch BM = 1 on every row and compare with every row of every BM launch
            single = []
            for m in range(16):
                y1 = torch.zeros(1, op.rows, dtype=torch.bfloat16, device=dev)
                bop.launch(1, pro, X[m:m + 1].contiguous(), None if Rr is None else Rr[m:m + 1].contiguous(), nw,
                           torch.zeros(1, op.k, dtype=torch.bfloat16, device=dev) if pro == 1 else None, y1, st_c.eps, pdl=False)()
                single.append(y1)
            inv = all(torch.equal(ys[bm][m], single[m][0]) for bm in ys for m in range(bm))
            rows.append(dict(w=name, kind=kind, batch_invariant=bool(inv)))
            if not inv:
                bad += 1
            # bit-exactness against the kopt single-stream kernels
            if kind == "tc" and op.group:
                drv, fn = kopt_cp._fn(dev, "tc_gemv", [("K", op.k), ("GROUP", 64), ("PRO", pro), ("MT", 1)])
                yk = torch.zeros(op.rows, dtype=torch.bfloat16, device=dev)
                kopt_cp.Launch(drv, fn, op.rows // 16, [X[0].contiguous(), None if Rr is None else Rr[0].contiguous(), nw,
                                                        torch.zeros(op.k, dtype=torch.bfloat16, device=dev) if pro == 1 else None,
                                                        bop.w, op.scale, yk, ct.c_int(op.rows), ct.c_float(st_c.eps)], block=256)()
                torch.cuda.synchronize()
                ok = bool(torch.equal(yk, single[0][0])); rows.append(dict(w=name, vs="kopt tc_gemv MT1", exact=ok)); bad += not ok
            if kind == "kv":
                drv, fn = kopt_cp._fn(dev, "kv_gemv", [("K", op.k), ("GROUP", op.group), ("PRO", pro), ("NW", 8), ("SK", 1)])
                yk = torch.zeros(op.rows, dtype=torch.bfloat16, device=dev)
                kopt_cp.Launch(drv, fn, op.rows // 8, [X[0].contiguous(), None if Rr is None else Rr[0].contiguous(), nw,
                                                       torch.zeros(op.k, dtype=torch.bfloat16, device=dev) if pro == 1 else None,
                                                       bop.w, op.scale, yk, ct.c_int(op.rows), ct.c_float(st_c.eps)], block=256)()
                drv2, fn2 = kopt_cp._fn(dev, "kv_gemv2", [("K", op.k), ("GROUP", op.group), ("PRO", pro), ("NW", 8), ("SK", 1)])
                yk2 = torch.zeros(2, op.rows, dtype=torch.bfloat16, device=dev)
                kopt_cp.Launch(drv2, fn2, op.rows // 8, [X[:2].contiguous(), None if Rr is None else Rr[:2].contiguous(), nw,
                                                         torch.zeros(2, op.k, dtype=torch.bfloat16, device=dev) if pro == 1 else None,
                                                         bop.w, op.scale, yk2, ct.c_int(op.rows), ct.c_float(st_c.eps)], block=256)()
                torch.cuda.synchronize()
                ok1, ok2 = bool(torch.equal(yk, single[0][0])), bool(torch.equal(yk2, ys[2]))
                rows.append(dict(w=name, vs="kopt kv_gemv / kv_gemv2", exact_bm1=ok1, exact_bm2=ok2)); bad += (not ok1) + (not ok2)
    worst = {}
    for r in rows:
        if "rel_err" in r:
            k = (r["kind"], "W4" if r["w"].startswith("cp.") and "head" not in r["w"] else "W8")
            worst[str(k)] = max(worst.get(str(k), 0), r["rel_err"])
    report("kernels", dict(failures=bad, worst_rel_err=worst, rows=rows))


# ------------------------------------------------------------------------------------------------------------------------
def attn():
    g = BC.install_mode(tts, "bs")
    st = g.cp_stack; tt = g.talker_stack; L = st.layers[0]; LT = tt.layers[0]
    B, eps, sc = 8, st.eps, 1.0 / 128 ** 0.5
    gen = torch.Generator(device="cuda").manual_seed(1)
    rnd = lambda *s: (torch.randn(*s, device=dev, generator=gen) * 0.7).bfloat16()
    out = {}
    # cpb_attn: cap 17, per-row seqlen 1..15
    cap = 17
    qkv = rnd(B, 4096); kc = rnd(B, cap, 8, 128); vc = rnd(B, cap, 8, 128)
    sl = torch.tensor([1, 3, 5, 7, 9, 11, 13, 15], dtype=torch.int32, device=dev)
    o_b = torch.zeros(B, 2048, dtype=torch.bfloat16, device=dev); kcb, vcb = kc.clone(), vc.clone()
    drv, fn = bserve._fn(dev, "cpb_attn", (("K", 1024), ("GROUP", 0), ("PDL", 0)))
    bserve.BLaunch(drv, fn, (16, B), [qkv, L.qn, L.kn, st.cos, st.sin, kcb, vcb, sl, o_b, ct.c_int(cap), ct.c_float(eps), ct.c_float(sc)], block=128)()
    kd, kf = kopt_cp._fn(dev, "cp_attn", [("K", 1024), ("GROUP", 0)])
    ok = True
    for b in range(B):
        o1 = torch.zeros(2048, dtype=torch.bfloat16, device=dev); k1, v1 = kc[b:b + 1].clone(), vc[b:b + 1].clone()
        kopt_cp.Launch(kd, kf, 16, [qkv[b].contiguous(), L.qn, L.kn, st.cos, st.sin, k1, v1, sl[b:b + 1], o1, ct.c_float(eps), ct.c_float(sc)])()
        torch.cuda.synchronize()
        ok &= bool(torch.equal(o1, o_b[b])) and bool(torch.equal(k1[0], kcb[b])) and bool(torch.equal(v1[0], vcb[b]))
    out["cpb_attn_exact"] = ok
    # cpb_attn_pre: token layout [2][B]
    qkv2 = rnd(2 * B, 4096); kcb, vcb = torch.zeros(B, cap, 8, 128, dtype=torch.bfloat16, device=dev), torch.zeros(B, cap, 8, 128, dtype=torch.bfloat16, device=dev)
    o2 = torch.zeros(2 * B, 2048, dtype=torch.bfloat16, device=dev)
    drv, fn = bserve._fn(dev, "cpb_attn_pre", (("K", 1024), ("GROUP", 0), ("PDL", 0)))
    bserve.BLaunch(drv, fn, (16, B), [qkv2, L.qn, L.kn, st.cos, st.sin, kcb, vcb, o2, ct.c_int(B), ct.c_int(cap), ct.c_float(eps), ct.c_float(sc)], block=128)()
    kd, kf = kopt_cp._fn(dev, "cp_attn_pre", [("K", 1024), ("GROUP", 0)])
    ok = True
    for b in range(B):
        q1 = torch.stack([qkv2[b], qkv2[B + b]]).contiguous(); o1 = torch.zeros(2, 2048, dtype=torch.bfloat16, device=dev)
        k1 = torch.zeros(1, cap, 8, 128, dtype=torch.bfloat16, device=dev); v1 = torch.zeros_like(k1)
        kopt_cp.Launch(kd, kf, 16, [q1, L.qn, L.kn, st.cos, st.sin, k1, v1, o1, ct.c_float(eps), ct.c_float(sc)])()
        torch.cuda.synchronize()
        ok &= bool(torch.equal(o1[0], o2[b])) and bool(torch.equal(o1[1], o2[B + b])) and bool(torch.equal(k1[0], kcb[b])) and bool(torch.equal(v1[0], vcb[b]))
    out["cpb_attn_pre_exact"] = ok
    # talkb_attn: cap 1024, per-row seqlens spread 0..1000
    cap = 1024
    qkv = rnd(B, 4096); kc = rnd(B, cap, 8, 128); vc = rnd(B, cap, 8, 128)
    sl = torch.tensor([0, 1, 7, 63, 64, 300, 777, 1000], dtype=torch.int32, device=dev)
    o_b = torch.zeros(B, 2048, dtype=torch.bfloat16, device=dev); kcb, vcb = kc.clone(), vc.clone()
    ws = torch.zeros(B * 8 * 8 * 2 * 130, dtype=torch.float32, device=dev); cnt = torch.zeros(B * 8, dtype=torch.int32, device=dev)
    drv, fn = bserve._fn(dev, "talkb_attn", (("K", 1024), ("GROUP", 0), ("NSPLIT", 8), ("MAXCH", 512), ("PDL", 0)))
    bserve.BLaunch(drv, fn, (8, 8, B), [qkv, LT.qn, LT.kn, tt.cos, tt.sin, kcb, vcb, sl, o_b, ws, cnt, ct.c_int(cap), ct.c_float(eps), ct.c_float(sc)], block=128)()
    kd, kf = kopt_cp._fn(dev, "attn_split", [("K", 1024), ("GROUP", 0), ("NSPLIT", 8), ("MAXCH", 512)])
    ok = True
    for b in range(B):
        o1 = torch.zeros(2048, dtype=torch.bfloat16, device=dev); k1, v1 = kc[b:b + 1].clone(), vc[b:b + 1].clone()
        ws1 = torch.zeros(8 * 8 * 2 * 130, dtype=torch.float32, device=dev); c1 = torch.zeros(8, dtype=torch.int32, device=dev)
        kopt_cp.Launch(kd, kf, (8, 8), [qkv[b].contiguous(), LT.qn, LT.kn, tt.cos, tt.sin, k1, v1, sl[b:b + 1], o1, ws1, c1, ct.c_float(eps), ct.c_float(sc)])()
        torch.cuda.synchronize()
        ok &= bool(torch.equal(o1, o_b[b])) and bool(torch.equal(k1[0], kcb[b])) and bool(torch.equal(v1[0], vcb[b]))
    out["talkb_attn_exact"] = ok
    out["counters_reset"] = int(cnt.abs().sum()) == 0
    report("attn", out)


# ------------------------------------------------------------------------------------------------------------------------
def sample(N=2000):
    V, B, G = 2048, 8, 16
    gen = torch.Generator(device="cpu").manual_seed(1)
    table = torch.randn(V, 1024, device=dev).bfloat16()
    emb = torch.zeros(B, G, 1024, dtype=torch.bfloat16, device=dev); xo = torch.zeros(B, 1024, dtype=torch.bfloat16, device=dev)
    codes = torch.zeros(B, 15, dtype=torch.long, device=dev); seed = torch.zeros(1, dtype=torch.long, device=dev)
    drv, fn = bserve._fn(dev, "kb_sample", (("K", 1024), ("GROUP", 0), ("SV", V), ("PDL", 0)))
    bad = bad_emb = 0
    for i in range(N):
        lg = (torch.randn(B, V, generator=gen) * [1.0, 3.0, 8.0][i % 3]).to(dev).bfloat16()
        if i % 7 == 0:
            lg[:, :64] = lg[:, :1]
        seed.fill_(int(torch.randint(0, 2 ** 40, (1,), generator=gen))); cid = i % 15
        ref = K.sample_topk(lg, 0.9, 50, seed, cid)
        j = i % 15
        bserve.BLaunch(drv, fn, B, [lg, ct.c_int(V), seed, ct.c_int(cid), ct.c_float(1.0 / 0.9), ct.c_int(50), table, emb[:, j + 1],
                                    ct.c_int(G * 1024), xo, codes[:, j], ct.c_int(15)], block=256)()
        torch.cuda.synchronize()
        bad += int((codes[:, j] != ref).sum())
        if i < 100:
            bad_emb += int(not torch.equal(emb[:, j + 1], table[codes[:, j]])) + int(not torch.equal(xo, table[codes[:, j]]))
    report("sample", dict(trials=N, rows=B, token_mismatches=bad, emb_or_xout_mismatches=bad_emb))


# ------------------------------------------------------------------------------------------------------------------------
def e2e(frames=60):
    res_e = {}
    g = BC.install_mode(tts, "bs:BS_B1=1")
    runs = {}
    for B in (1, 2, 4, 8):
        _, codes = BC.timed(tts, BC.gen_args(tts, frames, B), seed=123)
        runs[B] = [c.cpu() for c in codes]
    for B in (2, 4, 8):
        a, b = runs[1][0], runs[B][0]
        n = min(len(a), len(b))
        eq = (a[:n] == b[:n]).all(-1)
        first = int((~eq).nonzero()[0]) if (~eq).any() else None
        res_e[f"row0_B{B}_vs_B1"] = dict(identical=bool(eq.all()) and len(a) == len(b), first_mismatch_frame=first, frames=n)
    # bs (B = 1 through the batched kernels) vs kopt (B = 1 kernels), same seed. The sampled codes are NOT expected to agree
    # frame for frame: logits are rounded to bf16 and any 1-ulp difference flips a near-tie sample, after which the
    # autoregressive context differs and the rest of the sequence is a different draw. What can be checked exactly is:
    #   (1) variants whose kernels are bit-identical to kopt's (kvb == kv_gemv, tcb == tc_gemv, attention, sampler) must give
    #       IDENTICAL codes;  (2) variants that differ in summation order (tc8b vs kv) must agree up to the first near-tie flip
    #       and the flip must not come systematically early (compare with the control: kopt itself with another seed).
    def agree(a, b):
        n = min(len(a), len(b))
        eq = (a[:n] == b[:n]).all(-1)
        first = int((~eq).nonzero()[0]) if (~eq).any() else None
        return dict(identical=bool(eq.all()) and len(a) == len(b), first_mismatch_frame=first, frames=n,
                    code_agreement=float((a[:n] == b[:n]).float().mean()),
                    first_frame_code_agreement=float((a[0] == b[0]).float().mean()))
    BC.install_mode(tts, "bsk")
    _, ck = BC.timed(tts, BC.gen_args(tts, frames, 1), seed=123)
    kref = ck[0].cpu()
    _, ck2 = BC.timed(tts, BC.gen_args(tts, frames, 1), seed=124)
    res_e["control_kopt_seed123_vs_seed124"] = agree(kref, ck2[0].cpu())            # chance-level agreement
    res_e["bs_B1_vs_kopt_B1_code_agreement"] = float((runs[1][0][:len(kref)] == kref[:len(runs[1][0])]).float().mean())  # legacy key
    res_e["bs_tc_B1_vs_kopt"] = agree(runs[1][0], kref)
    for tag, mode in (("bs_W8kv_B1_vs_kopt", "bs:BS_B1=1;BS_W8=kv"), ("bs_W4kv_W8kv_B1_vs_kopt", "bs:BS_B1=1;BS_W8=kv;BS_W4=kv")):
        BC.install_mode(tts, mode)
        _, cv = BC.timed(tts, BC.gen_args(tts, frames, 1), seed=123)
        res_e[tag] = agree(cv[0].cpu(), kref)
    report("e2e", res_e)


def graph(frames=40):
    out_g = {}
    for B in (1, 2, 4, 8):
        BC.install_mode(tts, "bsk", backend="fast")
        _, cg = BC.timed(tts, BC.gen_args(tts, frames, B), seed=7)
        BC.install_mode(tts, "bsk", backend="fast-eager-triton")
        _, ce = BC.timed(tts, BC.gen_args(tts, frames, B), seed=7)
        out_g[f"B{B}"] = all(torch.equal(x.cpu(), y.cpu()) for x, y in zip(cg, ce))
    report("graph_equals_eager", out_g)


with torch.inference_mode():
    for part, fn in (("kernels", kernels), ("attn", attn), ("sample", sample), ("e2e", e2e), ("graph", graph)):
        if what in (part, "all"):
            fn()
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
json.dump(res, open(out, "w"), indent=1, default=str)
