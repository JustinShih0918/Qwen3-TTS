"""Correctness of the kopt path (KOPT_* from env) against fused_cp (the P0 reference) and the unfused path.
CP: decode steps 1..14 on random residual inputs with cloned caches -> logits + written K/V.  Talker: every decode call of a 60-frame run.
Reports bit-exactness vs fused and cosine vs unfused. usage: python kopt_test.py [cp|talker|all]"""
import os, sys, json, torch
import torch.nn.functional as TF
from qwen_tts.core.models import fast_generate as FG
from kopt_common import load, configure, rtn_cfg, real, gen_args
import fused_cp, kopt_cp
os.environ["KOPT_KEEPQ"] = "1"
what = sys.argv[1] if len(sys.argv) > 1 else "all"
cos = lambda a, b: TF.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
spec, cfg = rtn_cfg()
tts = load(os.environ["MODEL_DIR"]); configure(tts, "fast")
real.install(tts, cfg, {}, cp_prefill_gemv=True)
g = tts.model.fast_generator
tts.model.generate(**gen_args(tts, 20))                      # builds graph state (caches, seqlens)
res = dict(flags=kopt_cp.flags())
fused_cp.install_fused(tts); f_step = g._fused_step
st_t = g.talker_stack; t_orig = st_t.forward
fused_cp.install_fused_talker(tts); t_fused = st_t.forward; keep_fused = st_t._fused_keep   # kopt install overwrites _fused_keep
kopt_cp.install(tts); k_step = g._fused_step; t_kopt = st_t.forward
if what in ("cp", "all"):
    torch.manual_seed(0)
    with torch.inference_mode():
        S = g._graph_state; stk = g.cp_stack
        C3 = [([c.clone() for c in S["cp_k"]], [c.clone() for c in S["cp_v"]]) for _ in range(3)]
        x2 = (torch.randn(1, 2, 1024, device="cuda") * 0.5).bfloat16()
        for ck, cv in C3: stk.forward(x2, ck, cv, g._cp_seqlens[0], g._cp_pos_prefill)
        rows = []
        for j in range(1, 15):
            x1 = (torch.randn(1, 1, 1024, device="cuda") * 0.5).bfloat16()
            hU = stk.forward(x1, *C3[0], g._cp_seqlens[j + 1], g._cp_pos[j + 1]); lU = FG.F.linear(hU[:, -1], g.cp_heads[j]).float()
            lF = f_step(x1, j, *C3[1]).float().clone()
            lK = k_step(x1, j, *C3[2]).float().clone()
            kv_exact = all(torch.equal(C3[1][t][i][0, j + 1], C3[2][t][i][0, j + 1]) for t in (0, 1) for i in range(5))
            rows.append(dict(step=j, exact_vs_fused=bool(torch.equal(lF, lK)), kv_exact=kv_exact, maxdiff_vs_fused=(lF - lK).abs().max().item(),
                             cos_vs_fused=cos(lF, lK), cos_vs_unfused=cos(lU, lK), cos_fused_vs_unfused=cos(lU, lF)))
        res["cp"] = rows
        print("CP  exact %d/14  kv_exact %d/14  min cos vs fused %.7f  min cos vs unfused %.6f (fused vs unfused %.6f)" % (
            sum(r["exact_vs_fused"] for r in rows), sum(r["kv_exact"] for r in rows), min(r["cos_vs_fused"] for r in rows),
            min(r["cos_vs_unfused"] for r in rows), min(r["cos_fused_vs_unfused"] for r in rows)), flush=True)
if what in ("cp", "all") and hasattr(g, "_kopt_step0"):
    torch.manual_seed(1)
    with torch.inference_mode():
        S = g._graph_state; stk = g.cp_stack; rows = []
        for trial in range(8):
            CU = ([c.clone() for c in S["cp_k"]], [c.clone() for c in S["cp_v"]]); CK = ([c.clone() for c in S["cp_k"]], [c.clone() for c in S["cp_v"]])
            ph = (torch.randn(1, 1, 1024, device="cuda") * 0.5).bfloat16(); e0 = (torch.randn(1, 1, 1024, device="cuda") * 0.05).bfloat16()
            hU = stk.forward(torch.cat([ph, e0], 1), *CU, g._cp_seqlens[0], g._cp_pos_prefill); lU = FG.F.linear(hU[:, -1], g.cp_heads[0]).float()
            lK = g._kopt_step0(ph, e0, *CK).float().clone()
            kc = min(cos(CU[t][i][0, :2], CK[t][i][0, :2]) for t in (0, 1) for i in range(5))
            rows.append(dict(cos=cos(lU, lK), maxdiff=(lU - lK).abs().max().item(), argmax=bool(lU.argmax() == lK.argmax()), kv_min_cos=kc))
        res["step0"] = rows
        print("STEP0 min cos %.6f  argmax %d/8  min kv cos %.6f" % (min(r["cos"] for r in rows), sum(r["argmax"] for r in rows), min(r["kv_min_cos"] for r in rows)), flush=True)
if what in ("talker", "all"):
    g.use_cuda_graph = False; g._graph_state = None; log = []
    def cmp(x, kc, vc, sl, pos):
        if x.shape[0] != 1 or x.shape[1] != 1: return t_orig(x, kc, vc, sl, pos)
        n = int(sl[0])
        hK = t_kopt(x, kc, vc, sl, pos).clone(); kK = [k[0, n].clone() for k in kc]
        hF = t_fused(x, kc, vc, sl, pos).clone(); kF = [k[0, n].clone() for k in kc]
        hO = t_orig(x, kc, vc, sl, pos)
        log.append((bool(torch.equal(hK, hF)), all(torch.equal(a, b) for a, b in zip(kK, kF)), cos(hK, hF), cos(hK, hO), cos(hF, hO), n))
        return hO
    st_t.forward = cmp
    torch.manual_seed(0); tts.model.generate(**gen_args(tts, 60))
    res["talker"] = dict(calls=len(log), exact=sum(l[0] for l in log), kv_exact=sum(l[1] for l in log), min_cos_vs_fused=min(l[2] for l in log),
                         min_cos_vs_unfused=min(l[3] for l in log), min_cos_fused_vs_unfused=min(l[4] for l in log), seqlen=(log[0][5], log[-1][5]))
    print("Talker", res["talker"], flush=True)
tag = os.environ.get("KOPT_TAG", "p0")
json.dump(res, open(f"results/test_{tag}.json", "w"), indent=1)
