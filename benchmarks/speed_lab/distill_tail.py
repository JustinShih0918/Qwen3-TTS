"""Distil the CP tail heads (HANDOFF §6 #4) for SPEED_TAIL=heads.

With SPEED_CP_PASSES=K and SPEED_TAIL=heads, codebooks K+1..15 are sampled from CP head j applied to the hidden state
of the last full pass (pass K-1), i.e. heads trained for a *different* input (the hidden of pass j). This script fits
new weights W_j (j = K..14) for exactly that input:

  data     training sentences from quant_lab/qad_data.py (disjoint from dev6 / test12 / the quality set), one sampled
           BF16 trajectory per sentence (seed 7000 + i);
  teacher  BF16 CP logits of head j under teacher forcing on that trajectory (= p(c_j | c_<j), the full model);
  student  input = the head input of pass K-1 captured from the *quantized* production CP (cp4qad+h8+T8, eager kernels,
           same forced trajectory), logits = W_j h;
  loss     KL(softmax(teacher / 0.9) || softmax(student / 0.9)) (temperature of the sub-talker sampler), W_j initialised
           from the original head j; minimising the expected KL over teacher-forced data gives the marginal
           p(c_j | c_<=K), the best any single-step head can do; early stopping on held-out sentences.

Code-conditioned variant: the tail input lacks the code just sampled for codebook K (pass K would have read its
embedding), so a second fit uses logits = W h + U e(code_K), e = cp_embeds[K-1] row (U [2048, 1024], one extra GEMV
per tail codebook at run time).

Output: results/distill_tail.pt = {heads: {K: {j: W}}, heads_code: {K: {j: (W, U)}}} (bf16) + metrics; speed_knobs
loads it with SPEED_TAIL_HEADS=<path> (W8 RTN per row, like the c_head quant config), SPEED_TAIL_CODE=1 for (W, U).
usage: python benchmarks/speed_lab/distill_tail.py [--ks 10,12] [--n 140] [--val 20]
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "repro"))
import harness_common as H  # noqa: E402

TEMP, TOPK = 0.9, 50


class Capture:
    """Stands in for fast_generate.F: records the input of every CP head linear (in call order)."""

    def __init__(self, base, head_ids):
        self.base, self.ids, self.rec = base, head_ids, []

    def __getattr__(self, n):
        return getattr(self.base, n)

    def linear(self, x, w, b=None):
        j = self.ids.get(id(w))
        if j is not None:
            self.rec.append((j, x.detach().float().reshape(-1).clone()))
        return self.base.linear(x, w, b)


def tv_topk(lt, ls, k=TOPK, temp=TEMP):
    """TV between the top-k / temperature sampler distributions of teacher and student logits (rows)."""
    import torch
    def dist(l):
        v, i = l.float().topk(k, dim=-1)
        p = torch.zeros_like(l, dtype=torch.float32)
        return p.scatter_(-1, i, torch.softmax(v / temp, -1))
    return 0.5 * (dist(lt) - dist(ls)).abs().sum(-1)


def rtn_w8(w):
    import torch
    s = w.float().abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
    return (w.float() / s).round().clamp(-127, 127) * s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ks", default="10,12")
    ap.add_argument("--n", type=int, default=140)
    ap.add_argument("--val", type=int, default=20)
    ap.add_argument("--suite", default=str(HERE / "suite_speed.json"))
    ap.add_argument("--cache", default=str(HERE.parent / "repro" / "cache"))
    ap.add_argument("--out", default=str(HERE / "results" / "distill_tail.pt"))
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--grid", default="0:3e-5,0:1e-5,32:1e-3",
                    help="rank:lr candidates (rank 0 = full-rank update); picked per head on the held-out sentences")
    ap.add_argument("--code_wlr", type=float, default=1e-5, help="lr of the W delta in the code-conditioned fit")
    ap.add_argument("--code_grid", default="3e-4,1e-3,3e-3",
                    help="lr candidates of the code-conditioned variant: logits = W h + U e(code_K), W full-rank delta, "
                         "U [2048, 1024] from 0 (needs the cached codes, data v2)")
    ap.add_argument("--data", default=str(HERE / "results" / "distill_data.pt"), help="cache of the collected data")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as TF
    import real
    import qad_data
    from labbase import run_fast_forced
    from qwen_tts.core.models import fast_generate as FG
    import tv_eval

    Ks = [int(k) for k in args.ks.split(",")]
    jmin = min(Ks)
    suite = H.load_suite(args.suite)
    qcfg = dict(next(c for c in suite["configs"] if c["name"] == "kopt"), post_install=[])  # cp4qad+h8+T8, eager
    index = json.load(open(Path(args.cache) / "index.json"))
    qstore = torch.load(index["kopt"]["qstore"])
    sents = qad_data.sentences(n_en=args.n // 2, n_zh=args.n - args.n // 2, seed=1)
    t0 = time.time()
    cache = Path(args.data)
    key = dict(n=args.n, ks=Ks, maxtok=tv_eval.MAXTOK, v=2)
    if cache.exists() and torch.load(cache, map_location="cpu")["key"] == key:
        data = torch.load(cache, map_location="cuda")["data"]
        heads_bf16 = None
        print(f"[data] cached {cache}: {len(data)} sentences", flush=True)
    else:
        data, heads_bf16 = collect(args, Ks, jmin, sents, qcfg, qstore, t0)
        torch.save(dict(key=key, data=[dict(Fn=d["Fn"], teacher=d["teacher"].cpu(), codes=d["codes"].cpu(),
                                            h={K: v.cpu() for K, v in d["h"].items()}) for d in data]), cache)
        data = [dict(Fn=d["Fn"], teacher=d["teacher"], codes=d["codes"], h=d["h"]) for d in data]
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    tts = H.load_model()  # BF16 heads (the starting point) and the codebook embeddings
    real.uninstall()
    H.configure(tts, "fast-eager-triton")
    g0 = tts.model.fast_generator
    heads_bf16 = [w.detach().clone() for w in g0.cp_heads]
    embeds = [w.detach().clone() for w in g0.cp_embeds]
    del g0, tts
    gc.collect()
    torch.cuda.empty_cache()
    train(args, Ks, jmin, data, heads_bf16, embeds, sents, t0)


def collect(args, Ks, jmin, sents, qcfg, qstore, t0):
    import torch
    import real
    from labbase import run_fast_forced
    from qwen_tts.core.models import fast_generate as FG
    import tv_eval
    tts = H.load_model()
    eos = tts.model.config.talker_config.codec_eos_token_id

    # ---- phase A: BF16 trajectories + teacher logits (teacher forced) ----
    real.uninstall()
    H.configure(tts, "fast-eager-triton")
    g = tts.model.fast_generator
    heads_bf16 = [w.detach().clone() for w in g.cp_heads]
    data = []
    with torch.inference_mode():
        for i, (text, lang, spk) in enumerate(sents):
            codes, _ = H.generate(tts, H.prompt_ids(tts, text), lang, spk, tv_eval.MAXTOK, 7000 + i)
            c = codes[0]
            Fn = len(c)
            tok = torch.full((1, Fn + 1), eos, dtype=torch.long, device="cuda")
            cp = torch.zeros((1, Fn, 15), dtype=torch.long, device="cuda")
            tok[0, :Fn] = c[:, 0]
            cp[0] = c[:, 1:]
            force = dict(tok=tok, cp=cp)
            log = run_fast_forced(tts, ([text], [lang], [spk]), force)
            lg = torch.stack([x.view(-1) for x in log["cp"][:15 * Fn]]).view(Fn, 15, -1)[:, jmin:].half()
            data.append(dict(inputs=([text], [lang], [spk]), force=force, Fn=Fn, teacher=lg, codes=cp[0].clone()))
            if i % 20 == 0:
                print(f"[A {time.time() - t0:5.0f}s] {i}/{len(sents)} frames={Fn}", flush=True)

    # ---- phase B: quantized CP (production weights, eager kernels) -> head inputs of every pass ----
    H.install_config(tts, qcfg, qstore, mode="fast-eager-triton")
    g = tts.model.fast_generator
    ids = {id(w): j for j, w in enumerate(g.cp_heads)}
    base = FG.F
    with torch.inference_mode():
        for i, d in enumerate(data):
            cap = Capture(base, ids)
            FG.F = cap
            try:
                run_fast_forced(tts, d["inputs"], d["force"])
            finally:
                FG.F = base
            js = [j for j, _ in cap.rec]
            Fn = d["Fn"]
            assert js[:15 * Fn] == list(range(15)) * Fn, "unexpected CP head call order"
            hs = torch.stack([h for _, h in cap.rec[:15 * Fn]]).view(Fn, 15, -1)
            d["h"] = {K: hs[:, K - 1].clone() for K in Ks}  # head input of pass K-1 (= what the tail heads read)
            if i % 20 == 0:
                print(f"[B {time.time() - t0:5.0f}s] {i}/{len(data)}", flush=True)
    real.uninstall()
    return data, heads_bf16


def train(args, Ks, jmin, data, heads_bf16, embeds, sents, t0):
    import torch
    import torch.nn.functional as TF
    tr, va = data[:-args.val], data[-args.val:]
    out, outc, metrics = {}, {}, {}
    has_codes = all("codes" in d for d in data)
    for K in Ks:
        Xtr = torch.cat([d["h"][K] for d in tr]); Xva = torch.cat([d["h"][K] for d in va])
        if has_codes:  # embedding of the code just sampled for codebook K (emb[K] in the kopt loop)
            E = embeds[K - 1].float().to(Xtr.device)
            Etr = E[torch.cat([d["codes"][:, K - 1] for d in tr]).to(Xtr.device)]
            Eva = E[torch.cat([d["codes"][:, K - 1] for d in va]).to(Xtr.device)]
        out[K], outc[K] = {}, {}
        for j in range(K, 15):
            Ytr = torch.cat([d["teacher"][:, j - jmin] for d in tr]).float()
            Yva = torch.cat([d["teacher"][:, j - jmin] for d in va]).float()
            W0 = heads_bf16[j].float().to(Xtr.device)
            pt = torch.softmax(Ytr / TEMP, -1)

            def val_tv(Wx, Ux=None):
                with torch.no_grad():
                    lg = Xva @ Wx.t() + (Eva @ Ux.t() if Ux is not None else 0)
                    return float(tv_topk(Yva, lg).mean())

            def fit(rank, lr, code, ulr=None):
                gen = torch.Generator(device="cuda").manual_seed(1000 * j + rank + 7 * code)
                if rank == 0:
                    params = [torch.nn.Parameter(torch.zeros_like(W0))]
                    delta = lambda p=params: p[0]
                else:  # low-rank residual: W = W0 + A B, B = 0 at start
                    params = [torch.nn.Parameter(torch.randn(W0.shape[0], rank, device="cuda", generator=gen) * 0.01),
                              torch.nn.Parameter(torch.zeros(rank, W0.shape[1], device="cuda"))]
                    delta = lambda p=params: p[0] @ p[1]
                U = torch.nn.Parameter(torch.zeros(W0.shape[0], W0.shape[1], device="cuda")) if code else None
                groups = [dict(params=params, lr=lr)] + ([dict(params=[U], lr=ulr)] if code else [])
                opt = torch.optim.Adam(groups)
                best = (float("inf"), 0, None, None)
                for step in range(1, args.steps + 1):
                    idx = torch.randint(0, Xtr.shape[0], (2048,), device="cuda", generator=gen)
                    lg = Xtr[idx] @ (W0 + delta()).t()
                    if code:
                        lg = lg + Etr[idx] @ U.t()
                    loss = TF.kl_div(TF.log_softmax(lg / TEMP, -1), pt[idx], reduction="batchmean")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    if step % 10 == 0:
                        Wc = (W0 + delta()).detach()
                        Uc = U.detach() if code else None
                        v = val_tv(Wc, Uc)
                        if v < best[0]:
                            best = (v, step, Wc.clone(), Uc.clone() if code else None)
                return best

            base_tv, base_tv_tr = val_tv(W0), float(tv_topk(Ytr, Xtr @ W0.t()).mean())
            best = (base_tv, 0, W0.clone(), None, "orig")
            for cand in args.grid.split(","):
                rank, lr = int(cand.split(":")[0]), float(cand.split(":")[1])
                b = fit(rank, lr, False)
                if b[0] < best[0]:
                    best = b + (cand,)
            Wb = best[2]
            q_tv = val_tv(rtn_w8(Wb))
            tr_tv = float(tv_topk(Ytr, Xtr @ Wb.t()).mean())
            out[K][j] = Wb.to(torch.bfloat16).cpu()
            m = dict(val_tv_orig=base_tv, val_tv_distilled=best[0], val_tv_distilled_w8=q_tv, cand=best[4],
                     train_tv_orig=base_tv_tr, train_tv_distilled=tr_tv, best_step=best[1],
                     n_train=int(Xtr.shape[0]), n_val=int(Xva.shape[0]))
            line = (f"K={K} codebook {j + 1:2d}: val TV {base_tv:.4f} -> {best[0]:.4f} (W8 {q_tv:.4f}, step {best[1]}), "
                    f"train {base_tv_tr:.4f} -> {tr_tv:.4f}  [{best[4]}]")
            if has_codes and args.code_grid:
                bc = (float("inf"),)
                for lr in args.code_grid.split(","):  # W keeps the small lr of the plain fit, U gets its own
                    b = fit(0, args.code_wlr, True, float(lr))
                    if b[0] < bc[0]:
                        bc = b + (lr,)
                qc = val_tv(rtn_w8(bc[2]), bc[3].to(torch.bfloat16).float())
                outc[K][j] = (bc[2].to(torch.bfloat16).cpu(), bc[3].to(torch.bfloat16).cpu())
                m.update(val_tv_code=bc[0], val_tv_code_w8=qc, code_lr=bc[4], code_step=bc[1])
                line += f"  | +code: {bc[0]:.4f} (W8 {qc:.4f}, lr {bc[4]}, step {bc[1]})"
            metrics[f"K{K}|cb{j + 1}"] = m
            print(line, flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(heads=out, heads_code=outc, metrics=metrics, args=vars(args), sentences=len(sents)), args.out)
    json.dump(dict(metrics=metrics, args=vars(args), seconds=time.time() - t0),
              open(Path(args.out).with_suffix(".json"), "w"), indent=1)
    print(f"-> {args.out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
