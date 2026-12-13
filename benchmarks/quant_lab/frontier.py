"""Frontier weight quantizers (fake-quant, return dequantized fp32): SINQ (Sinkhorn dual scale) and NVFP4 (+ Four Over Six).

SINQ (arXiv 2509.22944 idea): W ~= diag(r) Wn diag(c) with Wn row/col std balanced by Sinkhorn-Knopp iterations; Wn is then
quantized with ordinary group scales. Row scale r folds into the group scales for free; the column scale c needs an
extra elementwise multiply on the activation (or folding into a preceding RMSNorm for qkv / gate-up) -- evaluated here
for quality only. With a Gram, the scaled-space Gram is diag(c) G diag(c).
NVFP4: E2M1 values, 16-element blocks along K, per-block E4M3 scale, per-tensor fp32 scale; 4.5 bit/param.
"Four Over Six": per block pick scale mapping block-amax to 6 or to 4 (lower MSE wins).
"""
import torch
import gptq_core as qc

FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
MID = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]


def sinkhorn(W, iters=16):
    r = torch.ones(W.shape[0], 1, device=W.device); c = torch.ones(1, W.shape[1], device=W.device)
    Wn = W.clone()
    for _ in range(iters):
        s = Wn.std(1, keepdim=True).clamp_min(1e-8); Wn /= s; r *= s
        s = Wn.std(0, keepdim=True).clamp_min(1e-8); Wn /= s; c *= s
    return Wn, r, c


def fp4_round(x):
    dev = x.device
    mid = torch.tensor(MID, device=dev); grid = torch.tensor(FP4, device=dev)
    a = x.abs().clamp(max=6.0)
    return grid[torch.bucketize(a, mid)] * x.sign()


def nvfp4_scales(W, four_over_six=False, block=16):
    n, k = W.shape
    G = W.reshape(n, k // block, block)
    amax = G.abs().amax(-1).clamp_min(1e-12)
    tmax = amax.max()
    def blockscale(div):
        raw = amax / div
        st = tmax / div / 448.0
        q = (raw / st).clamp(max=448.0).to(torch.float8_e4m3fn).float() * st
        return q.clamp_min(1e-12)
    s6 = blockscale(6.0)
    if not four_over_six:
        return s6
    s4 = blockscale(4.0)
    def err(s):
        q = fp4_round(G / s[..., None]) * s[..., None]
        return (q - G).square().sum(-1)
    return torch.where(err(s4) < err(s6), s4, s6)


@torch.no_grad()
def gptq_fp4(W, gram, scales, damping=0.01, block_cols=128, g=16):
    n, k = W.shape
    U = qc.inverse_gram_factor(gram, damping)
    work = W.T.clone().contiguous()
    out = torch.empty_like(work)
    errs = work.new_empty((block_cols, n))
    for s in range(0, k, block_cols):
        e = min(s + block_cols, k); be = errs[: e - s]
        for c in range(s, e):
            sc = scales[:, c // g]; src = work[c]
            q = fp4_round(src / sc) * sc
            out[c] = q
            err = (src - q) / U[c, c]; be[c - s] = err
            if c + 1 < e:
                work[c + 1:e].addr_(U[c, c + 1:e], err, alpha=-1)
        if e < k:
            work[e:].addmm_(U[s:e, e:].T, be, alpha=-1)
    return out.T.contiguous()


@torch.no_grad()
def fake_quant(W, method, group, gram=None):
    """method: sinq | sinq-clip-gptq | sinq-gptq | nvfp4 | nvfp4-46 | nvfp4-gptq | nvfp4-46-gptq (4-bit)."""
    W = W.float()
    if method.startswith("sinq"):
        Wn, r, c = sinkhorn(W)
        sub = method[len("sinq"):].lstrip("-") or "rtn"
        gram_n = None if gram is None else gram * (c.T @ c)
        codes, s = qc.quantize(Wn, 4, group, sub, gram_n)
        return qc.dequant(codes, s, group) * r * c
    fo6 = "-46" in method
    s = nvfp4_scales(W, fo6)
    if method.endswith("gptq"):
        return gptq_fp4(W, gram, s)
    n, k = W.shape
    G = W.reshape(n, k // 16, 16)
    return (fp4_round(G / s[..., None]) * s[..., None]).reshape(n, k)


# ------------------------------------------------------------------------------------------------
# NF4 grid (16 levels, absmax-normalized per group) and keep-k massive-input-channel retention
# ------------------------------------------------------------------------------------------------
NF4 = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
       -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141506744, 0.24611230194110657, 0.33791524171928955,
       0.44070982933959961, 0.5626170039176392, 0.7229568362236450, 1.0]


def nf4_round(x):
    grid = torch.tensor(NF4, device=x.device)
    mid = (grid[1:] + grid[:-1]) / 2
    return grid[torch.bucketize(x.clamp(-1, 1), mid)]


def nf4_clip_scales(W, group, diag, clip=True):
    n, k = W.shape
    G = W.reshape(n, k // group, group)
    s0 = G.abs().amax(-1).clamp_min(1e-12)
    if not clip:
        return s0
    d = diag.reshape(-1, group)
    best, best_err = s0.clone(), torch.full_like(s0, float("inf"))
    for r in qc.CLIP_RATIOS:
        s = s0 * r
        err = ((nf4_round(G / s[..., None]) * s[..., None] - G).square() * d[None]).sum(-1)
        better = err < best_err
        best = torch.where(better, s, best); best_err = torch.minimum(best_err, err)
    return best


@torch.no_grad()
def gptq_grid(W, gram, scales, rnd, g, damping=0.01, block_cols=128):
    n, k = W.shape
    U = qc.inverse_gram_factor(gram, damping)
    work = W.T.clone().contiguous(); out = torch.empty_like(work); errs = work.new_empty((block_cols, n))
    for s in range(0, k, block_cols):
        e = min(s + block_cols, k); be = errs[: e - s]
        for c in range(s, e):
            sc = scales[:, c // g]; src = work[c]
            q = rnd(src / sc) * sc; out[c] = q
            err = (src - q) / U[c, c]; be[c - s] = err
            if c + 1 < e: work[c + 1:e].addr_(U[c, c + 1:e], err, alpha=-1)
        if e < k: work[e:].addmm_(U[s:e, e:].T, be, alpha=-1)
    return out.T.contiguous()


def _nf4(W, group, method, gram):
    n, k = W.shape
    diag = gram.diagonal() if gram is not None else torch.ones(k, device=W.device)
    s = nf4_clip_scales(W, group, diag, clip="clip" in method or "gptq" in method)
    if method.endswith("gptq"):
        return gptq_grid(W, gram, s, nf4_round, group)
    G = W.reshape(n, k // group, group)
    return (nf4_round(G / s[..., None]) * s[..., None]).reshape(n, k)


def keep_cols(gram, k):
    return gram.diagonal().topk(k).indices


_orig_fake_quant = fake_quant


@torch.no_grad()
def fake_quant(W, method, group, gram=None):   # noqa: F811  (extends the dispatcher above)
    W = W.float()
    if method.startswith("keep"):                     # keep<K>-<base>: top-K activation-energy input channels stay BF16
        head, base = method.split("-", 1)
        idx = keep_cols(gram, int(head[4:]))
        Wz = W.clone(); Wz[:, idx] = 0
        out = fake_quant(Wz, base, group, gram)
        out[:, idx] = W[:, idx]
        return out
    if method.startswith("nf4"):
        return _nf4(W, group, method, gram)
    if method.startswith(("sinq", "nvfp4")):
        return _orig_fake_quant(W, method, group, gram)
    return qc.fake_quant(W, 4, group, method, gram)
