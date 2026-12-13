"""Generic symmetric weight-only quantizers (any bit width / group size) for the lab.

Everything works on fp32 [N, K] matrices on the GPU and returns the integer codes plus the scales, so the
same code feeds fake-quant sensitivity sweeps and real packed kernels (4-bit offset-binary / int8).
Methods: rtn (absmax), clip (activation-weighted scale search, no GPTQ), gptq (Hessian error feedback,
optionally with the clipped scales). GPTAQ-style asymmetric terms for the CP live in gptaq.py.
"""
import torch

CLIP_RATIOS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5)


def _grouped(W, group):
    n, k = W.shape
    g = k if group in (-1, 0) else group
    assert k % g == 0, (k, g)
    return W.reshape(n, k // g, g), g


def absmax_scales(W, qmax, group):
    G, _ = _grouped(W, group)
    return (G.abs().amax(-1) / qmax).clamp_min_(1e-12)          # [N, K/g]


def clip_scales(W, scales, qmax, group, diag):
    """Pick per-group scale ratio minimizing sum_k diag_k * (w - q(w))^2 (weight-only if diag is ones)."""
    G, g = _grouped(W, group)
    d = diag.reshape(-1, g)                                      # [K/g, g]
    best, best_err = scales.clone(), torch.full_like(scales, float("inf"))
    for r in CLIP_RATIOS:
        s = scales * r
        step = s[..., None]
        res = (G / step).round_().clamp_(-qmax, qmax).mul_(step).sub_(G)
        err = (res.square_() * d[None]).sum(-1)
        better = err < best_err
        best = torch.where(better, s, best)
        best_err = torch.minimum(best_err, err)
    return best


def rtn_codes(W, scales, qmax, group):
    G, g = _grouped(W, group)
    q = (G / scales[..., None]).round_().clamp_(-qmax, qmax)
    return q.reshape(W.shape).to(torch.int8)


def dequant(codes, scales, group):
    n, k = codes.shape
    g = k if group in (-1, 0) else group
    return (codes.float().reshape(n, k // g, g) * scales[..., None]).reshape(n, k)


def inverse_gram_factor(gram, damping):
    """U (upper) with H^-1 = U^T U, H damped by `damping` * mean diag."""
    rev = gram.flip((0, 1)).clone()
    diag = rev.diagonal()
    d = max(damping * diag.mean().item(), torch.finfo(gram.dtype).tiny)
    applied = 0.0
    for _ in range(5):
        diag.add_(d - applied)
        lower, info = torch.linalg.cholesky_ex(rev)
        if info.item() == 0:
            eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
            return torch.linalg.solve_triangular(lower, eye, upper=False).flip((0, 1))
        applied = d
        d *= 10
    raise RuntimeError("Gram factorization failed")


@torch.no_grad()
def gptq_codes(W, gram, scales, qmax, group, damping=0.01, block=128, cross=None, alpha=1.0):
    """Standard GPTQ column-by-column rounding with fixed (pre-chosen) group scales."""
    n, k = W.shape
    g = k if group in (-1, 0) else group
    U = inverse_gram_factor(gram, damping)
    asym = None
    if cross is not None:   # GPTAQ (arXiv 2504.02692, Alg. 1): cross = E[(x_ref - x_act)^T x_act]
        asym = alpha * (((cross @ U.T).triu_(diagonal=1)) @ U)
    work = W.T.clone().contiguous()                              # [K, N]: row = input column
    codes = torch.empty((k, n), dtype=torch.int8, device=W.device)
    errs = work.new_empty((block, n))
    for s in range(0, k, block):
        e = min(s + block, k)
        be = errs[: e - s]
        for c in range(s, e):
            sc = scales[:, c // g]
            src = work[c]
            q = (src / sc).round_().clamp_(-qmax, qmax)
            codes[c] = q.to(torch.int8)
            err = (src - q * sc) / U[c, c]
            be[c - s] = err
            if c + 1 < e:
                work[c + 1:e].addr_(U[c, c + 1:e], err, alpha=-1)
                if asym is not None:
                    work[c + 1:e].addr_(asym[c, c + 1:e], src)
        if e < k:
            work[e:].addmm_(U[s:e, e:].T, be, alpha=-1)
            if asym is not None:
                work[e:].addmm_(asym[s:e, e:].T, work[s:e])
    return codes.T.contiguous()


@torch.no_grad()
def quantize(W, bits, group, method="rtn", gram=None, damping=0.01, cross=None, alpha=1.0):
    """W [N,K] -> (codes int8 [N,K], scales fp32 [N,K/g]). Symmetric, qmax = 2^(bits-1)-1."""
    W = W.float()
    qmax = 2 ** (bits - 1) - 1
    s = absmax_scales(W, qmax, group)
    if method == "rtn":
        return rtn_codes(W, s, qmax, group), s
    diag = gram.diagonal() if gram is not None else torch.ones(W.shape[1], device=W.device)
    if method in ("clip", "clip-gptq", "clip-gptaq"):
        s = clip_scales(W, s, qmax, group, diag)
    if method == "clip":
        return rtn_codes(W, s, qmax, group), s
    if method in ("gptq", "clip-gptq"):
        return gptq_codes(W, gram, s, qmax, group, damping), s
    if method in ("gptaq", "clip-gptaq"):
        return gptq_codes(W, gram, s, qmax, group, damping, cross=cross, alpha=alpha), s
    raise ValueError(method)


def fake_quant(W, bits, group, method="rtn", gram=None, damping=0.01, cross=None):
    if bits >= 16:
        return W
    if method.startswith(("sinq", "nvfp4", "nf4", "keep")):
        import frontier
        return frontier.fake_quant(W, method, group, gram).to(W.dtype)
    codes, s = quantize(W, bits, group, method, gram, damping, cross)
    return dequant(codes, s, group).to(W.dtype)


def weight_bytes(n, k, bits, group, scale_bytes=4):
    """Bytes read per use of an [n,k] projection."""
    if bits >= 16:
        return n * k * 2
    g = k if group in (-1, 0) else group
    return n * k * bits / 8 + n * (k // g) * scale_bytes
