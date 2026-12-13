# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""Small fused kernels for the fast decode path.

At batch size 1 a decoder layer is dominated by tiny element-wise ops (RMSNorm alone is
pow/mean/add/rsqrt/mul/cast/mul = 7 kernels). Each kernel moves only a few KB, so the cost is
launch latency + GPU pipeline bubbles, not bandwidth. These Triton kernels fuse each group into one
launch:

  * ``rmsnorm``        : RMSNorm                                  (7 kernels -> 1)
  * ``add_rmsnorm``    : residual add + RMSNorm                   (8 kernels -> 1)
  * ``qk_norm_rope``   : per-head q/k RMSNorm + rotary embedding,
                         in place on the fused qkv buffer         (~30 kernels -> 1)
  * ``silu_mul``       : SiLU(gate) * up                          (3 kernels -> 1)

Each kernel reproduces the bf16 rounding points of the PyTorch reference so results match the
original model as closely as possible. ``*_ref`` functions are the pure-PyTorch equivalents.
NOTE: kernels are launched with ``enable_fp_fusion=False``. Otherwise Triton contracts
``round_bf16(a*b) + c`` into ``fma.rn.bf16x2``, dropping a rounding step and causing 1-ulp
mismatches vs PyTorch in ~25% of RoPE outputs.
"""
import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


# ----------------------------------------------------------------------------------------------
# PyTorch references (numerically identical to the HF modules)
# ----------------------------------------------------------------------------------------------
def rmsnorm_ref(x, w, eps):
    xf = x.float()
    var = xf.pow(2).mean(-1, keepdim=True)
    return w * (xf * torch.rsqrt(var + eps)).to(x.dtype)


def add_rmsnorm_ref(x, r, w, eps):
    s = x + r
    return s, rmsnorm_ref(s, w, eps)


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def qk_norm_rope_ref(q, k, qn, kn, cos, sin, eps):
    """q: [B,S,nh,hd], k: [B,S,nkv,hd], cos/sin: [B,S,hd]."""
    q = rmsnorm_ref(q, qn, eps)
    k = rmsnorm_ref(k, kn, eps)
    c = cos.unsqueeze(2)
    s = sin.unsqueeze(2)
    return q * c + _rotate_half(q) * s, k * c + _rotate_half(k) * s


# ----------------------------------------------------------------------------------------------
# Triton kernels
# ----------------------------------------------------------------------------------------------
if HAS_TRITON:

    @triton.jit
    def _rmsnorm_kernel(X, W, Y, stride_x, stride_y, N, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        y = (x * rstd).to(Y.dtype.element_ty).to(tl.float32) * w
        tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _add_rmsnorm_kernel(X, R, W, S, Y, stride_x, stride_r, stride_s, stride_y, N, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < N
        x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R + row * stride_r + cols, mask=mask, other=0.0).to(tl.float32)
        s = (x + r).to(S.dtype.element_ty)
        tl.store(S + row * stride_s + cols, s, mask=mask)
        sf = s.to(tl.float32)
        var = tl.sum(sf * sf, axis=0) / N
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        y = (sf * rstd).to(Y.dtype.element_ty).to(tl.float32) * w
        tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _qk_norm_rope_kernel(
        QKV, QW, KW, COS, SIN,
        stride_tok, n_q_heads, eps,
        HALF: tl.constexpr,
    ):
        # grid = (num_tokens, n_q_heads + n_kv_heads); operates in place on the q/k part of qkv
        tok = tl.program_id(0)
        head = tl.program_id(1)
        D: tl.constexpr = 2 * HALF
        offs = tl.arange(0, HALF)
        base = QKV + tok * stride_tok + head * D
        x1 = tl.load(base + offs).to(tl.float32)
        x2 = tl.load(base + HALF + offs).to(tl.float32)
        is_q = head < n_q_heads
        w1 = tl.where(is_q, tl.load(QW + offs), tl.load(KW + offs)).to(tl.float32)
        w2 = tl.where(is_q, tl.load(QW + HALF + offs), tl.load(KW + HALF + offs)).to(tl.float32)
        var = (tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / D
        rstd = 1.0 / tl.sqrt(var + eps)
        dt = QKV.dtype.element_ty
        n1 = ((x1 * rstd).to(dt).to(tl.float32) * w1).to(dt).to(tl.float32)
        n2 = ((x2 * rstd).to(dt).to(tl.float32) * w2).to(dt).to(tl.float32)
        c1 = tl.load(COS + tok * D + offs).to(tl.float32)
        c2 = tl.load(COS + tok * D + HALF + offs).to(tl.float32)
        s1 = tl.load(SIN + tok * D + offs).to(tl.float32)
        s2 = tl.load(SIN + tok * D + HALF + offs).to(tl.float32)
        # out = x*cos + rotate_half(x)*sin, with the same bf16 rounding points as PyTorch
        o1 = (n1 * c1).to(dt).to(tl.float32) + (-n2 * s1).to(dt).to(tl.float32)
        o2 = (n2 * c2).to(dt).to(tl.float32) + (n1 * s2).to(dt).to(tl.float32)
        tl.store(base + offs, o1.to(dt))
        tl.store(base + HALF + offs, o2.to(dt))

    @triton.jit
    def _silu_mul_kernel(GU, OUT, stride_gu, stride_out, N, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = cols < N
        g = tl.load(GU + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(GU + row * stride_gu + N + cols, mask=mask, other=0.0).to(tl.float32)
        dt = OUT.dtype.element_ty
        sg = (g / (1.0 + tl.exp(-g))).to(dt).to(tl.float32)
        tl.store(OUT + row * stride_out + cols, (sg * u).to(dt), mask=mask)


def _rows(x):
    return x.reshape(-1, x.shape[-1])


def rmsnorm(x, w, eps):
    x2 = _rows(x)
    y = torch.empty_like(x2)
    N = x2.shape[-1]
    _rmsnorm_kernel[(x2.shape[0],)](x2, w, y, x2.stride(0), y.stride(0), N, eps,
                                    BLOCK=triton.next_power_of_2(N), num_warps=4, enable_fp_fusion=False)
    return y.view(x.shape)


def add_rmsnorm(x, r, w, eps):
    x2, r2 = _rows(x), _rows(r)
    s = torch.empty_like(x2)
    y = torch.empty_like(x2)
    N = x2.shape[-1]
    _add_rmsnorm_kernel[(x2.shape[0],)](x2, r2, w, s, y, x2.stride(0), r2.stride(0), s.stride(0), y.stride(0),
                                        N, eps, BLOCK=triton.next_power_of_2(N), num_warps=4,
                                        enable_fp_fusion=False)
    return s.view(x.shape), y.view(x.shape)


def qk_norm_rope(q, k, qn, kn, cos, sin, eps):
    """In-place on the fused qkv buffer. q/k must be views produced by splitting ``qkv`` along the
    last dim, laid out [q heads | k heads | v heads] per token (as in fast_generate)."""
    B, S, nh, D = q.shape
    nkv = k.shape[2]
    assert k.data_ptr() == q.data_ptr() + nh * D * q.element_size(), "q/k must be adjacent views of qkv"
    # stride of a size-1 dim is arbitrary in PyTorch; derive the per-token stride robustly
    stride_tok = q.stride(1) if S > 1 else q.stride(0)
    assert B == 1 or q.stride(0) == S * stride_tok, "tokens must be uniformly strided"
    # The kernel indexes COS + tok * D for tok < B * S, so cos/sin must hold one row per token. The torch
    # reference broadcasts e.g. [1, S, D] over B; expand here (no-op copy when already [B, S, D]) instead of
    # reading past the end of the table.
    cos = cos.expand(B, S, D).contiguous()
    sin = sin.expand(B, S, D).contiguous()
    _qk_norm_rope_kernel[(B * S, nh + nkv)](q, qn, kn, cos, sin, stride_tok, nh, eps, HALF=D // 2, num_warps=1,
                                                 enable_fp_fusion=False)
    return q, k


def silu_mul(gu):
    g2 = _rows(gu)
    N = g2.shape[-1] // 2
    out = torch.empty(g2.shape[0], N, device=gu.device, dtype=gu.dtype)
    BLOCK = 1024
    _silu_mul_kernel[(g2.shape[0], triton.cdiv(N, BLOCK))](g2, out, g2.stride(0), out.stride(0), N,
                                                           BLOCK=BLOCK, num_warps=4, enable_fp_fusion=False)
    return out.view(*gu.shape[:-1], N)


# ----------------------------------------------------------------------------------------------
# Fused sampling: temperature -> top-k -> softmax -> sample, one program per row
# ----------------------------------------------------------------------------------------------
# torch reference costs ~6-8 kernels per call (topk = gatherTopK + radix sort, softmax, exponential_,
# div, argmax) ~= 30 us; the code predictor samples 15x per frame. Here:
#   * k-th largest value via a 32-step radix select on order-preserving uint32 keys (no sort);
#   * sampling via the Gumbel-max trick: argmax(logit/T + Gumbel) over the kept set, which is
#     distributed exactly like multinomial(softmax(logit/T restricted to top-k)).
# The RNG seed is read from a device tensor so the kernel can live inside a CUDA graph; the caller
# bumps the seed once per replay and passes a distinct static ``call_id`` for every call site.
if HAS_TRITON:

    @triton.jit
    def _sample_topk_kernel(LOGITS, OUT, SEED, stride_l, V, inv_temp, top_k, call_id,
                            BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < V
        x = tl.load(LOGITS + row * stride_l + cols, mask=mask, other=float("-inf")).to(tl.float32)
        x = x * inv_temp
        # order-preserving float -> uint32 key
        bits = x.to(tl.uint32, bitcast=True)
        sign = (bits >> 31) != 0
        key = tl.where(sign, ~bits, bits | 0x80000000)
        key = tl.where(mask, key, 0)
        # radix select: largest t with count(key >= t) >= top_k  ==> t = key of k-th largest
        t = tl.zeros((), dtype=tl.uint32)
        for b in tl.static_range(31, -1, -1):
            cand = t | (1 << b)
            cnt = tl.sum((key >= cand).to(tl.int32), axis=0)
            t = tl.where(cnt >= top_k, cand, t)
        keep = (key >= t) & mask
        seed = tl.load(SEED)
        u = tl.rand(seed, (call_id * 4096 + row) * BLOCK + cols)
        u = tl.maximum(u, 1e-20)
        g = -tl.log(-tl.log(u))
        score = tl.where(keep, x + g, float("-inf"))
        idx = tl.argmax(score, axis=0)
        tl.store(OUT + row, idx.to(tl.int64))


def sample_topk(logits, temperature, top_k, seed, call_id):
    """logits: [B, V] (any float dtype). seed: int64 device tensor [1]. Returns int64 [B]."""
    B, V = logits.shape
    out = torch.empty(B, dtype=torch.long, device=logits.device)
    k = top_k if (top_k is not None and 0 < top_k < V) else V
    t = temperature if temperature else 1.0
    _sample_topk_kernel[(B,)](logits, out, seed, logits.stride(0), V, 1.0 / t, k, call_id,
                              BLOCK=triton.next_power_of_2(V), num_warps=4)
    return out
