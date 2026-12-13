"""CPU stand-ins for the GPU-only pieces, so the batched decode path (bserve.BatchCP / BatchTalker / BShim) can be wired
and checked end to end on a machine without CUDA.

* ``patch_bserve(bs)`` replaces NVRTC/driver launches by Python reference kernels: BLaunch keeps its bound ctypes args,
  pointers are resolved back to tensors through a registry of every tensor the path hands to a launch (``_arg``) plus
  the per-call tensors (caches, inputs, outputs) registered by wrappers. The reference kernels follow the CUDA kernels'
  rounding points (prologue, q/k-norm + RoPE in bf16 steps, fp32 softmax) but not their summation order.
* ``FakeGemv``: quant_lab Gemv stand-in (rows, k, group, q, scale) with the same packed formats; ``RefShim``: the
  row-wise quantized reference for any number of one-token rows (what B independent B = 1 runs would compute).
* ``flash_ref``: torch flash_attn_with_kvcache for FastTalkerGenerator on CPU.
* ``det_sample``: deterministic stand-in for the Triton sampler with the same (seed, call_id, row, col) addressing.
"""
from __future__ import annotations

import ctypes as ct
import types

import torch
import torch.nn.functional as TF

import bserve_ref as R

bf = torch.bfloat16


def rbf(x):
    return x.to(bf).float()


# ---------------------------------------------------------------------------------------------------------------------
class Registry:
    def __init__(self):
        self.items = {}

    def add(self, t):
        if isinstance(t, torch.Tensor):
            st = t.untyped_storage()
            self.items[st.data_ptr()] = (st, st.nbytes())
        return t

    def view(self, addr, dtype, n=None):
        for base, (st, nbytes) in self.items.items():
            if base <= addr < base + nbytes:
                es = torch.empty(0, dtype=dtype).element_size()
                off = addr - base
                assert off % es == 0
                cnt = (nbytes - off) // es if n is None else n
                return torch.empty(0, dtype=dtype).set_(st, off // es, (cnt,))
        raise KeyError(f"unregistered pointer {addr:#x}")


REG = Registry()


def _v(a):
    return a.value if isinstance(a, (ct.c_void_p, ct.c_int, ct.c_float)) else a


# ---------------------------------------------------------------------------------------------------------------------
# reference kernels (args exactly as bound by bserve)
# ---------------------------------------------------------------------------------------------------------------------
WMAP = {}       # packed weight pointer -> dequantized fp32 [rows, K]


def k_gemv(defs, grid, args):
    K, pro, bm = defs["K"], defs["PRO"], defs["BM"]
    x, r, nw, xo, w, scale, y, rows, eps = [_v(a) for a in args]
    W = WMAP[w]
    kin = 2 * K if pro == 2 else K
    X = REG.view(x, bf, bm * kin).view(bm, kin)
    Rr = REG.view(r, bf, bm * K).view(bm, K) if r else None
    N = REG.view(nw, bf, K) if nw else None
    act = R.prologue_ref(pro, X, Rr, N, eps)
    if pro == 1 and xo and r:
        REG.view(xo, bf, bm * K).view(bm, K).copy_((X.float() + Rr.float()).to(bf))
    Y = REG.view(y, bf, bm * rows).view(bm, rows)
    for m in range(bm):                    # row by row: a row's result must not depend on BM (like the mma kernels)
        Y[m] = (act[m:m + 1].float() @ W.T)[0].to(bf)


def _norm_rope(v, w, c, s, eps):
    """v fp32 [..., 128]; kernel order: rbf(rbf(v * rstd) * w), then rbf(rbf(v c) + rbf(rot(v) s))"""
    rstd = 1.0 / torch.sqrt((v * v).sum(-1, keepdim=True) / 128 + eps)
    n = rbf(rbf(v * rstd) * w)
    rot = torch.cat([-n[..., 64:], n[..., :64]], -1)
    return rbf(rbf(n * c) + rbf(rot * s))


def _attend(q, K, V, scale):
    """q [nh, 128], K/V [n+1, nkv, 128] fp32 -> [nh, 128] (fp32 softmax)."""
    nh = q.shape[0]
    kv = torch.arange(nh) // 2
    sc = torch.einsum("hd,nhd->hn", q, K[:, kv]) * scale
    p = torch.softmax(sc, -1)
    return torch.einsum("hn,nhd->hd", p, V[:, kv])


def k_cp_attn(defs, grid, args):
    qkv, qn, kn, cosT, sinT, kc, vc, seqlen, out, cap, eps, scale = [_v(a) for a in args]
    B = grid[1]
    Q = REG.view(qkv, bf, B * 4096).view(B, 4096).float()
    KC = REG.view(kc, bf, B * cap * 1024).view(B, cap, 8, 128)
    VC = REG.view(vc, bf, B * cap * 1024).view(B, cap, 8, 128)
    SL = REG.view(seqlen, torch.int32, B)
    O = REG.view(out, bf, B * 2048).view(B, 2048)
    wq, wk = REG.view(qn, bf, 128).float(), REG.view(kn, bf, 128).float()
    for b in range(B):
        n = int(SL[b])
        c = REG.view(cosT + n * 256, bf, 128).float(); s = REG.view(sinT + n * 256, bf, 128).float()
        q = _norm_rope(Q[b, :2048].view(16, 128), wq, c, s, eps)
        k = _norm_rope(Q[b, 2048:3072].view(8, 128), wk, c, s, eps)
        v = Q[b, 3072:].view(8, 128)
        KC[b, n] = k.to(bf); VC[b, n] = v.to(bf)
        Kf = torch.cat([KC[b, :n].float(), k[None]]); Vf = torch.cat([VC[b, :n].float(), v[None]])
        O[b] = _attend(q, Kf, Vf, scale).reshape(-1).to(bf)


def k_cp_attn_pre(defs, grid, args):
    qkv, qn, kn, cosT, sinT, kc, vc, out, nb, cap, eps, scale = [_v(a) for a in args]
    B = grid[1]
    assert nb == B
    Q = REG.view(qkv, bf, 2 * B * 4096).view(2, B, 4096).float()
    KC = REG.view(kc, bf, B * cap * 1024).view(B, cap, 8, 128)
    VC = REG.view(vc, bf, B * cap * 1024).view(B, cap, 8, 128)
    O = REG.view(out, bf, 2 * B * 2048).view(2, B, 2048)
    wq, wk = REG.view(qn, bf, 128).float(), REG.view(kn, bf, 128).float()
    for b in range(B):
        qs, ks, vs = [], [], []
        for m in range(2):
            c = REG.view(cosT + m * 256, bf, 128).float(); s = REG.view(sinT + m * 256, bf, 128).float()
            qs.append(_norm_rope(Q[m, b, :2048].view(16, 128), wq, c, s, eps))
            ks.append(_norm_rope(Q[m, b, 2048:3072].view(8, 128), wk, c, s, eps))
            vs.append(Q[m, b, 3072:].view(8, 128))
            KC[b, m] = ks[m].to(bf); VC[b, m] = vs[m].to(bf)
        O[0, b] = vs[0][torch.arange(16) // 2].reshape(-1).to(bf)
        O[1, b] = _attend(qs[1], torch.stack(ks), torch.stack(vs), scale).reshape(-1).to(bf)


def k_talk_attn(defs, grid, args):
    qkv, qn, kn, cosT, sinT, kc, vc, seqlen, out, ws, cnt, cap, eps, scale = [_v(a) for a in args]
    B = grid[2]
    Q = REG.view(qkv, bf, B * 4096).view(B, 4096).float()
    KC = REG.view(kc, bf, B * cap * 1024).view(B, cap, 8, 128)
    VC = REG.view(vc, bf, B * cap * 1024).view(B, cap, 8, 128)
    SL = REG.view(seqlen, torch.int32, B)
    O = REG.view(out, bf, B * 2048).view(B, 2048)
    wq, wk = REG.view(qn, bf, 128).float(), REG.view(kn, bf, 128).float()
    for b in range(B):
        n = int(SL[b])
        c = REG.view(cosT + n * 256, bf, 128).float(); s = REG.view(sinT + n * 256, bf, 128).float()
        q = _norm_rope(Q[b, :2048].view(16, 128), wq, c, s, eps)
        k = _norm_rope(Q[b, 2048:3072].view(8, 128), wk, c, s, eps)
        v = Q[b, 3072:].view(8, 128)
        KC[b, n] = k.to(bf); VC[b, n] = v.to(bf)
        Kf = torch.cat([KC[b, :n].float(), k[None]]); Vf = torch.cat([VC[b, :n].float(), v[None]])
        O[b] = _attend(q, Kf, Vf, scale).reshape(-1).to(bf)


def k_add_rmsnorm(defs, grid, args):
    x, r, w, s_out, y, eps = [_v(a) for a in args]
    B = grid[0]
    X = REG.view(x, bf, B * 1024).view(B, 1024); Rr = REG.view(r, bf, B * 1024).view(B, 1024)
    s = (X.float() + Rr.float()).to(bf)
    W = REG.view(w, bf, 1024)
    if s_out:
        REG.view(s_out, bf, B * 1024).view(B, 1024).copy_(s)
    REG.view(y, bf, B * 1024).view(B, 1024).copy_(R.prologue_ref(1, s, None, W, eps))


def det_noise(seed, call_id, B, V):
    """deterministic 'Gumbel' noise addressed like the Triton sampler: (call_id * 4096 + row) * V + col, keyed by seed"""
    idx = (call_id * 4096 + torch.arange(B)[:, None]) * V + torch.arange(V)[None]
    h = (idx * 2654435761 + int(seed) * 40503) % 1000003
    return (h.double() / 1000003.0 * 3.0)


def det_sample(logits, temperature, top_k, seed, call_id):
    B, V = logits.shape
    x = logits.float() / (temperature or 1.0)
    kth = torch.topk(x, top_k, -1).values[:, -1:]
    sc = torch.where(x >= kth, x.double() + det_noise(int(seed.view(-1)[0]), call_id, B, V), torch.tensor(-float("inf"), dtype=torch.float64))
    return sc.argmax(-1)


def k_sample(defs, grid, args):
    logits, lstride, seedp, call_id, inv_temp, top_k, table, emb_out, estride, x_out, code_out, cstride = [_v(a) for a in args]
    B, V = grid[0], defs["SV"]
    L = REG.view(logits, bf, B * lstride).view(B, lstride)[:, :V]
    seed = REG.view(seedp, torch.int64, 1)
    code = det_sample(L.float() * inv_temp, 1.0, top_k, seed, call_id)
    T = REG.view(table, bf, V * 1024).view(V, 1024)
    E = REG.view(emb_out, bf, (B - 1) * estride + 1024)
    C = REG.view(code_out, torch.int64, (B - 1) * cstride + 1)
    for b in range(B):
        c = int(code[b])
        C[b * cstride] = c
        E[b * estride: b * estride + 1024] = T[c]
        if x_out:
            REG.view(x_out + b * 2048, bf, 1024).copy_(T[c])


KERNELS = {"tcb_gemv": k_gemv, "tc8b_gemv": k_gemv, "kvb_gemv": k_gemv, "cpb_attn": k_cp_attn, "cpb_attn_pre": k_cp_attn_pre,
           "talkb_attn": k_talk_attn, "k_add_rmsnorm": k_add_rmsnorm, "kb_sample": k_sample}
CALLS = {}


def patch_bserve(bs, monkeypatch):
    def fake_fn(device, name, defs, smem=0):
        return None, types.SimpleNamespace(name=name, defs=dict(defs))

    orig_arg = bs._arg

    def reg_arg(a):
        REG.add(a)
        return orig_arg(a)

    def call(self):
        CALLS[self.fn.name] = CALLS.get(self.fn.name, 0) + 1
        KERNELS[self.fn.name](self.fn.defs, self.grid, self.args)

    orig_bop_init = bs.BOp.__init__

    def bop_init(self, op, kind):
        orig_bop_init(self, op, kind)
        REG.add(self.w)
        WMAP[self.w.data_ptr()] = op.dequant()

    monkeypatch.setattr(bs, "_fn", fake_fn)
    monkeypatch.setattr(bs, "_arg", reg_arg)
    monkeypatch.setattr(bs.BLaunch, "__call__", call)
    monkeypatch.setattr(bs.BOp, "__init__", bop_init)
    monkeypatch.setattr(bs, "pdl_on", lambda dev=None: False)
    # per-call tensors: caches, inputs, outputs
    cp_call, tk_call = bs.BatchCP.__call__, bs.BatchTalker.__call__

    def cp_wrap(self, past_hidden, tok0, cp_k, cp_v, cfg):
        for t in list(cp_k) + list(cp_v) + list(self.sl) + [self.g._seed]:
            REG.add(t)
        return cp_call(self, past_hidden, tok0, cp_k, cp_v, cfg)

    def tk_wrap(self, x, kc, vc, sl, pos):
        for t in list(kc) + list(vc) + [x, sl]:
            REG.add(t)
        return tk_call(self, x, kc, vc, sl, pos)

    monkeypatch.setattr(bs.BatchCP, "__call__", cp_wrap)
    monkeypatch.setattr(bs.BatchTalker, "__call__", tk_wrap)
    orig_empty = torch.empty

    def empty(*a, **k):                   # BatchTalker's output and BOp outputs: register every new tensor
        return REG.add(orig_empty(*a, **k))
    monkeypatch.setattr(bs.torch, "empty", empty, raising=False)
    orig_new_empty = torch.Tensor.new_empty
    monkeypatch.setattr(torch.Tensor, "new_empty", lambda self, *a, **k: REG.add(orig_new_empty(self, *a, **k)))


# ---------------------------------------------------------------------------------------------------------------------
# quant ops and reference shim
# ---------------------------------------------------------------------------------------------------------------------
class FakeGemv:
    def __init__(self, w, bits):
        w = w.float()
        self.rows, self.k = w.shape
        self.device = w.device
        if bits == 4:
            self.group = 64
            g = w.view(self.rows, -1, 64)
            s = g.abs().amax(-1).clamp_min(1e-8) / 7
            codes = torch.clamp(torch.round(g / s[..., None]), -8, 7).to(torch.int8).view(self.rows, self.k)
            q = (codes + 8).to(torch.uint8)
            self.q = (q[:, ::2] | (q[:, 1::2] << 4)).contiguous()
            self.scale = s.float().contiguous()
        else:
            self.group = 0
            s = w.abs().amax(-1).clamp_min(1e-8) / 127
            self.q = torch.clamp(torch.round(w / s[:, None]), -127, 127).to(torch.int8).contiguous()
            self.scale = s.float().contiguous()
        self._W = self.dequant()

    def dequant(self):
        return (R.dequant_w4(self.q, self.scale) if self.group else R.dequant_w8(self.q, self.scale)).float()

    def rows_call(self, x2):
        return (x2.float() @ self._W.T).to(bf)


class RefShim:
    """Row-wise quantized reference: one-token-per-sequence (any rows) and CP 2-token prefill go through the dequantized
    weight with fp32 accumulation; Talker prefill keeps BF16 (same rule as quant_lab's shim)."""

    def __init__(self, ops, prefill):
        self.ops, self.prefill = ops, prefill

    def __getattr__(self, name):
        return getattr(TF, name)

    def linear(self, x, w, b=None):
        op = self.ops.get(id(w))
        if op is not None and b is None:
            one = x.dim() == 2 or x.shape[-2] == 1
            pre = x.dim() == 3 and x.shape[-2] == 2 and id(w) in self.prefill
            if one or pre:
                return op.rows_call(x.reshape(-1, op.k)).view(*x.shape[:-1], op.rows)
        return TF.linear(x, w, b)


def flash_ref(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None, causal=True, num_splits=0):
    B, S, nh, hd = q.shape
    nkv = k_cache.shape[2]
    out = torch.empty_like(q)
    for b in range(B):
        n = int(cache_seqlens[b])
        k_cache[b, n:n + S] = k[b]; v_cache[b, n:n + S] = v[b]
        K = k_cache[b, :n + S].float(); V = v_cache[b, :n + S].float()
        rep = nh // nkv
        K = K.repeat_interleave(rep, 1); V = V.repeat_interleave(rep, 1)
        sc = torch.einsum("shd,nhd->hsn", q[b].float(), K) / hd ** 0.5
        mask = torch.arange(n + S)[None, :] > (n + torch.arange(S))[:, None]
        sc = sc.masked_fill(mask[None], -float("inf"))
        out[b] = torch.einsum("hsn,nhd->shd", torch.softmax(sc, -1), V).to(q.dtype)
    return out
