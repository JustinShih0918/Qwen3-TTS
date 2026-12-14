# coding=utf-8
"""W8A16 dequant-GEMM for the Talker prefill (HANDOFF §6 #3).

With the quantized configs (``...+T8``) the Talker decode reads int8 weights (quant_lab ``Gemv``: per-output-row int8
codes + fp32 scale), but every call with more than one row - the prefill (L = prompt length, 20-70 rows), the batch
engine's per-request admission prefill - falls back to ``F.linear`` on the BF16 copy: it streams 874 MB of BF16 Talker
weights per prefill (0.95 ms at the 4090's ~920 GB/s), while the int8 copy is half of that.

``w8_gemm`` (Triton): y[m, n] = s[n] * sum_k x[m, k] * q[n, k]; the int8 tile is converted to bf16 in registers (exact:
|q| <= 127), the product runs on Tensor Cores with fp32 accumulation, the per-row scale is applied in the epilogue.
``install(tts)`` wraps the quant_lab shim (``FG.F``) so that Talker weights with a W8 Gemv and 2 <= rows <= ``max_rows``
go through it. Numerics: prefill now uses the same (quantized) weights as the decode steps, so the K/V written by the
prefill differ from the BF16-prefill ones -> not bit-identical to the current path; checked by teacher-forced TV.

usage: import w8_prefill; w8_prefill.install(tts)   (after real.install / kopt_cp.install; before prefill graph capture)
       env PF_W8=1 in the prefill_lab benches (pcommon.apply_variant variants "+w8")
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


WS_FLOATS = 1 << 22   # split-K fp32 partials (16 MB per device), see _w8_gemm_kernel
N_CNT = 1 << 13        # per-output-tile arrival counters (self-resetting)
_WS = {}


def _workspace(dev):
    key = (dev.type, dev.index)
    if key not in _WS:
        _WS[key] = (torch.empty(WS_FLOATS, dtype=torch.float32, device=dev),
                    torch.zeros(N_CNT, dtype=torch.int32, device=dev))
    return _WS[key]


def _configs():
    cs = []
    for bm, bn, bk, w, st, sp in [(16, 64, 128, 4, 4, 1), (32, 64, 128, 4, 4, 1), (64, 64, 64, 4, 4, 1),
                                  (64, 128, 64, 4, 3, 1), (16, 32, 256, 4, 3, 1), (32, 128, 64, 4, 4, 1),
                                  # split-K: the N = 1024 matrices (o, down) give only 8-32 tiles for 128 SMs
                                  (16, 64, 128, 4, 4, 2), (16, 64, 128, 4, 4, 4), (32, 64, 128, 4, 4, 4),
                                  (64, 64, 64, 4, 4, 2), (64, 64, 64, 4, 4, 4), (64, 64, 128, 4, 3, 8),
                                  (16, 128, 128, 4, 3, 4), (32, 32, 128, 2, 4, 4), (64, 32, 128, 4, 3, 4),
                                  (64, 128, 64, 8, 3, 2)]:
        cs.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "SPLIT": sp}, num_warps=w, num_stages=st))
    return cs


def _prune(configs, named_args, **kw):
    M, N = named_args["M"], named_args["N"]
    keep = []
    for c in configs:
        bm, bn, sp = c.kwargs["BLOCK_M"], c.kwargs["BLOCK_N"], c.kwargs["SPLIT"]
        tiles = triton.cdiv(M, bm) * triton.cdiv(N, bn)
        if sp > 1 and (tiles * sp * bm * bn > WS_FLOATS or tiles > N_CNT or tiles >= 128):
            continue  # split-K only where the plain grid under-fills the GPU, and within the workspace
        keep.append(c)
    return keep


@triton.autotune(configs=_configs(), key=["M_KEY", "N", "K", "KV_LAYOUT"], prune_configs_by={"early_config_prune": _prune})
@triton.jit
def _w8_gemm_kernel(X, Q, S, Y, WS, CNT, M, M_KEY, N, K, sxm, sym, KV_LAYOUT: tl.constexpr,
                    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT: tl.constexpr):
    """KV_LAYOUT: Q is kopt_lab's P1 interleaved W8 layout (KvOp, KOPT_GEMV=v128): per row, 8-byte unit u = k // 8 is stored
    at unit slot (it * 32 + lane) * 2 + c with it = u // 64, c = (u % 64) // 32, lane = u % 32 (row size is still K bytes).
    SPLIT > 1 (deterministic serial split-K): program (n, m, s) reduces its K range into WS[s, tile] (fp32), then bumps
    CNT[tile]; the last arrival sums the SPLIT partials in index order (independent of arrival order), applies the
    scale, stores Y and resets CNT[tile] to 0 for the next call / graph replay."""
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_k = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    m_ok = rm < M
    n_ok = rn < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_per = tl.cdiv(K, SPLIT * BLOCK_K) * BLOCK_K
    k_lo = pid_k * k_per
    k_hi = tl.minimum(k_lo + k_per, K)
    for k0 in range(k_lo, k_hi, BLOCK_K):
        kk = k0 + rk
        x = tl.load(X + rm[:, None].to(tl.int64) * sxm + kk[None, :], mask=m_ok[:, None], other=0.0)
        if KV_LAYOUT:
            u = kk // 8
            rem = u % 64
            koff = (((u // 64) * 32 + rem % 32) * 2 + rem // 32) * 8 + kk % 8
        else:
            koff = kk
        q = tl.load(Q + rn[None, :].to(tl.int64) * K + koff[:, None], mask=n_ok[None, :], other=0)  # [BK, BN]
        acc = tl.dot(x, q.to(tl.bfloat16), acc)
    out_mask = m_ok[:, None] & n_ok[None, :]
    if SPLIT == 1:
        s = tl.load(S + rn, mask=n_ok, other=0.0)
        y = acc * s[None, :]
        tl.store(Y + rm[:, None].to(tl.int64) * sym + rn[None, :], y.to(Y.dtype.element_ty), mask=out_mask)
    else:
        tile = pid_m * tl.num_programs(0) + pid_n
        ntile = tl.num_programs(0) * tl.num_programs(1)
        loc = tl.arange(0, BLOCK_M)[:, None] * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
        tl.store(WS + (pid_k * ntile + tile).to(tl.int64) * (BLOCK_M * BLOCK_N) + loc, acc)
        prev = tl.atomic_add(CNT + tile, 1, sem="acq_rel", scope="gpu")
        if prev == SPLIT - 1:
            tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for j in tl.static_range(SPLIT):
                tot += tl.load(WS + (j * ntile + tile).to(tl.int64) * (BLOCK_M * BLOCK_N) + loc, cache_modifier=".cg")
            s = tl.load(S + rn, mask=n_ok, other=0.0)
            y = tot * s[None, :]
            tl.store(Y + rm[:, None].to(tl.int64) * sym + rn[None, :], y.to(Y.dtype.element_ty), mask=out_mask)
            tl.atomic_xchg(CNT + tile, 0)


def _mkey(m):
    k = 16
    while k < m:
        k *= 2
    return k


def w8_gemm(x: torch.Tensor, q: torch.Tensor, s: torch.Tensor, kv_layout: bool = False) -> torch.Tensor:
    """x [M, K] bf16 (row stride arbitrary, unit column stride), q [N, K] int8 (or kopt KvOp interleaved storage of the
    same N * K bytes with kv_layout=True), s [N] fp32 -> [M, N] bf16."""
    M, K = x.shape
    N = s.shape[0]
    assert q.is_contiguous() and q.numel() * q.element_size() == N * K, (q.shape, q.dtype, N, K)
    assert K % 512 == 0 and x.stride(1) == 1 and x.dtype == torch.bfloat16
    q = q.view(torch.int8).view(N, K)
    ws, cnt = _workspace(x.device)
    y = torch.empty(M, N, device=x.device, dtype=x.dtype)
    grid = lambda meta: (triton.cdiv(N, meta["BLOCK_N"]), triton.cdiv(M, meta["BLOCK_M"]), meta["SPLIT"])
    _w8_gemm_kernel[grid](x, q, s, y, ws, cnt, M, _mkey(M), N, K, x.stride(0), y.stride(0), KV_LAYOUT=kv_layout,
                          enable_fp_fusion=False)
    return y


def install(tts, max_rows: int = 128):
    """Route multi-row Talker linears that have a W8 Gemv (quant_lab shim) through ``w8_gemm``. Idempotent."""
    from qwen_tts.core.models import fast_generate as FG
    shim = FG.F
    assert hasattr(shim, "ops"), "install quant_lab real.install (a ...+T8 config) first"
    g = tts.model.fast_generator
    g = getattr(g, "_g", g)  # arch_lab StreamingRunner proxy
    tids = set()
    for L in g.talker_stack.layers:
        for nm in ("qkv", "o", "gu", "down"):
            tids.add(id(getattr(L, "w_" + nm)))
    # quant_lab Gemv (q [N, K] int8) or kopt KvOp (same bytes, P1 interleaved); TcOp (Tensor Core layout) is W4 only
    w8 = {i: op for i, op in shim.ops.items() if i in tids and getattr(op, "group", None) == 0
          and type(op).__name__ in ("Gemv", "KvOp") and getattr(op, "q", None) is not None}
    assert w8, "no W8 Talker weights in the shim (config without T8?)"
    _workspace(next(iter(w8.values())).scale.device)  # allocate before any graph capture
    base = type(shim).linear.__get__(shim)

    def linear(x, w, b=None, _w8=w8, _base=base):
        op = _w8.get(id(w))
        if op is not None and b is None and x.shape[-1] == op.k:
            m = x.numel() // op.k
            if 2 <= m <= max_rows and x.dtype == torch.bfloat16:
                x2 = x.reshape(m, op.k)
                if x2.stride(1) != 1:
                    x2 = x2.contiguous()
                return w8_gemm(x2, op.q, op.scale, kv_layout=type(op).__name__ == "KvOp").view(*x.shape[:-1], op.rows)
        return _base(x, w, b)
    shim.linear = linear
    shim._w8_prefill = len(w8)
    return len(w8)


def uninstall():
    from qwen_tts.core.models import fast_generate as FG
    FG.F.__dict__.pop("linear", None)
