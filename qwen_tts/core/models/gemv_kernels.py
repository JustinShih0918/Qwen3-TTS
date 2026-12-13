# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""Skinny GEMM (y = x @ W^T with few rows of x) in Triton, for decode on GPUs whose BLAS is weak there.

During decode every linear layer sees only B*S rows (1 at batch 1), so it is a matrix-vector
product: it must stream the whole weight matrix once and does almost no math. Its speed is the
achieved memory bandwidth. On an RX 9070 (RDNA4, ROCm) PyTorch's F.linear reaches only 100-380 GB/s
of 640 GB/s on the Qwen3-TTS shapes, and these GEMVs are ~90% of a decode frame. These kernels
stream W in [BLOCK_N, BLOCK_K] tiles (contiguous along K), accumulate in fp32 and are autotuned
per (N, K) shape.

  * ``gemv``       : one row (batch 1); multiply-and-reduce on the vector units
  * ``gemm_skinny``: 2-16 rows; tl.dot with the rows padded to 16 (still bandwidth bound)

``linear(x, w)`` dispatches rows <= QWEN_TTS_GEMV_MAX_ROWS (default 1) to these kernels, otherwise
to F.linear. Measured on the RX 9070 (0.6B shapes, per decode frame): batch 1, F.linear 9.02 ms vs
``gemv`` 6.33 ms; 8 and 16 rows, F.linear 8.25 / 8.26 ms vs ``gemm_skinny`` 10.30 / 9.44 ms. So only
the single-row case is routed here by default; ``gemm_skinny`` stays available for tuning. A
vector-unit multi-row variant and wider tl.dot configs were also slower than F.linear at 2-16 rows
(results/rx9070/skinny_variants_rx9070_20261213.json), so hipBLASLt keeps the batch path.
"""
import os

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False

MAX_SKINNY_ROWS = 16  # gemm_skinny pads rows to 16
MAX_ROWS = int(os.environ.get("QWEN_TTS_GEMV_MAX_ROWS", "1"))


def _autotune(**kw):
    """triton.autotune that persists the chosen config on disk when this Triton supports it, so the
    one-time search (tens of seconds over all decode shapes) is not repeated in every process."""
    try:
        return triton.autotune(cache_results=True, **kw)
    except TypeError:  # older Triton
        return triton.autotune(**kw)

if HAS_TRITON:

    def _gemv_configs():
        return [
            triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=nw)
            for bn in (2, 4, 8, 16)
            for bk in (256, 512, 1024)
            for nw in (2, 4, 8)
        ]

    @_autotune(configs=_gemv_configs(), key=["N", "K"])
    @triton.jit
    def _gemv_kernel(x_ptr, w_ptr, y_ptr, N, K, stride_wn,
                     BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        pid = tl.program_id(0)
        n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        n_ok = n < N
        acc = tl.zeros([BLOCK_N, BLOCK_K], tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            k_ok = k < K
            w = tl.load(w_ptr + n[:, None] * stride_wn + k[None, :], mask=n_ok[:, None] & k_ok[None, :], other=0.0)
            x = tl.load(x_ptr + k, mask=k_ok, other=0.0)
            acc += w.to(tl.float32) * x.to(tl.float32)[None, :]
        y = tl.sum(acc, axis=1)
        tl.store(y_ptr + n, y.to(y_ptr.dtype.element_ty), mask=n_ok)

    def _gemv_act_configs():
        # two accumulators per program, so smaller tiles than _gemv_configs to avoid register spills
        return [
            triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=nw)
            for bn in (2, 4, 8)
            for bk in (256, 512)
            for nw in (2, 4, 8)
        ]

    @_autotune(configs=_gemv_act_configs(), key=["I", "K"])
    @triton.jit
    def _gemv_silu_mul_kernel(x_ptr, w_ptr, y_ptr, I, K, stride_wn,
                              BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        """y[j] = silu(W[j] . x) * (W[I + j] . x) for the fused [gate; up] weight W [2I, K].
        g and u are rounded to the output dtype before the activation, and silu(g) again before the
        product, the same rounding points as F.linear followed by fast_kernels.silu_mul."""
        pid = tl.program_id(0)
        n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        n_ok = n < I
        acc_g = tl.zeros([BLOCK_N, BLOCK_K], tl.float32)
        acc_u = tl.zeros([BLOCK_N, BLOCK_K], tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            k_ok = k < K
            m = n_ok[:, None] & k_ok[None, :]
            x = tl.load(x_ptr + k, mask=k_ok, other=0.0).to(tl.float32)[None, :]
            wg = tl.load(w_ptr + n[:, None] * stride_wn + k[None, :], mask=m, other=0.0)
            wu = tl.load(w_ptr + (n + I)[:, None] * stride_wn + k[None, :], mask=m, other=0.0)
            acc_g += wg.to(tl.float32) * x
            acc_u += wu.to(tl.float32) * x
        dt = y_ptr.dtype.element_ty
        g = tl.sum(acc_g, axis=1).to(dt).to(tl.float32)
        u = tl.sum(acc_u, axis=1).to(dt).to(tl.float32)
        sg = (g / (1.0 + tl.exp(-g))).to(dt).to(tl.float32)
        tl.store(y_ptr + n, (sg * u).to(dt), mask=n_ok)

    def _skinny_configs():
        return [
            triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=nw)
            for bn in (16, 32, 64)
            for bk in (64, 128, 256)
            for nw in (2, 4, 8)
        ]


    @_autotune(configs=_skinny_configs(), key=["N", "K", "M"])
    @triton.jit
    def _gemm_skinny_kernel(x_ptr, w_ptr, y_ptr, M, N, K, stride_xm, stride_wn, stride_ym,
                            BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr):
        pid = tl.program_id(0)
        n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        n_ok = n < N
        m = tl.arange(0, BLOCK_M)
        m_ok = m < M
        acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for k0 in range(0, K, BLOCK_K):
            k = k0 + tl.arange(0, BLOCK_K)
            k_ok = k < K
            w = tl.load(w_ptr + n[:, None] * stride_wn + k[None, :], mask=n_ok[:, None] & k_ok[None, :], other=0.0)
            x = tl.load(x_ptr + m[:, None] * stride_xm + k[None, :], mask=m_ok[:, None] & k_ok[None, :], other=0.0)
            acc += tl.dot(x, tl.trans(w))
        tl.store(y_ptr + m[:, None] * stride_ym + n[None, :], acc.to(y_ptr.dtype.element_ty),
                 mask=m_ok[:, None] & n_ok[None, :])


def gemv(x, w):
    """One row: x [K] or [1, K] -> [1, N]."""
    K, N = x.shape[-1], w.shape[0]
    x2 = x.reshape(1, K)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    y = torch.empty(1, N, device=x.device, dtype=x.dtype)
    _gemv_kernel[lambda META: (triton.cdiv(N, META["BLOCK_N"]),)](x2, w, y, N, K, w.stride(0))
    return y


def gemv_silu_mul(x, w_gu):
    """One row: silu(x @ W_gate.T) * (x @ W_up.T) with W_gu = [W_gate; W_up] ([2I, K]) -> [1, I].
    Fuses the activation into the GEMV epilogue: one kernel (graph node) instead of two."""
    K = x.shape[-1]
    I = w_gu.shape[0] // 2
    x2 = x.reshape(1, K)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    y = torch.empty(1, I, device=x.device, dtype=x.dtype)
    _gemv_silu_mul_kernel[lambda META: (triton.cdiv(I, META["BLOCK_N"]),)](x2, w_gu, y, I, K, w_gu.stride(0))
    return y


def gemm_skinny(x2, w):
    """2-16 rows: x2 [M, K] (unit stride along K) -> [M, N]."""
    M, K = x2.shape
    N = w.shape[0]
    assert M <= MAX_SKINNY_ROWS
    y = torch.empty(M, N, device=x2.device, dtype=x2.dtype)
    _gemm_skinny_kernel[lambda META: (triton.cdiv(N, META["BLOCK_N"]),)](
        x2, w, y, M, N, K, x2.stride(0), w.stride(0), y.stride(0), BLOCK_M=16)
    return y


def linear(x, w):
    """y = x @ w.T for x [..., K] (bf16/fp16), w [N, K] with unit stride along K. No bias."""
    K = x.shape[-1]
    N = w.shape[0]
    rows = x.numel() // K
    if not HAS_TRITON or rows > min(MAX_ROWS, MAX_SKINNY_ROWS) or w.stride(1) != 1 or x.dtype != w.dtype:
        return F.linear(x, w)
    if rows == 1:
        return gemv(x, w).view(*x.shape[:-1], N)
    x2 = x.reshape(rows, K)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    return gemm_skinny(x2, w).view(*x.shape[:-1], N)
