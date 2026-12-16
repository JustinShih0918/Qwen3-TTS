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
import functools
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

    # ---- weight-only quantized GEMV (W8 per-row, W4 grouped), same storage format as cp-opt -----
    # W8: q int8 [N, K], scale fp32 [N]; w[n, k] = q[n, k] * scale[n].
    # W4: q uint8 [N, K/2], byte j of row n holds k = 2j in the low nibble and k = 2j + 1 in the high
    #     nibble, both offset by +8; scale fp32 [N, K/GROUP]; w[n, k] = (nibble - 8) * scale[n, k // GROUP].
    # Packed rows are 2x / 4x shorter in bytes than BF16 ones, so the BF16 tile sizes leave too few bytes
    # in flight per program; the search therefore extends to wider (BLOCK_K) and taller (BLOCK_N) tiles.
    # BLOCK_K stays a multiple of the W4 group (64).
    def _qgemv_configs():
        return [
            triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=nw)
            for bn in (2, 4, 8, 16, 32)
            for bk in (256, 512, 1024, 2048)
            for nw in (2, 4, 8)
        ]

    def _qgemv_act_configs():
        return [
            triton.Config({"BLOCK_N": bn, "BLOCK_K": bk}, num_warps=nw)
            for bn in (2, 4, 8, 16)
            for bk in (256, 512, 1024, 2048)
            for nw in (2, 4, 8)
        ]

    @triton.jit
    def _dot2_bf16(a, b, c):
        """c + a.lo * b.lo + a.hi * b.hi for int32 a, b each holding two bf16 (RDNA3/4 v_dot2_f32_bf16)."""
        return tl.inline_asm_elementwise("v_dot2_f32_bf16 $0, $1, $2, $3", "=v,v,v,v", [a, b, c],
                                         dtype=tl.float32, is_pure=True, pack=1)

    @triton.jit
    def _ld_x(x_ptr, r_ptr, nw_ptr, idx, mask, rstd, NORM: tl.constexpr, HAS_R: tl.constexpr):
        """fp32 GEMV input at idx: x, or (NORM) h = rmsnorm(x + r) * w_norm with the rounding points of
        fast_kernels.add_rmsnorm / rmsnorm (s = bf16(x + r); h = bf16(bf16(s * rstd) * w))."""
        x = tl.load(x_ptr + idx, mask=mask, other=0.0)
        if NORM:
            if HAS_R:
                x = (x.to(tl.float32) + tl.load(r_ptr + idx, mask=mask, other=0.0).to(tl.float32)).to(tl.bfloat16)
            h = (x.to(tl.float32) * rstd).to(tl.bfloat16).to(tl.float32)
            h = h * tl.load(nw_ptr + idx, mask=mask, other=0.0).to(tl.float32)
            return h.to(tl.bfloat16).to(tl.float32)
        return x.to(tl.float32)

    @triton.jit
    def _ld_xpair(x_ptr, r_ptr, nw_ptr, j, mask, rstd, NORM: tl.constexpr, HAS_R: tl.constexpr):
        """int32 holding the bf16 pair (x[2j], x[2j+1]) (or the fused-norm h pair) for v_dot2_f32_bf16."""
        if NORM:
            he = _ld_x(x_ptr, r_ptr, nw_ptr, 2 * j, mask, rstd, NORM, HAS_R).to(tl.bfloat16)
            ho = _ld_x(x_ptr, r_ptr, nw_ptr, 2 * j + 1, mask, rstd, NORM, HAS_R).to(tl.bfloat16)
            lo = he.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
            hi = ho.to(tl.int16, bitcast=True).to(tl.int32) << 16
            return lo | hi
        return tl.load(x_ptr.to(tl.pointer_type(tl.int32)) + j, mask=mask, other=0)

    @triton.jit
    def _row_rstd(x_ptr, r_ptr, s_out, K, eps, write, HAS_R: tl.constexpr, KN: tl.constexpr):
        """1 / sqrt(mean(s^2) + eps) for one row, s = bf16(x + r) (or x); stores s where ``write``."""
        kk = tl.arange(0, KN)
        km = kk < K
        x = tl.load(x_ptr + kk, mask=km, other=0.0)
        if HAS_R:
            x = (x.to(tl.float32) + tl.load(r_ptr + kk, mask=km, other=0.0).to(tl.float32)).to(tl.bfloat16)
            tl.store(s_out + kk, x, mask=km & write)
        xf = x.to(tl.float32)
        return 1.0 / tl.sqrt(tl.sum(xf * xf, axis=0) / K + eps)

    @triton.jit
    def _w4_dot2_tile(xp, g_ok, pair, s, BLOCK_N: tl.constexpr, NGB: tl.constexpr, HG: tl.constexpr):
        """One [BLOCK_N, NGB, HG] W4 tile on the dot2 path: (scaled partial sums, scaled group x sums).
        xp: [NGB, HG] int32 bf16 pairs (x[2j], x[2j+1])."""
        ones = tl.full([NGB, HG], 0x3F803F80, tl.int32)    # bf16 (1, 1)
        xs = tl.sum(_dot2_bf16(ones, xp, tl.zeros([NGB, HG], tl.float32)), axis=1)  # group sums of x
        t = _dot2_bf16(pair, tl.broadcast_to(xp[None, :, :], [BLOCK_N, NGB, HG]),
                       tl.zeros([BLOCK_N, NGB, HG], tl.float32))
        return t * s[:, :, None], s * xs[None, :]

    @triton.jit
    def _qdot(x_ptr, stride_x, r_ptr, stride_r, nw_ptr, rstd0, rstd1, q_ptr, s_ptr, n, n_ok, K,
              M: tl.constexpr, NORM: tl.constexpr, HAS_R: tl.constexpr,
              BITS: tl.constexpr, GROUP: tl.constexpr, DOT2: tl.constexpr, BLOCK_N: tl.constexpr,
              BLOCK_K: tl.constexpr):
        """fp32 [BLOCK_N] x2: dequantized rows n of the packed weight dotted with x row 0 and, when M == 2,
        with x row 1 (one read of the weight for both; the second result is unused when M == 1).
        NORM: the input is h = rmsnorm(x (+ r)) * w_norm computed on the fly (see _ld_x)."""
        xa = x_ptr + stride_x
        ra = r_ptr + stride_r
        if BITS == 8:
            acc0 = tl.zeros([BLOCK_N, BLOCK_K], tl.float32)
            acc1 = tl.zeros([BLOCK_N, BLOCK_K], tl.float32)
            for k0 in range(0, K, BLOCK_K):
                k = k0 + tl.arange(0, BLOCK_K)
                k_ok = k < K
                w = tl.load(q_ptr + n[:, None] * K + k[None, :], mask=n_ok[:, None] & k_ok[None, :], other=0)
                w = w.to(tl.float32)
                x0 = _ld_x(x_ptr, r_ptr, nw_ptr, k, k_ok, rstd0, NORM, HAS_R)
                acc0 += w * x0[None, :]
                if M == 2:
                    x1 = _ld_x(xa, ra, nw_ptr, k, k_ok, rstd1, NORM, HAS_R)
                    acc1 += w * x1[None, :]
            s = tl.load(s_ptr + n, mask=n_ok, other=0.0)
            return tl.sum(acc0, axis=1) * s, tl.sum(acc1, axis=1) * s
        elif DOT2:
            # RDNA3/4: each byte becomes the bf16 pair (128 + lo, 128 + hi) with 3 integer ops (both values
            # are exact in bf16) and one v_dot2_f32_bf16 multiplies it with the bf16 pair (x[2j], x[2j+1]).
            # The 128 bias and the +8 offset are removed per group: w = nibble - 8 = (128 + nibble) - 136, so
            # sum_k w_k x_k s_g = s_g * (T_g - 136 * X_g), X_g = sum of x over group g. Measured on the
            # RX 9070 (W4, cache-resident): o 9.6 -> 3.8 us, gate_up 8.9 -> 6.6, down 6.9 -> 5.5, qkv 9.5 -> 9.8.
            HG: tl.constexpr = GROUP // 2
            NGB: tl.constexpr = BLOCK_K // GROUP
            KP = K // 2
            NG = K // GROUP
            gi = tl.arange(0, NGB)
            jj = tl.arange(0, HG)
            acc0 = tl.zeros([BLOCK_N, NGB, HG], tl.float32)
            acc1 = tl.zeros([BLOCK_N, NGB, HG], tl.float32)
            off0 = tl.zeros([BLOCK_N, NGB], tl.float32)
            off1 = tl.zeros([BLOCK_N, NGB], tl.float32)
            for g0 in range(0, NG, NGB):
                grp = g0 + gi
                g_ok = grp < NG
                j = grp[:, None] * HG + jj[None, :]
                m = n_ok[:, None, None] & g_ok[None, :, None]
                p = tl.load(q_ptr + n[:, None, None] * KP + j[None, :, :], mask=m, other=0x88).to(tl.int32)
                pair = (p & 0xF) | ((p & 0xF0) << 12) | 0x43004300
                s = tl.load(s_ptr + n[:, None] * NG + grp[None, :], mask=n_ok[:, None] & g_ok[None, :], other=0.0)
                xp = _ld_xpair(x_ptr, r_ptr, nw_ptr, j, g_ok[:, None], rstd0, NORM, HAS_R)
                a, o = _w4_dot2_tile(xp, g_ok, pair, s, BLOCK_N, NGB, HG)
                acc0 += a
                off0 += o
                if M == 2:
                    xp = _ld_xpair(xa, ra, nw_ptr, j, g_ok[:, None], rstd1, NORM, HAS_R)
                    a, o = _w4_dot2_tile(xp, g_ok, pair, s, BLOCK_N, NGB, HG)
                    acc1 += a
                    off1 += o
            y0 = tl.sum(tl.sum(acc0, axis=2), axis=1) - 136.0 * tl.sum(off0, axis=1)
            y1 = tl.sum(tl.sum(acc1, axis=2), axis=1) - 136.0 * tl.sum(off1, axis=1)
            return y0, y1
        else:
            # tiles of [BLOCK_N rows, NGB groups, GROUP/2 packed bytes]: one scale load per group and row
            # (broadcast over the group in registers) instead of one per packed byte
            HG: tl.constexpr = GROUP // 2
            NGB: tl.constexpr = BLOCK_K // GROUP
            KP = K // 2
            NG = K // GROUP
            gi = tl.arange(0, NGB)
            jj = tl.arange(0, HG)
            acc0 = tl.zeros([BLOCK_N, NGB, HG], tl.float32)
            acc1 = tl.zeros([BLOCK_N, NGB, HG], tl.float32)
            for g0 in range(0, NG, NGB):
                grp = g0 + gi                                            # [NGB]
                g_ok = grp < NG
                j = grp[:, None] * HG + jj[None, :]                      # [NGB, HG] packed byte index
                m = n_ok[:, None, None] & g_ok[None, :, None]
                p = tl.load(q_ptr + n[:, None, None] * KP + j[None, :, :], mask=m, other=0x88).to(tl.int32)
                lo = ((p & 15) - 8).to(tl.float32)
                hi = ((p >> 4) - 8).to(tl.float32)
                s = tl.load(s_ptr + n[:, None] * NG + grp[None, :], mask=n_ok[:, None] & g_ok[None, :], other=0.0)
                s = s[:, :, None]
                xe = _ld_x(x_ptr, r_ptr, nw_ptr, 2 * j, g_ok[:, None], rstd0, NORM, HAS_R)
                xo = _ld_x(x_ptr, r_ptr, nw_ptr, 2 * j + 1, g_ok[:, None], rstd0, NORM, HAS_R)
                acc0 += (lo * xe[None, :, :] + hi * xo[None, :, :]) * s
                if M == 2:
                    xe1 = _ld_x(xa, ra, nw_ptr, 2 * j, g_ok[:, None], rstd1, NORM, HAS_R)
                    xo1 = _ld_x(xa, ra, nw_ptr, 2 * j + 1, g_ok[:, None], rstd1, NORM, HAS_R)
                    acc1 += (lo * xe1[None, :, :] + hi * xo1[None, :, :]) * s
            return tl.sum(tl.sum(acc0, axis=2), axis=1), tl.sum(tl.sum(acc1, axis=2), axis=1)

    @triton.jit
    def _norm_prologue(x_ptr, stride_x, r_ptr, stride_r, so_ptr, stride_so, K, eps, pid, M: tl.constexpr,
                       NORM: tl.constexpr, HAS_R: tl.constexpr, KN: tl.constexpr):
        """Per-row rstd for the fused add + RMSNorm input (program 0 also writes the residual s = x + r)."""
        rstd0 = 1.0
        rstd1 = 1.0
        if NORM:
            rstd0 = _row_rstd(x_ptr, r_ptr, so_ptr, K, eps, pid == 0, HAS_R, KN)
            if M == 2:
                rstd1 = _row_rstd(x_ptr + stride_x, r_ptr + stride_r, so_ptr + stride_so, K, eps, pid == 0,
                                  HAS_R, KN)
        return rstd0, rstd1

    @_autotune(configs=_qgemv_configs(), key=["N", "K", "M", "NORM", "HAS_R", "BITS", "GROUP", "DOT2"])
    @triton.jit
    def _qgemv_kernel(x_ptr, q_ptr, s_ptr, y_ptr, N, K, stride_x, stride_y, r_ptr, stride_r, nw_ptr, so_ptr,
                      stride_so, eps, M: tl.constexpr, NORM: tl.constexpr, HAS_R: tl.constexpr, KN: tl.constexpr,
                      BITS: tl.constexpr, GROUP: tl.constexpr, DOT2: tl.constexpr, BLOCK_N: tl.constexpr,
                      BLOCK_K: tl.constexpr):
        pid = tl.program_id(0)
        n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        n_ok = n < N
        rstd0, rstd1 = _norm_prologue(x_ptr, stride_x, r_ptr, stride_r, so_ptr, stride_so, K, eps, pid,
                                      M, NORM, HAS_R, KN)
        y0, y1 = _qdot(x_ptr, stride_x, r_ptr, stride_r, nw_ptr, rstd0, rstd1, q_ptr, s_ptr, n, n_ok, K,
                       M, NORM, HAS_R, BITS, GROUP, DOT2, BLOCK_N, BLOCK_K)
        tl.store(y_ptr + n, y0.to(y_ptr.dtype.element_ty), mask=n_ok)
        if M == 2:
            tl.store(y_ptr + stride_y + n, y1.to(y_ptr.dtype.element_ty), mask=n_ok)

    @triton.jit
    def _silu_mul_round(g, u, dt: tl.constexpr):
        """silu(g) * u with g, u, silu(g) and the product rounded to dt, as F.linear + fast_kernels.silu_mul."""
        g = g.to(dt).to(tl.float32)
        u = u.to(dt).to(tl.float32)
        sg = (g / (1.0 + tl.exp(-g))).to(dt).to(tl.float32)
        return (sg * u).to(dt)

    @_autotune(configs=_qgemv_act_configs(), key=["I", "K", "M", "NORM", "HAS_R", "BITS", "GROUP", "DOT2"])
    @triton.jit
    def _qgemv_silu_mul_kernel(x_ptr, q_ptr, s_ptr, y_ptr, I, K, stride_x, stride_y, r_ptr, stride_r, nw_ptr,
                               so_ptr, stride_so, eps, M: tl.constexpr, NORM: tl.constexpr, HAS_R: tl.constexpr,
                               KN: tl.constexpr, BITS: tl.constexpr, GROUP: tl.constexpr, DOT2: tl.constexpr,
                               BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
        """Quantized [gate; up] ([2I, K]) version of _gemv_silu_mul_kernel, same rounding points."""
        pid = tl.program_id(0)
        n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        n_ok = n < I
        dt = y_ptr.dtype.element_ty
        rstd0, rstd1 = _norm_prologue(x_ptr, stride_x, r_ptr, stride_r, so_ptr, stride_so, K, eps, pid,
                                      M, NORM, HAS_R, KN)
        g0, g1 = _qdot(x_ptr, stride_x, r_ptr, stride_r, nw_ptr, rstd0, rstd1, q_ptr, s_ptr, n, n_ok, K,
                       M, NORM, HAS_R, BITS, GROUP, DOT2, BLOCK_N, BLOCK_K)
        u0, u1 = _qdot(x_ptr, stride_x, r_ptr, stride_r, nw_ptr, rstd0, rstd1, q_ptr, s_ptr, n + I, n_ok, K,
                       M, NORM, HAS_R, BITS, GROUP, DOT2, BLOCK_N, BLOCK_K)
        tl.store(y_ptr + n, _silu_mul_round(g0, u0, dt), mask=n_ok)
        if M == 2:
            tl.store(y_ptr + stride_y + n, _silu_mul_round(g1, u1, dt), mask=n_ok)


class QWeight:
    """Packed weight-only quantized copy of a BF16 weight w [N, K] (symmetric integer codes).

    codes: int8 [N, K], |code| <= 127 (W8) or in [-8, 7] (W4); scales: fp32 [N] or [N, 1] for W8
    (per row, group 0) and [N, K / group] for W4. ``max_rows`` is how many rows of x may go through
    the packed GEMV (1 or 2; 2 lets the code predictor's 2-token prefill use it too, in the same launch).
    Inputs with more rows fall back to F.linear on the BF16 weight, which stays allocated."""

    def __init__(self, w, codes, scales, group, max_rows=1):
        N, K = codes.shape
        assert tuple(w.shape) == (N, K), (tuple(w.shape), (N, K))
        assert max_rows in (1, 2), max_rows  # the packed kernels take 1 or 2 rows per launch
        self.w, self.rows, self.k, self.group, self.max_rows = w, N, K, group, max_rows
        codes = codes.to(device=w.device)
        if group:
            self.bits = 4
            assert K % group == 0 and group % 2 == 0, (K, group)
            assert int(codes.min()) >= -8 and int(codes.max()) <= 7, "W4 codes must be in [-8, 7]"
            assert tuple(scales.shape) == (N, K // group), (tuple(scales.shape), (N, K // group))
            u = (codes.to(torch.int16) + 8).to(torch.uint8)
            self.q = (u[:, 0::2] | (u[:, 1::2] << 4)).contiguous()
        else:
            self.bits = 8
            assert scales.numel() == N, (tuple(scales.shape), N)
            self.q = codes.to(torch.int8).contiguous()
        self.scale = scales.to(device=w.device, dtype=torch.float32).reshape(N, -1).contiguous()
        if not group:
            self.scale = self.scale.view(N)

    def dequant(self):
        """fp32 [N, K] weight that the packed GEMV computes with (for tests and references)."""
        if self.bits == 8:
            return self.q.float() * self.scale[:, None]
        lo = (self.q & 15).to(torch.int8) - 8
        hi = (self.q >> 4).to(torch.int8) - 8
        codes = torch.stack([lo, hi], dim=-1).reshape(self.rows, self.k).float()
        return (codes.view(self.rows, -1, self.group) * self.scale[..., None]).view(self.rows, self.k)

    def nbytes(self):
        return self.q.numel() * self.q.element_size() + self.scale.numel() * 4


_QUANT = {}  # id(bf16 weight) -> QWeight; QWeight.w keeps the weight alive so its id stays unique


def register_quant(qw: QWeight):
    _QUANT[id(qw.w)] = qw


def quant_of(w):
    return _QUANT.get(id(w))


def clear_quant():
    _QUANT.clear()


def _x_row(x, K):
    x2 = x.reshape(-1, K)
    return x2 if x2.stride(1) == 1 else x2.contiguous()


# QWEN_TTS_QGEMV_2ROW=0 runs a 2-row input as two 1-row launches (ablation of the shared weight read)
TWO_ROW = os.environ.get("QWEN_TTS_QGEMV_2ROW", "1") != "0"


def _qlaunch(kernel, x2, qw, y, n_out, r2=None, nw=None, s2=None, eps=0.0, norm=False):
    """Launch a packed kernel on the rows of x2 into y: one launch for both rows, or (TWO_ROW off) one per row.
    norm: the kernel computes its input as rmsnorm(x2 (+ r2)) * nw and writes the residual x2 + r2 to s2."""
    grid = lambda META: (triton.cdiv(n_out, META["BLOCK_N"]),)
    M = x2.shape[0]
    rows = [slice(0, M)] if (TWO_ROW or M == 1) else [slice(r, r + 1) for r in range(M)]
    has_r = r2 is not None
    for sl in rows:
        xs, ys = x2[sl], y[sl]
        rs = r2[sl] if has_r else xs
        ss = s2[sl] if has_r else ys
        kernel[grid](xs, qw.q, qw.scale, ys, n_out, qw.k, xs.stride(0), ys.stride(0), rs, rs.stride(0),
                     nw if norm else xs, ss, ss.stride(0), eps, M=xs.shape[0], NORM=norm, HAS_R=norm and has_r,
                     KN=triton.next_power_of_2(qw.k) if norm else 1,
                     BITS=qw.bits, GROUP=qw.group or 1, DOT2=_dot2_ok(xs))
    return y


def qgemv(x, qw: QWeight):
    """1-2 rows of x [..., K] -> [rows, N] through the packed weight (one launch, one weight read)."""
    x2 = _x_row(x, qw.k)
    assert 1 <= x2.shape[0] <= 2, x2.shape
    y = torch.empty(x2.shape[0], qw.rows, device=x.device, dtype=x.dtype)
    return _qlaunch(_qgemv_kernel, x2, qw, y, qw.rows)


def qgemv_silu_mul(x, qw: QWeight):
    """1-2 rows of x [..., K] -> silu(gate) * up [rows, I] for the packed [gate; up] weight ([2I, K])."""
    x2 = _x_row(x, qw.k)
    assert 1 <= x2.shape[0] <= 2, x2.shape
    y = torch.empty(x2.shape[0], qw.rows // 2, device=x.device, dtype=x.dtype)
    return _qlaunch(_qgemv_silu_mul_kernel, x2, qw, y, qw.rows // 2)


# Where add + RMSNorm runs in the next packed GEMV's prologue. QWEN_TTS_FUSE_NORM=auto (default): only plain (not
# gate_up) W4 dot2 GEMVs, the one case that measured faster than the separate norm kernel + GEMV on the RX 9070
# (12.1 vs 14.4 us; W8 qkv 17.9 vs 14.4, W8 gate_up 26.6 vs 20.4, W4 gate_up 17.4 vs 17.1: every program recomputes
# the row's rstd and re-normalizes x per tile, which costs more than the saved launch). all: every packed GEMV; 0: off.
FUSE_NORM = os.environ.get("QWEN_TTS_FUSE_NORM", "auto")


def qgemv_norm(x, r, nw, eps, qw: QWeight, silu=False):
    """One launch: y = W @ (rmsnorm(x + r) * nw) (r may be None), or silu(gate) * up of it when ``silu``.
    Returns (y [rows, N or I], s) with s = x + r (bf16, the new residual; x itself when r is None).
    Same rounding points as fast_kernels.add_rmsnorm / rmsnorm followed by the packed GEMV."""
    x2 = _x_row(x, qw.k)
    assert 1 <= x2.shape[0] <= 2 and nw.numel() == qw.k, (x2.shape, nw.shape)
    r2 = _x_row(r, qw.k) if r is not None else None
    s2 = torch.empty_like(x2) if r is not None else x2
    n_out = qw.rows // 2 if silu else qw.rows
    y = torch.empty(x2.shape[0], n_out, device=x.device, dtype=x.dtype)
    _qlaunch(_qgemv_silu_mul_kernel if silu else _qgemv_kernel, x2, qw, y, n_out, r2, nw, s2, eps, norm=True)
    return y, s2.view(x.shape)


def norm_fusable(x, w, silu=False):
    """True when the add + RMSNorm before linear(., w) should run in qgemv_norm (packed weight registered, rows
    within max_rows, and the QWEN_TTS_FUSE_NORM policy picks this GEMV)."""
    if FUSE_NORM == "0" or x.dtype != torch.bfloat16 or not quant_applies(x, w):
        return False
    if FUSE_NORM == "all":
        return True
    qw = quant_of(w)
    return not silu and qw.bits == 4 and _dot2_ok(x)


def quant_applies(x, w):
    """True when linear / gemv_silu_mul send x through w's packed weight (registered, <= max_rows rows)."""
    return _quant_ok(x, quant_of(w))


@functools.lru_cache(None)
def _dot2_arch(device_index):
    """RDNA3/4 (gfx11xx / gfx12xx) have v_dot2_f32_bf16; elsewhere the W4 path converts nibbles to fp32."""
    if not getattr(torch.version, "hip", None) or os.environ.get("QWEN_TTS_W4_DOT2", "1") == "0":
        return False
    arch = getattr(torch.cuda.get_device_properties(device_index), "gcnArchName", "")
    return arch.startswith(("gfx11", "gfx12"))


def _dot2_ok(x):
    """The dot2 path reads x as int32 pairs of bf16: rows must start on a 4-byte boundary."""
    x2 = x.reshape(-1, x.shape[-1])
    return (x.dtype == torch.bfloat16 and x2.data_ptr() % 4 == 0 and x2.stride(0) % 2 == 0
            and _dot2_arch(x.device.index if x.device.index is not None else 0))


def _quant_ok(x, qw):
    return qw is not None and x.dtype in (torch.bfloat16, torch.float16) and x.numel() // qw.k <= qw.max_rows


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
    qw = quant_of(w_gu)
    if _quant_ok(x, qw):
        return qgemv_silu_mul(x, qw)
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
    qw = quant_of(w) if HAS_TRITON else None
    if _quant_ok(x, qw):
        return qgemv(x, qw).view(*x.shape[:-1], N)
    if not HAS_TRITON or rows > min(MAX_ROWS, MAX_SKINNY_ROWS) or w.stride(1) != 1 or x.dtype != w.dtype:
        return F.linear(x, w)
    if rows == 1:
        return gemv(x, w).view(*x.shape[:-1], N)
    x2 = x.reshape(rows, K)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    return gemm_skinny(x2, w).view(*x.shape[:-1], N)
