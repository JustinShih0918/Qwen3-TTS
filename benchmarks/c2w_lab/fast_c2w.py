# coding=utf-8
"""Fast Code2Wav vocoder: fused causal-conv implicit-GEMM kernels (Triton) for the 12 Hz speech decoder.

Why
---
The decoder's conv stack (``decoder.decoder``: 1024 -> 1536 -> 768 -> 384 -> 192 -> 96 -> 1 channels, upsampling
8 x 5 x 4 x 3 = 480 to 24 kHz) is 94% of the 4.96 GFLOP/frame, and the eager module runs it as ~1000 small
ops: every ``SnakeBeta`` is ~10 elementwise kernels over the full-rate activation, every ``CausalConvNet``
does an ``F.pad`` copy before cuDNN, the transposed conv writes ``(T+1)*s`` samples and then trims + copies.

What this does
--------------
All activations are kept channels-last ``[B, T, C]`` so a causal 1-D conv is a GEMM ``[T, C_in] x [C_in, C_out]``
summed over taps on row-shifted views of the same buffer, and one Triton kernel (``_cconv_kernel``) does

* ``taps`` shifted GEMMs accumulated in fp32 on tensor cores (causal zero padding by masking: no ``F.pad``),
* optional SnakeBeta on the *input* while it is loaded (prologue fusion),
* bias, optional residual add, optional SnakeBeta on the *output* (epilogue fusion), one bf16 rounding.

A causal ``ConvTranspose1d(k = 2s, stride s)`` (right-trimmed by s) is, in polyphase form,
``y[t*s + r] = W[:, :, r]^T x[t] + W[:, :, r + s]^T x[t-1]``: a 2-tap causal conv with ``s * C_out`` output
channels ordered ``(r, c_out)``. In channels-last layout the reshape ``[T, s*C] -> [T*s, C]`` is free, so the
upsampling layers use the same kernel. A residual unit (Snake, conv k7 dilated, Snake, conv 1x1, + x) becomes
2 kernels, a decoder block (Snake, transposed conv, 3 residual units) 7 kernels, the whole vocoder 31.

Numerics: fp32 accumulation and fp32 SnakeBeta, one bf16 rounding per kernel output (the eager path rounds to
bf16 after every elementwise op). Checked against an fp32 copy of the decoder by SNR in ``bench_fast_c2w.py``.

Usage
-----
    fv = FastVocoder(tokenizer.model.decoder)          # pre-packs weights (bf16, ~2x the vocoder weights)
    wav = fv(hidden)                                   # hidden: [B, 1024, 4*T] from the upsample stage
    install(tts) / uninstall(tts)                      # route Qwen3TTSTokenizerV2Decoder.forward through it
"""
from __future__ import annotations

from typing import List, Optional

import os

import torch
import triton
import triton.language as tl

from qwen_tts.core.tokenizer_12hz import modeling_qwen3_tts_tokenizer_v2 as M


# ----------------------------------------------------------------------------------------------- kernel
def _configs():
    # C2W_AUTOTUNE=0: one fixed config (fast compile, used by the unit tests); default: autotune over the list below
    import os
    if os.environ.get("C2W_AUTOTUNE", "1") == "0":
        return [triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}, num_warps=4, num_stages=2)]
    cs = []
    # the 8 configs that won at least once over all vocoder shapes x {33, 151, 235, 4x151} frames on the RTX 4090
    # (results/bench_fast_c2w_v2.log, TRITON_PRINT_AUTOTUNING=1); the other 4 of the original 12 never won
    for bm, bn, bk, w, s in [(128, 64, 32, 4, 3), (64, 128, 32, 4, 3), (64, 64, 32, 4, 4), (64, 64, 64, 4, 3),
                             (128, 32, 32, 4, 4), (64, 32, 32, 2, 4), (32, 32, 32, 2, 4), (128, 128, 32, 8, 3)]:
        cs.append(triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s))
    return cs


@triton.autotune(configs=_configs(), key=["T_KEY", "C_in", "N", "TAPS", "DIL", "SNAKE_IN", "WRITE_RAW", "WRITE_ACT", "HAS_RES"])
@triton.jit
def _cconv_kernel(X, W, Bias, Y, Y2, R, SA_in, SIB_in, SA_out, SIB_out,
                  T_out, T_KEY, C_in, N, x_off,
                  sxb, sxt, syb, syt, sy2b, sy2t, srb, srt,
                  TAPS: tl.constexpr, DIL: tl.constexpr, SNAKE_IN: tl.constexpr,
                  WRITE_RAW: tl.constexpr, WRITE_ACT: tl.constexpr, HAS_RES: tl.constexpr, OUT_REP: tl.constexpr,
                  IEEE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """y[b, t, n] = sum_j sum_c pro(X[b, x_off + t - (TAPS-1-j)*DIL, c]) * W[j, c, n] + Bias[n] (+ R[b, t, n])
    Y = y (WRITE_RAW), Y2 = SnakeBeta_out(y) (WRITE_ACT); pro = SnakeBeta_in if SNAKE_IN else identity.

    Rows of X before index 0 are causal zero padding (masked). W is [TAPS, C_in, N] contiguous.
    The snake-out channel of column n is n % OUT_REP (polyphase outputs (r, c): OUT_REP = C; else OUT_REP = N).
    SNAKE_IN recomputes sin() for every tap and N tile (ALU-bound: 3.3x slower, see layer_prof.py); the vocoder
    therefore produces activated tensors once in the producer's epilogue (WRITE_ACT) and never uses SNAKE_IN.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_b = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    m_ok = rm < T_out
    n_ok = rn < N
    Xb = X + pid_b.to(tl.int64) * sxb
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for j in tl.static_range(TAPS):
        src = x_off + rm - (TAPS - 1 - j) * DIL
        row_ok = m_ok & (src >= 0)
        for k0 in range(0, C_in, BLOCK_K):
            kk = k0 + rk
            k_ok = kk < C_in
            x = tl.load(Xb + src[:, None].to(tl.int64) * sxt + kk[None, :],
                        mask=row_ok[:, None] & k_ok[None, :], other=0.0)
            if SNAKE_IN:
                a = tl.load(SA_in + kk, mask=k_ok, other=0.0)
                ib = tl.load(SIB_in + kk, mask=k_ok, other=0.0)
                xf = x.to(tl.float32)
                s = tl.sin(xf * a[None, :])
                x = (xf + ib[None, :] * (s * s)).to(W.dtype.element_ty)
            w = tl.load(W + (j * C_in + kk[:, None]).to(tl.int64) * N + rn[None, :],
                        mask=k_ok[:, None] & n_ok[None, :], other=0.0)
            if IEEE:
                acc = tl.dot(x, w, acc, input_precision="ieee")
            else:
                acc = tl.dot(x, w, acc)
    bias = tl.load(Bias + rn, mask=n_ok, other=0.0)
    acc = acc + bias[None, :]
    if HAS_RES:
        r = tl.load(R + pid_b.to(tl.int64) * srb + rm[:, None].to(tl.int64) * srt + rn[None, :],
                    mask=m_ok[:, None] & n_ok[None, :], other=0.0)
        acc = acc + r.to(tl.float32)
    mask = m_ok[:, None] & n_ok[None, :]
    if WRITE_RAW:
        tl.store(Y + pid_b.to(tl.int64) * syb + rm[:, None].to(tl.int64) * syt + rn[None, :],
                 acc.to(Y.dtype.element_ty), mask=mask)
    if WRITE_ACT:
        ch = rn % OUT_REP
        a = tl.load(SA_out + ch, mask=n_ok, other=0.0)
        ib = tl.load(SIB_out + ch, mask=n_ok, other=0.0)
        s = tl.sin(acc * a[None, :])
        act = acc + ib[None, :] * (s * s)
        tl.store(Y2 + pid_b.to(tl.int64) * sy2b + rm[:, None].to(tl.int64) * sy2t + rn[None, :],
                 act.to(Y2.dtype.element_ty), mask=mask)


def _tkey(m: int) -> int:
    # autotune bucket: powers of 4 of the row count (lengths vary per utterance; re-tuning per length is wasteful)
    k = 64
    while k < m:
        k *= 4
    return k


def cconv(x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor, dil: int = 1, x_off: int = 0,
          t_out: Optional[int] = None, snake_in=None, act=None, out_rep: int = 0, raw: bool = True,
          res: Optional[torch.Tensor] = None, out: Optional[torch.Tensor] = None,
          out_act: Optional[torch.Tensor] = None):
    """Causal conv on channels-last x [B, T_in, C_in] (row stride arbitrary, channel stride 1).

    w: packed [taps, C_in, N]; output rows t read input rows x_off + t - (taps-1-j)*dil.
    snake_in: (alpha_exp, inv_beta) over C_in applied on load. act: (alpha_exp, inv_beta) over N (or over out_rep
    channels): also / only (raw=False) write SnakeBeta(y). Returns y, or SnakeBeta(y), or (y, SnakeBeta(y)).
    """
    B, T_in, C_in = x.shape
    taps, C_in_w, N = w.shape
    assert C_in_w == C_in and x.stride(2) == 1, (x.shape, w.shape, x.stride())
    t_out = T_in - x_off if t_out is None else t_out
    assert raw or act is not None
    if raw and out is None:
        out = torch.empty(B, t_out, N, device=x.device, dtype=x.dtype)
    if act is not None and out_act is None:
        out_act = torch.empty(B, t_out, N, device=x.device, dtype=x.dtype)
    y = out if raw else out_act
    y2 = out_act if act is not None else y
    if res is not None:
        assert res.shape == (B, t_out, N) and res.stride(2) == 1
    dummy = bias
    sa_i, sib_i = snake_in if snake_in is not None else (dummy, dummy)
    sa_o, sib_o = act if act is not None else (dummy, dummy)
    rr = res if res is not None else y
    grid = lambda meta: (triton.cdiv(t_out, meta["BLOCK_M"]), triton.cdiv(N, meta["BLOCK_N"]), B)
    _cconv_kernel[grid](x, w, bias, y, y2, rr, sa_i, sib_i, sa_o, sib_o,
                        t_out, _tkey(t_out * B), C_in, N, x_off,
                        x.stride(0), x.stride(1), y.stride(0), y.stride(1), y2.stride(0), y2.stride(1),
                        rr.stride(0), rr.stride(1),
                        TAPS=taps, DIL=dil, SNAKE_IN=snake_in is not None, WRITE_RAW=raw, WRITE_ACT=act is not None,
                        HAS_RES=res is not None, OUT_REP=(out_rep or N) if act is not None else 1,
                        IEEE=w.dtype == torch.float32, enable_fp_fusion=False)
    if raw and act is not None:
        return out, out_act
    return out if raw else out_act


# ----------------------------------------------------------------------------------------------- fused residual unit
def _unit_configs():
    if os.environ.get("C2W_AUTOTUNE", "1") == "0":
        return [triton.Config({"BLOCK_M": 64, "BLOCK_K": 32}, num_warps=4, num_stages=2)]
    return [triton.Config({"BLOCK_M": bm, "BLOCK_K": 32}, num_warps=w, num_stages=st)
            for bm, w, st in [(64, 4, 2), (64, 4, 3), (128, 8, 2), (32, 4, 3), (64, 8, 3)]]


@triton.autotune(configs=_unit_configs(), key=["T_KEY", "C", "DIL", "WRITE_RAW", "WRITE_ACT"])
@triton.jit
def _unit_kernel(X, W1, B1, SA2, SIB2, W2, B2, R, Y, Y2, SA_out, SIB_out,
                 T_out, T_KEY, x_off, sxb, sxt, srb, srt, syb, syt, sy2b, sy2t,
                 C: tl.constexpr, CA: tl.constexpr, CB: tl.constexpr, TAPS: tl.constexpr, DIL: tl.constexpr,
                 WRITE_RAW: tl.constexpr, WRITE_ACT: tl.constexpr, IEEE: tl.constexpr,
                 BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    """One vocoder residual unit in one kernel (back-to-back GEMM, the intermediate never leaves the SM):
        h   = SnakeBeta_2(conv_k(X) + B1)                 (X = SnakeBeta_1(x), produced upstream; dilated causal conv)
        y   = h @ W2 + B2 + R                              (1x1 conv + residual)
        Y = y (WRITE_RAW), Y2 = SnakeBeta_out(y) (WRITE_ACT)
    The channel dim C (96 / 192: not a power of two) is split into two power-of-two halves CA + CB so tl.dot shapes
    stay legal; h is rounded to the activation dtype before the second GEMM, exactly like the two-kernel path."""
    pid_m = tl.program_id(0)
    pid_b = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = tl.arange(0, BLOCK_K)
    ca = tl.arange(0, CA)
    cb = CA + tl.arange(0, CB)
    m_ok = rm < T_out
    Xb = X + pid_b.to(tl.int64) * sxb
    acc_a = tl.zeros((BLOCK_M, CA), dtype=tl.float32)
    acc_b = tl.zeros((BLOCK_M, CB), dtype=tl.float32)
    for j in tl.static_range(TAPS):
        src = x_off + rm - (TAPS - 1 - j) * DIL
        row_ok = m_ok & (src >= 0)
        for k0 in tl.static_range(0, C, BLOCK_K):
            kk = k0 + rk
            x = tl.load(Xb + src[:, None].to(tl.int64) * sxt + kk[None, :], mask=row_ok[:, None], other=0.0)
            wrow = (j * C + kk[:, None]).to(tl.int64) * C
            wa = tl.load(W1 + wrow + ca[None, :])
            wb = tl.load(W1 + wrow + cb[None, :])
            if IEEE:
                acc_a = tl.dot(x, wa, acc_a, input_precision="ieee")
                acc_b = tl.dot(x, wb, acc_b, input_precision="ieee")
            else:
                acc_a = tl.dot(x, wa, acc_a)
                acc_b = tl.dot(x, wb, acc_b)
    # SnakeBeta_2 -> h (activation dtype, as the stored hmid of the two-kernel path)
    acc_a = acc_a + tl.load(B1 + ca)[None, :]
    acc_b = acc_b + tl.load(B1 + cb)[None, :]
    sa = tl.sin(acc_a * tl.load(SA2 + ca)[None, :])
    sb = tl.sin(acc_b * tl.load(SA2 + cb)[None, :])
    ha = (acc_a + tl.load(SIB2 + ca)[None, :] * (sa * sa)).to(X.dtype.element_ty)
    hb = (acc_b + tl.load(SIB2 + cb)[None, :] * (sb * sb)).to(X.dtype.element_ty)
    # 1x1 conv: W2 [C, C] (C_in, C_out) as 2 x 2 power-of-two blocks
    w_aa = tl.load(W2 + ca[:, None] * C + ca[None, :])
    w_ba = tl.load(W2 + cb[:, None] * C + ca[None, :])
    w_ab = tl.load(W2 + ca[:, None] * C + cb[None, :])
    w_bb = tl.load(W2 + cb[:, None] * C + cb[None, :])
    if IEEE:
        oa = tl.dot(hb, w_ba, tl.dot(ha, w_aa, input_precision="ieee"), input_precision="ieee")
        ob = tl.dot(hb, w_bb, tl.dot(ha, w_ab, input_precision="ieee"), input_precision="ieee")
    else:
        oa = tl.dot(hb, w_ba, tl.dot(ha, w_aa))
        ob = tl.dot(hb, w_bb, tl.dot(ha, w_ab))
    rows_r = R + pid_b.to(tl.int64) * srb + rm[:, None].to(tl.int64) * srt
    oa = oa + tl.load(B2 + ca)[None, :] + tl.load(rows_r + ca[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32)
    ob = ob + tl.load(B2 + cb)[None, :] + tl.load(rows_r + cb[None, :], mask=m_ok[:, None], other=0.0).to(tl.float32)
    if WRITE_RAW:
        rows_y = Y + pid_b.to(tl.int64) * syb + rm[:, None].to(tl.int64) * syt
        tl.store(rows_y + ca[None, :], oa.to(Y.dtype.element_ty), mask=m_ok[:, None])
        tl.store(rows_y + cb[None, :], ob.to(Y.dtype.element_ty), mask=m_ok[:, None])
    if WRITE_ACT:
        rows_y2 = Y2 + pid_b.to(tl.int64) * sy2b + rm[:, None].to(tl.int64) * sy2t
        sa = tl.sin(oa * tl.load(SA_out + ca)[None, :])
        sb = tl.sin(ob * tl.load(SA_out + cb)[None, :])
        tl.store(rows_y2 + ca[None, :], (oa + tl.load(SIB_out + ca)[None, :] * (sa * sa)).to(Y2.dtype.element_ty),
                 mask=m_ok[:, None])
        tl.store(rows_y2 + cb[None, :], (ob + tl.load(SIB_out + cb)[None, :] * (sb * sb)).to(Y2.dtype.element_ty),
                 mask=m_ok[:, None])


def _split_pow2(c: int):
    """C -> (CA, CB) powers of two, CA + CB = C, CB >= 16 (tl.dot minimum); None if impossible."""
    ca = 1 << (c.bit_length() - 1)
    cb = c - ca
    if cb == 0:
        ca = cb = c // 2
    return (ca, cb) if cb >= 16 and (cb & (cb - 1)) == 0 else None


FUSE_UNIT_C = tuple(int(c) for c in os.environ.get("C2W_FUSE_UNIT", "96").split(",") if c)


def cunit(x, u, x_off: int = 0, t_out: Optional[int] = None, res=None, act=None, raw: bool = True,
          out=None, out_act=None):
    """Fused residual unit: same result as
        hm = cconv(x, u["c1"]..., x_off=x_off, act=u["s2"], raw=False)
        cconv(hm, u["c2"]..., res=res, act=act, raw=raw, out=out, out_act=out_act)
    (x = SnakeBeta_1 of the unit input, res = the unit input). Returns like cconv."""
    B, T_in, C = x.shape
    c1, c2 = u["c1"], u["c2"]
    taps = c1["w"].shape[0]
    ca, cb = _split_pow2(C)
    t_out = T_in - x_off if t_out is None else t_out
    assert x.stride(2) == 1 and res is not None and res.shape == (B, t_out, C) and res.stride(2) == 1
    assert raw or act is not None
    if raw and out is None:
        out = torch.empty(B, t_out, C, device=x.device, dtype=x.dtype)
    if act is not None and out_act is None:
        out_act = torch.empty(B, t_out, C, device=x.device, dtype=x.dtype)
    y = out if raw else out_act
    y2 = out_act if act is not None else y
    sa_o, sib_o = act if act is not None else (c2["b"], c2["b"])
    w2 = c2["w"].view(C, C)
    grid = lambda meta: (triton.cdiv(t_out, meta["BLOCK_M"]), B)
    _unit_kernel[grid](x, c1["w"], c1["b"], u["s2"][0], u["s2"][1], w2, c2["b"], res, y, y2, sa_o, sib_o,
                       t_out, _tkey(t_out * B), x_off, x.stride(0), x.stride(1), res.stride(0), res.stride(1),
                       y.stride(0), y.stride(1), y2.stride(0), y2.stride(1),
                       C=C, CA=ca, CB=cb, TAPS=taps, DIL=c1["dil"], WRITE_RAW=raw, WRITE_ACT=act is not None,
                       IEEE=c1["w"].dtype == torch.float32, enable_fp_fusion=False)
    if raw and act is not None:
        return out, out_act
    return out if raw else out_act


def fusable_unit(C: int, dtype=torch.bfloat16) -> bool:
    # fp32 (IEEE reference path): W2 alone is 4 C^2 bytes of shared memory -> only C <= 96 fits the 100 KB of sm_89
    return C in FUSE_UNIT_C and _split_pow2(C) is not None and (dtype != torch.float32 or C <= 96)


# ----------------------------------------------------------------------------------------------- packing
def _snake_consts(mod: "M.SnakeBeta", rep: int = 1):
    a = torch.exp(mod.alpha.detach().float())
    ib = 1.0 / (torch.exp(mod.beta.detach().float()) + mod.no_div_by_zero)
    return a.contiguous(), ib.contiguous()


def _pack_conv(mod: "M.Qwen3TTSTokenizerV2CausalConvNet", dtype):
    c = mod.conv
    assert c.groups == 1 and c.stride[0] == 1 and c.padding[0] == 0
    w = c.weight.detach().to(dtype).permute(2, 1, 0).contiguous()  # [Cout, Cin, k] -> [k, Cin, Cout]
    b = c.bias.detach().float().contiguous() if c.bias is not None else torch.zeros(c.out_channels, device=w.device)
    return dict(w=w, b=b, dil=c.dilation[0])


def _pack_tconv(mod: "M.Qwen3TTSTokenizerV2CausalTransConvNet", dtype):
    c = mod.conv
    k, s = c.kernel_size[0], c.stride[0]
    assert c.padding[0] == 0 and c.dilation[0] == 1 and c.groups == 1 and c.output_padding[0] == 0
    assert mod.right_pad == k - s and k in (s, 2 * s), (k, s)
    W = c.weight.detach().to(dtype)  # [Cin, Cout, k]
    cin, cout = W.shape[0], W.shape[1]
    cur = W[:, :, :s].permute(0, 2, 1).reshape(cin, s * cout)  # column r*Cout + co <- W[ci, co, r]
    taps = [cur]
    if k == 2 * s:
        prev = W[:, :, s:].permute(0, 2, 1).reshape(cin, s * cout)  # x[t-1] contributes W[ci, co, r+s]
        taps = [prev, cur]  # tap 0 = shift 1, tap 1 = shift 0
    w = torch.stack(taps, 0).contiguous()
    b = c.bias.detach().float().repeat(s).contiguous()
    return dict(w=w, b=b, dil=1, s=s, cout=cout)


class FastVocoder:
    """Runs ``decoder.decoder`` (the conv vocoder after the ConvNeXt upsamplers) with fused kernels.

    Input [B, C_latent, T4] (channel-first, like the eager module) or channels-last with ``channels_last=True``.
    Returns [B, 1, T4 * 480] clamped to [-1, 1], like the tail of ``Qwen3TTSTokenizerV2Decoder.forward``.
    """

    def __init__(self, decoder: "M.Qwen3TTSTokenizerV2Decoder", dtype=None):
        dtype = dtype or next(decoder.parameters()).dtype
        self.dtype = dtype
        mods = list(decoder.decoder)
        assert isinstance(mods[0], M.Qwen3TTSTokenizerV2CausalConvNet)
        assert isinstance(mods[-2], M.SnakeBeta) and isinstance(mods[-1], M.Qwen3TTSTokenizerV2CausalConvNet)
        self.conv0 = _pack_conv(mods[0], dtype)
        self.blocks = []
        for blk in mods[1:-2]:
            assert isinstance(blk, M.Qwen3TTSTokenizerV2DecoderDecoderBlock)
            snake, tconv, *units = list(blk.block)
            ub = []
            for u in units:
                ub.append(dict(s1=_snake_consts(u.act1), c1=_pack_conv(u.conv1, dtype),
                               s2=_snake_consts(u.act2), c2=_pack_conv(u.conv2, dtype)))
            self.blocks.append(dict(s=_snake_consts(snake), t=_pack_tconv(tconv, dtype), units=ub))
        self.snake_f = _snake_consts(mods[-2])
        self.conv_f = _pack_conv(mods[-1], dtype)

    def _next_act(self, bi, ui):
        """SnakeBeta that consumes the output of unit ui of block bi (and whether the raw value is still needed)."""
        units = self.blocks[bi]["units"]
        if ui + 1 < len(units):
            return units[ui + 1]["s1"], True          # next unit: conv1 input (act) + residual (raw)
        if bi + 1 < len(self.blocks):
            return self.blocks[bi + 1]["s"], False    # next block's transposed conv input
        return self.snake_f, False                    # final conv input

    def __call__(self, h: torch.Tensor, channels_last: bool = False) -> torch.Tensor:
        x = h if channels_last else h.transpose(1, 2)
        x = x.to(self.dtype)
        if x.stride(2) != 1:
            x = x.contiguous()
        c = self.conv0
        act = cconv(x, c["w"], c["b"], dil=c["dil"], act=self.blocks[0]["s"], raw=False)
        for bi, blk in enumerate(self.blocks):
            t = blk["t"]
            B, T, _ = act.shape
            raw, act = cconv(act, t["w"], t["b"], act=blk["units"][0]["s1"], out_rep=t["cout"])
            raw, act = raw.view(B, T * t["s"], t["cout"]), act.view(B, T * t["s"], t["cout"])
            for ui, u in enumerate(blk["units"]):
                # hmid = snake2(conv1(snake1(x)));  x = conv2(hmid) + x, emitted as (x, snake_next(x))
                nact, need_raw = self._next_act(bi, ui)
                if fusable_unit(t["cout"], act.dtype):  # memory-bound 1x1 conv: keep hmid on chip (cunit)
                    o = cunit(act, u, res=raw, act=nact, raw=need_raw)
                else:
                    hmid = cconv(act, u["c1"]["w"], u["c1"]["b"], dil=u["c1"]["dil"], act=u["s2"], raw=False)
                    o = cconv(hmid, u["c2"]["w"], u["c2"]["b"], res=raw, act=nact, raw=need_raw)
                raw, act = o if need_raw else (None, o)
        c = self.conv_f
        y = cconv(act, c["w"], c["b"], dil=c["dil"])  # [B, T, 1]
        return y.transpose(1, 2).clamp(min=-1, max=1)


# ----------------------------------------------------------------------------------------------- install
def fast_decoder_forward(dec: "M.Qwen3TTSTokenizerV2Decoder", codes: torch.Tensor, fv: FastVocoder) -> torch.Tensor:
    """Same as ``Qwen3TTSTokenizerV2Decoder.forward`` with the vocoder replaced by ``fv``."""
    if codes.shape[1] != dec.config.num_quantizers:
        raise ValueError(f"Expected {dec.config.num_quantizers} layer of codes, got {codes.shape[1]}")
    hidden = dec.quantizer.decode(codes)
    hidden = dec.pre_conv(hidden).transpose(1, 2)
    hidden = dec.pre_transformer(inputs_embeds=hidden).last_hidden_state
    hidden = hidden.permute(0, 2, 1)
    for blocks in dec.upsample:
        for block in blocks:
            hidden = block(hidden)
    return fv(hidden)


class BucketGraphDecoder:
    """Whole decoder forward (HF quantizer / pre_conv / transformer / ConvNeXt upsamplers + FastVocoder) as one CUDA
    Graph per length bucket, B = 1. Codes are zero-padded at the end up to the bucket; every op is causal, so the
    padding only produces trailing samples, which are cut. Graphs are captured lazily (first call of a bucket) and
    share one memory pool (they never run concurrently). The tokenizer's ``chunked_decode`` calls the decoder with at
    most 300 + 25 frames, so the buckets stop at 336; longer calls fall back to the eager front + FastVocoder.
    Not bit-identical to the unpadded call (different lengths pick different GEMM tiles); SNR vs fp32 is checked in
    bench_fast_c2w.py."""

    BUCKETS = (16, 32, 48, 64, 96, 128, 160, 192, 256, 336)

    def __init__(self, dec, fv):
        self.dec, self.fv = dec, fv
        self.up = int(dec.total_upsample)
        self.graphs = {}
        self.pool = None

    def bucket(self, T):
        for b in self.BUCKETS:
            if T <= b:
                return b
        return None

    def _capture(self, Tb, device):
        codes = torch.zeros(1, self.dec.config.num_quantizers, Tb, dtype=torch.long, device=device)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):  # warm-up: Triton autotune / cuBLAS heuristics outside the capture
            for _ in range(2):
                fast_decoder_forward(self.dec, codes, self.fv)
        torch.cuda.current_stream().wait_stream(s)
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            out = fast_decoder_forward(self.dec, codes, self.fv)
        return g, codes, out

    @torch.inference_mode()
    def __call__(self, codes: torch.Tensor) -> Optional[torch.Tensor]:
        T = codes.shape[-1]
        Tb = self.bucket(T)
        if codes.shape[0] != 1 or Tb is None:
            return None
        if Tb not in self.graphs:
            self.graphs[Tb] = self._capture(Tb, codes.device)
        g, cin, out = self.graphs[Tb]
        cin[..., :T].copy_(codes)
        cin[..., T:].zero_()
        g.replay()
        return out[..., :T * self.up].clone()


def _graph_or_eager_forward(dec, codes, fv, gd):
    if codes.shape[1] != dec.config.num_quantizers:
        raise ValueError(f"Expected {dec.config.num_quantizers} layer of codes, got {codes.shape[1]}")
    if gd is not None and not torch.cuda.is_current_stream_capturing():
        y = gd(codes)
        if y is not None:
            return y
    return fast_decoder_forward(dec, codes, fv)


def install(tts_or_decoder, mode: Optional[str] = None) -> FastVocoder:
    """Route the speech decoder's forward through the fused vocoder (idempotent).

    mode "graph" (default, env C2W_MODE): B = 1 calls of <= 336 frames replay a per-length-bucket CUDA Graph of the
    whole decoder (BucketGraphDecoder); other calls use mode "eager". mode "eager": HF front (quantizer / transformer / upsamplers) + FastVocoder.
    Accepts a Qwen3TTSModel or the decoder module."""
    import os
    mode = mode or os.environ.get("C2W_MODE", "graph")
    dec = tts_or_decoder
    if not isinstance(dec, M.Qwen3TTSTokenizerV2Decoder):
        dec = tts_or_decoder.model.speech_tokenizer.model.decoder
    fv = getattr(dec, "_fast_vocoder", None)
    if fv is None:
        fv = FastVocoder(dec)
        dec._fast_vocoder = fv
    gd = None
    if mode == "graph" and dec.config._attn_implementation == "eager":
        mode = "eager"  # HF's eager attention mask does a host->device copy: not capturable (sdpa / FA2 are)
    if mode == "graph":
        gd = getattr(dec, "_bucket_graphs", None)
        if gd is None:
            gd = BucketGraphDecoder(dec, fv)
            dec._bucket_graphs = gd
    dec.forward = lambda codes, _d=dec, _f=fv, _g=gd: _graph_or_eager_forward(_d, codes, _f, _g)
    return fv


def uninstall(tts_or_decoder):
    """Restore the eager forward (the packed weights / graphs stay cached on the decoder for a later install)."""
    dec = tts_or_decoder
    if not isinstance(dec, M.Qwen3TTSTokenizerV2Decoder):
        dec = tts_or_decoder.model.speech_tokenizer.model.decoder
    dec.__dict__.pop("forward", None)


# ----------------------------------------------------------------------------------------------- streaming
def _make_mixin():
    class _FusedVocoderMixin:
        """Mixin for ``StreamingCode2Wav`` (or a subclass such as batch_lab's ``RowStreamingCode2Wav``) with the vocoder (``decoder.decoder``) run by the fused kernels, exact & stateful.

        Every conv input lives in a channels-last buffer ``[B, P + rows_max, C]`` whose first P rows are the
        causal history (P = (k-1)*dil, 1 for the polyphase transposed conv). Each kernel writes its output straight
        into the next buffer at row P (``out=`` view), so there are no ``cat``/``pad`` copies; after the step the
        last P rows are moved to the front. The buffers are registered in ``_conv_state`` so ``reset()`` and
        ``GraphedStep`` snapshot/restore cover them. Activations are stored pre-SnakeBeta (Snake runs on load).
        """

        def __init__(self, decoder, *a, compile_front: bool = False, **k):
            self.fv = getattr(decoder, "_fast_vocoder", None) or FastVocoder(decoder)
            super().__init__(decoder, *a, **k)
            self._upsample = self._upsample_eager
            if compile_front:
                # quantizer + pre_conv + sliding-window transformer, and the ConvNeXt upsamplers: ~550 small eager ops
                # per step (the fixed cost of a streaming step) -> Inductor-fused kernels. One static-shape compile per
                # chunk size N; GraphedStep warms up (= compiles) before capturing.
                import torch._dynamo.config as dc
                for key in ("recompile_limit", "cache_size_limit"):
                    if hasattr(dc, key):
                        setattr(dc, key, max(getattr(dc, key), 64))
                self.front = torch.compile(self.front, dynamic=False)
                # the ConvNeXt upsamplers stay eager: Inductor's meta stride for their depthwise conv disagrees with
                # cuDNN at T = 2 (N = 1 chunk) -> assert_size_stride failure (torch 2.8)
                if compile_front == "all":
                    self._upsample = torch.compile(self._upsample_eager, dynamic=False)

        def _upsample_eager(self, h):
            for blocks in self.dec.upsample:
                for b in blocks:
                    h = self._run(b, h)
            return h

        def _alloc(self):
            super()._alloc()
            fv, B, dev, dt = self.fv, self.B, self.device, self.dtype
            up = 1
            for f in self.cfg.upsampling_ratios:
                up *= f
            rows = self.max_chunk * up
            self._bufs = []  # (name, P, tensor, rows-per-latent-row) for the history slide

            def hist(name, P, C, r, mult):  # conv input with P history rows (registered as streaming state)
                t = torch.zeros(B, P + r, C, device=dev, dtype=dt)
                self._conv_state[name] = t
                self._bufs.append((name, P, t, mult))
                return (P, t)

            def tmp(C, r):  # per-step scratch, no state
                return torch.zeros(B, r, C, device=dev, dtype=dt)

            c0 = fv.conv0
            self._in0 = hist("fv_in0", (c0["w"].shape[0] - 1) * c0["dil"], c0["w"].shape[1], rows, 1)
            self._plan = []
            mult = 1
            for bi, blk in enumerate(fv.blocks):
                t = blk["t"]
                tin = hist(f"fv_b{bi}_tin", t["w"].shape[0] - 1, t["w"].shape[1], rows, mult)
                rows *= t["s"]
                mult *= t["s"]
                units = []
                for ui, u in enumerate(blk["units"]):
                    c1 = u["c1"]
                    C = c1["w"].shape[1]
                    units.append(dict(act=hist(f"fv_b{bi}_u{ui}", (c1["w"].shape[0] - 1) * c1["dil"], C, rows, mult),
                                      raw=tmp(C, rows), hmid=tmp(c1["w"].shape[2], rows)))
                self._plan.append((tin, units))
            cf = fv.conv_f
            self._inf = hist("fv_inf", (cf["w"].shape[0] - 1) * cf["dil"], cf["w"].shape[1], rows, mult)
            self._wav = torch.zeros(B, rows, 1, device=dev, dtype=dt)

        def _dst(self, bi, ui):
            """(act buffer view rows, raw view or None) receiving the output of unit ui of block bi."""
            units = self._plan[bi][1]
            if ui + 1 < len(units):
                return units[ui + 1]["act"], units[ui + 1]["raw"]
            if bi + 1 < len(self._plan):
                return self._plan[bi + 1][0], None
            return self._inf, None

        def back(self, h):
            h = self._upsample(h)
            fv, B = self.fv, self.B
            n0 = n = h.shape[-1]
            P, t = self._in0
            t[:, P:P + n].copy_(h.transpose(1, 2))
            Pt, bt = self._plan[0][0]
            c = fv.conv0
            cconv(t[:, :P + n], c["w"], c["b"], dil=c["dil"], x_off=P, act=fv.blocks[0]["s"], raw=False,
                  out_act=bt[:, Pt:Pt + n])
            for bi, (blk, (tin, units)) in enumerate(zip(fv.blocks, self._plan)):
                tc = blk["t"]
                Pt, bt = tin
                Pu, bu = units[0]["act"]
                s, C = tc["s"], tc["cout"]
                # polyphase output [B, n, s*C] == rows .. + n*s of a [B, *, C] buffer (same memory, any B)
                pv_act = torch.as_strided(bu, (B, n, s * C), (bu.stride(0), s * C, 1), bu.storage_offset() + Pu * C)
                r0 = units[0]["raw"]
                pv_raw = torch.as_strided(r0, (B, n, s * C), (r0.stride(0), s * C, 1), r0.storage_offset())
                cconv(bt[:, :Pt + n], tc["w"], tc["b"], x_off=Pt, act=blk["units"][0]["s1"], out_rep=C,
                      out=pv_raw, out_act=pv_act)
                n = n * s
                for ui, U in enumerate(units):
                    u = blk["units"][ui]
                    Pu, bu = U["act"]
                    (Po, bo), raw_dst = self._dst(bi, ui)
                    nact, need_raw = fv._next_act(bi, ui)
                    if fusable_unit(C, bu.dtype):
                        cunit(bu[:, :Pu + n], u, x_off=Pu, res=U["raw"][:, :n], act=nact, raw=need_raw,
                              out=raw_dst[:, :n] if need_raw else None, out_act=bo[:, Po:Po + n])
                        continue
                    hm = U["hmid"][:, :n]
                    cconv(bu[:, :Pu + n], u["c1"]["w"], u["c1"]["b"], dil=u["c1"]["dil"], x_off=Pu, act=u["s2"],
                          raw=False, out_act=hm)
                    cconv(hm, u["c2"]["w"], u["c2"]["b"], res=U["raw"][:, :n], act=nact, raw=need_raw,
                          out=raw_dst[:, :n] if need_raw else None, out_act=bo[:, Po:Po + n])
            Pf, bf = self._inf
            cf = fv.conv_f
            wav = self._wav[:, :n]
            cconv(bf[:, :Pf + n], cf["w"], cf["b"], dil=cf["dil"], x_off=Pf, out=wav)
            # slide the histories: rows m .. m + P of each buffer -> front
            for name, P, t, mult in self._bufs:
                if P > 0:
                    m = n0 * mult
                    t[:, :P].copy_(t[:, m:m + P].clone())
            return wav.transpose(1, 2).clamp(min=-1, max=1)

    return _FusedVocoderMixin


_CLASSES = {}


def fused_class(base):
    """``base`` (a StreamingCode2Wav class) with the fused vocoder: ``fused_class(RowStreamingCode2Wav)(dec, ...)``."""
    if base not in _CLASSES:
        if "mixin" not in _CLASSES:
            _CLASSES["mixin"] = _make_mixin()
        _CLASSES[base] = type("Fused" + base.__name__, (_CLASSES["mixin"], base), {})
    return _CLASSES[base]


def FusedStreamingCode2Wav(decoder, batch=1, max_chunk=64, max_frames=1 << 15, snake="precompute", compile_front=False):
    from stream_c2w import StreamingCode2Wav
    return fused_class(StreamingCode2Wav)(decoder, batch=batch, max_chunk=max_chunk, max_frames=max_frames, snake=snake,
                                          compile_front=compile_front)
