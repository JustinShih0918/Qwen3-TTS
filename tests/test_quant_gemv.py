# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""Packed W8 / W4 GEMVs (gemv_kernels.QWeight) against the dequantized fp32 reference."""
import pytest
import torch
import torch.nn.functional as F

from qwen_tts.core.models import gemv_kernels as GK

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and GK.HAS_TRITON), reason="needs a GPU + triton")
DEV = "cuda"

# the Qwen3-TTS-0.6B decode shapes: qkv, o, gate_up, down, cp head / codec head
SHAPES = [(4096, 1024), (1024, 2048), (6144, 1024), (1024, 3072), (2048, 1024), (3072, 1024)]


def _quantize(w, bits, group):
    """Symmetric absmax RTN, the format cp-opt's qstore uses (codes int8, scales fp32)."""
    N, K = w.shape
    qmax = 2 ** (bits - 1) - 1
    g = K if bits == 8 else group
    G = w.float().view(N, K // g, g)
    s = (G.abs().amax(-1) / qmax).clamp_min(1e-12)
    codes = (G / s[..., None]).round().clamp(-qmax, qmax).to(torch.int8).view(N, K)
    return codes, (s[:, 0] if bits == 8 else s)


def _qw(N, K, bits, group=64, max_rows=1, seed=0):
    torch.manual_seed(seed)
    w = (torch.randn(N, K, device=DEV) * 0.02).to(torch.bfloat16)
    codes, s = _quantize(w, bits, group)
    return w, GK.QWeight(w, codes, s, group if bits == 4 else 0, max_rows=max_rows)


def _close(y, ref):
    err = (y.float() - ref).abs().max().item()
    tol = 2e-2 * ref.abs().max().item() + 1e-3  # bf16 output rounding (8 mantissa bits)
    assert err <= tol, (err, tol)


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("N,K", SHAPES)
def test_qgemv_matches_dequant(bits, N, K):
    w, qw = _qw(N, K, bits)
    x = torch.randn(1, K, device=DEV).to(torch.bfloat16)
    ref = x.float() @ qw.dequant().T
    _close(GK.qgemv(x, qw), ref)


@pytest.mark.parametrize("bits", [8, 4])
def test_dequant_matches_codes(bits):
    """The packed storage (nibble order, +8 offset, group scales) round-trips to codes * scales."""
    N, K = 64, 1024
    torch.manual_seed(1)
    w = (torch.randn(N, K, device=DEV) * 0.02).to(torch.bfloat16)
    codes, s = _quantize(w, bits, 64)
    qw = GK.QWeight(w, codes, s, 64 if bits == 4 else 0)
    g = K if bits == 8 else 64
    ref = (codes.float().view(N, K // g, g) * s.view(N, -1)[..., None]).view(N, K)
    assert torch.equal(qw.dequant(), ref)


@pytest.mark.parametrize("bits", [8, 4])
def test_w4_extreme_codes(bits):
    """Codes at both ends of the range (-8 / +7 for W4, -127 / +127 for W8) survive the packing."""
    N, K = 32, 1024
    lo, hi = (-8, 7) if bits == 4 else (-127, 127)
    codes = torch.randint(lo, hi + 1, (N, K), device=DEV, dtype=torch.int8)
    codes[:, :2] = torch.tensor([lo, hi], device=DEV, dtype=torch.int8)
    s = torch.rand(N, K // 64 if bits == 4 else 1, device=DEV) * 0.01 + 1e-3
    w = torch.zeros(N, K, device=DEV, dtype=torch.bfloat16)
    qw = GK.QWeight(w, codes, s, 64 if bits == 4 else 0)
    x = torch.randn(1, K, device=DEV).to(torch.bfloat16)
    _close(GK.qgemv(x, qw), x.float() @ qw.dequant().T)


@pytest.mark.parametrize("bits", [8, 4])
def test_qgemv_silu_mul(bits):
    I, K = 3072, 1024
    w, qw = _qw(2 * I, K, bits)
    x = torch.randn(1, K, device=DEV).to(torch.bfloat16)
    gu = (x.float() @ qw.dequant().T).to(torch.bfloat16).float()
    ref = (F.silu(gu[:, :I]).to(torch.bfloat16).float() * gu[:, I:])
    _close(GK.qgemv_silu_mul(x, qw), ref)


@pytest.mark.parametrize("bits", [8, 4])
def test_linear_dispatch(bits):
    """Registered weights go through the packed GEMV up to max_rows rows, then fall back to BF16."""
    N, K = 1024, 2048
    w, qw = _qw(N, K, bits, max_rows=2)
    GK.clear_quant()
    GK.register_quant(qw)
    try:
        deq = qw.dequant()
        for rows in (1, 2):
            x = torch.randn(1, rows, K, device=DEV).to(torch.bfloat16)
            y = GK.linear(x, w)
            assert y.shape == (1, rows, N)
            _close(y, x.float() @ deq.T)
        x = torch.randn(1, 3, K, device=DEV).to(torch.bfloat16)
        assert torch.equal(GK.linear(x, w), F.linear(x, w))  # 3 rows > max_rows: BF16 path
        w2 = w.clone()  # an unregistered weight is unaffected
        x = torch.randn(1, 1, K, device=DEV).to(torch.bfloat16)
        assert torch.equal(GK.linear(x, w2), GK.linear(x, w2.clone()))
    finally:
        GK.clear_quant()
