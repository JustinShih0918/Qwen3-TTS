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


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("N,K", SHAPES)
def test_qgemv_matches_dequant(bits, N, K, rows):
    w, qw = _qw(N, K, bits, max_rows=2)
    x = torch.randn(rows, K, device=DEV).to(torch.bfloat16)
    ref = x.float() @ qw.dequant().T
    y = GK.qgemv(x, qw)
    assert y.shape == (rows, N)
    _close(y, ref)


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


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("bits", [8, 4])
def test_qgemv_silu_mul(bits, rows):
    I, K = 3072, 1024
    w, qw = _qw(2 * I, K, bits, max_rows=2)
    x = torch.randn(rows, K, device=DEV).to(torch.bfloat16)
    gu = (x.float() @ qw.dequant().T).to(torch.bfloat16).float()
    ref = (F.silu(gu[:, :I]).to(torch.bfloat16).float() * gu[:, I:])
    y = GK.qgemv_silu_mul(x, qw)
    assert y.shape == (rows, I)
    _close(y, ref)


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


def test_two_rows_match_one_row_launches():
    """Row r of a 2-row launch equals a 1-row launch on row r up to fp32 accumulation order."""
    N, K = 4096, 1024
    for bits in (8, 4):
        w, qw = _qw(N, K, bits, max_rows=2)
        x = torch.randn(2, K, device=DEV).to(torch.bfloat16)
        y2 = GK.qgemv(x, qw)
        for r in range(2):
            _close(y2[r : r + 1], GK.qgemv(x[r : r + 1], qw).float())


@pytest.mark.parametrize("dot2", [True, False])
@pytest.mark.parametrize("rows", [1, 2])
def test_w4_paths(monkeypatch, dot2, rows):
    """W4 with and without the v_dot2_f32_bf16 path (the fallback is what non-RDNA GPUs run)."""
    if dot2 and not GK._dot2_arch(torch.cuda.current_device()):
        pytest.skip("no v_dot2_f32_bf16 on this GPU")
    monkeypatch.setattr(GK, "_dot2_ok", lambda x: dot2)
    for N, K in [(1024, 2048), (6144, 1024), (1024, 3072)]:
        w, qw = _qw(N, K, 4, max_rows=2)
        x = torch.randn(rows, K, device=DEV).to(torch.bfloat16)
        deq = qw.dequant()
        _close(GK.qgemv(x, qw), x.float() @ deq.T)
        if N == 6144:
            gu = (x.float() @ deq.T).to(torch.bfloat16).float()
            ref = F.silu(gu[:, : N // 2]).to(torch.bfloat16).float() * gu[:, N // 2 :]
            _close(GK.qgemv_silu_mul(x, qw), ref)


@pytest.mark.parametrize("silu", [False, True])
@pytest.mark.parametrize("has_r", [True, False])
@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("bits,dot2", [(8, False), (4, True), (4, False)])
def test_qgemv_norm_matches_separate_kernels(monkeypatch, bits, dot2, rows, has_r, silu):
    """Fused add + RMSNorm prologue == fast_kernels.add_rmsnorm / rmsnorm followed by the packed GEMV."""
    from qwen_tts.core.models import fast_kernels as FK

    if dot2 and not GK._dot2_arch(torch.cuda.current_device()):
        pytest.skip("no v_dot2_f32_bf16 on this GPU")
    monkeypatch.setattr(GK, "_dot2_ok", lambda x: dot2)
    K, eps = 1024, 1e-6
    N = 6144 if silu else 4096
    w, qw = _qw(N, K, bits, max_rows=2)
    torch.manual_seed(3)
    x = torch.randn(1, rows, K, device=DEV).to(torch.bfloat16)
    r = torch.randn(1, rows, K, device=DEV).to(torch.bfloat16) if has_r else None
    nw = (1 + 0.1 * torch.randn(K, device=DEV)).to(torch.bfloat16)
    y, s = GK.qgemv_norm(x, r, nw, eps, qw, silu=silu)
    if has_r:
        s_ref, h = FK.add_rmsnorm(x, r, nw, eps)
        assert torch.equal(s, s_ref)  # the residual is bit-exact
    else:
        s_ref, h = x, FK.rmsnorm(x, nw, eps)
        assert s.data_ptr() == x.data_ptr()
    y_ref = (GK.qgemv_silu_mul if silu else GK.qgemv)(h, qw)
    assert y.shape == y_ref.shape
    _close(y, y_ref.float())


@pytest.mark.parametrize("policy", ["auto", "all", "0"])
def test_norm_fusable_policy(monkeypatch, policy):
    """auto fuses the norm only into plain W4 dot2 GEMVs (the one measured win); all: every packed GEMV; 0: none."""
    monkeypatch.setattr(GK, "FUSE_NORM", policy)
    monkeypatch.setattr(GK, "_dot2_ok", lambda x: True)
    K = 1024
    GK.clear_quant()
    try:
        w8, q8 = _qw(2048, K, 8, max_rows=2)
        w4, q4 = _qw(2048, K, 4, max_rows=2)
        GK.register_quant(q8)
        GK.register_quant(q4)
        x = torch.randn(1, 1, K, device=DEV).to(torch.bfloat16)
        got = {(b, s): GK.norm_fusable(x, w, silu=s) for b, w in ((8, w8), (4, w4)) for s in (False, True)}
        want = {"auto": {(4, False)}, "all": set(got), "0": set()}[policy]
        assert {k for k, v in got.items() if v} == want
        assert not GK.norm_fusable(torch.randn(1, 3, K, device=DEV).to(torch.bfloat16), w4)  # > max_rows
    finally:
        GK.clear_quant()
