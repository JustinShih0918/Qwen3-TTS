"""Triton skinny GEMM (gemv_kernels.linear) vs an fp32 reference."""
import pytest
import torch
import torch.nn.functional as F

from qwen_tts.core.models import gemv_kernels as G

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and G.HAS_TRITON), reason="needs a GPU + triton")
dev, dt = "cuda", torch.bfloat16


def _check(x, w, fn=G.linear):
    y = fn(x, w)
    ref = (x.float() @ w.float().t())
    assert y.shape == (*x.shape[:-1], w.shape[0]) and y.dtype == x.dtype
    # bf16 output rounding (~0.4% relative) plus fp32 summation-order differences
    err = (y.float() - ref).abs().max().item()
    assert err <= 1e-2 * ref.abs().max().item() + 1e-3, err
    # and as close to F.linear as F.linear is to the fp32 reference
    err_f = (F.linear(x, w).float() - ref).abs().max().item()
    assert err <= 2 * err_f + 1e-3, (err, err_f)


@pytest.mark.parametrize("M", [1, 2, 7, 16])
@pytest.mark.parametrize("N,K", [(4096, 1024), (1024, 2048), (6144, 1024), (1024, 3072), (2048, 1024), (1000, 1000)])
def test_matches_reference(M, N, K):
    torch.manual_seed(0)
    x = torch.randn(M, K, device=dev, dtype=dt)
    w = torch.randn(N, K, device=dev, dtype=dt) * 0.02
    _check(x, w, G.gemv if M == 1 else G.gemm_skinny)
    _check(x, w)  # dispatcher


def test_strided_rows_and_3d_input():
    torch.manual_seed(1)
    h = torch.randn(4, 3, 1024, device=dev, dtype=dt)  # [B, S, H]; h[:, -1] is a strided view
    w = torch.randn(2048, 1024, device=dev, dtype=dt) * 0.02
    _check(h[:, -1], w)
    _check(h[:1, -1:], w)  # [1, 1, H] -> one row
    _check(h, w)  # 12 rows, 3-D


def test_falls_back_above_max_rows():
    x = torch.randn(64 if G.MAX_ROWS > 1 else 2, 1024, device=dev, dtype=dt)
    w = torch.randn(512, 1024, device=dev, dtype=dt)
    assert torch.equal(G.linear(x, w), F.linear(x, w))


@pytest.mark.parametrize("I,K", [(3072, 1024), (1000, 1000)])
def test_gemv_silu_mul_matches_unfused(I, K):
    from qwen_tts.core.models import fast_kernels as FK

    torch.manual_seed(2)
    x = torch.randn(1, K, device=dev, dtype=dt)
    w = torch.randn(2 * I, K, device=dev, dtype=dt) * 0.03
    y = G.gemv_silu_mul(x, w)
    ref32 = x.float() @ w.float().t()
    ref = F.silu(ref32[:, :I]) * ref32[:, I:]
    unfused = FK.silu_mul(F.linear(x, w))
    assert y.shape == (1, I) and y.dtype == dt
    err = (y.float() - ref).abs().max().item()
    err_u = (unfused.float() - ref).abs().max().item()
    assert err <= 2 * err_u + 1e-3, (err, err_u)
