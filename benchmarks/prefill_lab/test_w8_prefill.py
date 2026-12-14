"""GPU: w8_gemm vs the dequantised fp32 reference, all Talker shapes, M = 2 .. 256 (run: python -m pytest -q test_w8_prefill.py)."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.mark.parametrize("N,K", [(4096, 1024), (1024, 2048), (6144, 1024), (1024, 3072)])
@pytest.mark.parametrize("M", [2, 17, 33, 64, 129, 256])
def test_w8_gemm(M, N, K):
    from w8_prefill import w8_gemm
    torch.manual_seed(M + N)
    x = torch.randn(M, K, device="cuda").bfloat16()
    q = torch.randint(-127, 128, (N, K), device="cuda", dtype=torch.int8)
    s = torch.rand(N, device="cuda") * 1e-3
    ref = (x.double() @ (q.double() * s.double()[:, None]).T)
    y = w8_gemm(x, q, s)
    rel = ((y.double() - ref).norm() / ref.norm()).item()
    assert rel < 4e-3, rel  # bf16 output rounding (2^-9) dominates


def test_w8_gemm_strided_rows():
    from w8_prefill import w8_gemm
    x = torch.randn(40, 2048, device="cuda").bfloat16()[:, :1024]  # row stride 2048
    q = torch.randint(-127, 128, (512, 1024), device="cuda", dtype=torch.int8)
    s = torch.rand(512, device="cuda")
    ref = x.float() @ (q.float() * s[:, None]).T
    assert ((w8_gemm(x, q, s).float() - ref).norm() / ref.norm()).item() < 4e-3


@pytest.mark.parametrize("M,N,K", [(37, 4096, 1024), (64, 1024, 3072), (2, 6144, 1024)])
def test_w8_gemm_kopt_layout(M, N, K):
    """kopt KvOp P1 interleaved W8 layout (kopt_cp._interleave with upc = 2) gives the same result."""
    from w8_prefill import w8_gemm
    torch.manual_seed(M)
    x = torch.randn(M, K, device="cuda").bfloat16()
    q = torch.randint(-127, 128, (N, K), device="cuda", dtype=torch.int8)
    s = torch.rand(N, device="cuda") * 1e-3
    its = K // 8 // 32 // 2
    qi = q.view(torch.int64).view(N, its, 2, 32).permute(0, 1, 3, 2).contiguous()  # == kopt_cp._interleave for W8
    assert torch.equal(w8_gemm(x, qi, s, kv_layout=True), w8_gemm(x, q, s))


@pytest.mark.parametrize("M", [3, 37, 48, 80])
def test_w8_gemm_split_k_deterministic(M):
    """split-K (o / down shapes) is run-to-run identical (fixed-order reduction) and the counters reset."""
    from w8_prefill import w8_gemm, _workspace
    torch.manual_seed(M)
    x = torch.randn(M, 3072, device="cuda").bfloat16()
    q = torch.randint(-127, 128, (1024, 3072), device="cuda", dtype=torch.int8)
    s = torch.rand(1024, device="cuda") * 1e-3
    ys = [w8_gemm(x, q, s) for _ in range(5)]
    assert all(torch.equal(ys[0], y) for y in ys[1:])
    assert int(_workspace(x.device)[1].abs().sum()) == 0
    ref = x.float() @ (q.float() * s[:, None]).t()
    assert ((ys[0].float() - ref).norm() / ref.norm()).item() < 4e-3
