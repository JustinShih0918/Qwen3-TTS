"""Unit tests: Triton fused kernels vs the PyTorch reference (bf16)."""
import pytest
import torch

from qwen_tts.core.models import fast_kernels as K

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and K.HAS_TRITON), reason="needs CUDA + triton")
dev, dt, eps = "cuda", torch.bfloat16, 1e-6


def _close(a, b):
    # count elements differing by more than 1 bf16 ulp-ish; allow a tiny fraction (fp32 reduction order)
    diff = (a.float() - b.float()).abs()
    tol = 1e-2 * b.float().abs() + 1e-3
    frac_bad = (diff > tol).float().mean().item()
    exact = (a == b).float().mean().item()
    return frac_bad, exact


@pytest.mark.parametrize("shape", [(1, 1, 1024), (4, 7, 1024), (3, 2048)])
def test_rmsnorm(shape):
    x = torch.randn(shape, device=dev, dtype=dt) * 3
    w = torch.randn(shape[-1], device=dev, dtype=dt)
    bad, exact = _close(K.rmsnorm(x, w, eps), K.rmsnorm_ref(x, w, eps))
    assert bad == 0 and exact > 0.99


def test_add_rmsnorm():
    x = torch.randn(2, 5, 1024, device=dev, dtype=dt)
    r = torch.randn(2, 5, 1024, device=dev, dtype=dt)
    w = torch.randn(1024, device=dev, dtype=dt)
    s, y = K.add_rmsnorm(x, r, w, eps)
    s_ref, y_ref = K.add_rmsnorm_ref(x, r, w, eps)
    assert torch.equal(s, s_ref)
    bad, exact = _close(y, y_ref)
    assert bad == 0 and exact > 0.99


@pytest.mark.parametrize("B,S", [(1, 1), (2, 1), (1, 9)])
def test_qk_norm_rope(B, S):
    nh, nkv, hd = 16, 8, 128
    qkv = torch.randn(B, S, (nh + 2 * nkv) * hd, device=dev, dtype=dt)
    qn = torch.randn(hd, device=dev, dtype=dt)
    kn = torch.randn(hd, device=dev, dtype=dt)
    ang = torch.rand(B, S, hd // 2, device=dev) * 100
    ang = torch.cat([ang, ang], -1)
    cos, sin = ang.cos().to(dt), ang.sin().to(dt)
    q, k, _ = qkv.clone().split([nh * hd, nkv * hd, nkv * hd], -1)
    q_ref, k_ref = K.qk_norm_rope_ref(q.reshape(B, S, nh, hd), k.reshape(B, S, nkv, hd), qn, kn, cos, sin, eps)
    q, k, _ = qkv.split([nh * hd, nkv * hd, nkv * hd], -1)
    q, k = K.qk_norm_rope(q.view(B, S, nh, hd), k.view(B, S, nkv, hd), qn, kn, cos, sin, eps)
    for a, b in ((q, q_ref), (k, k_ref)):
        bad, exact = _close(a, b)
        assert bad < 1e-3 and exact > 0.98, (bad, exact)


def test_silu_mul():
    gu = torch.randn(3, 1, 2 * 3072, device=dev, dtype=dt) * 4
    g, u = gu.chunk(2, -1)
    ref = torch.nn.functional.silu(g) * u
    bad, exact = _close(K.silu_mul(gu), ref)
    assert bad == 0 and exact > 0.99


@pytest.mark.parametrize("V,top_k,temp", [(2048, 50, 0.9), (3072, 50, 0.9), (2048, 5, 1.0), (300, 1000, 0.7)])
def test_sample_topk_distribution(V, top_k, temp):
    """Empirical distribution of the fused sampler == softmax(top_k(logits / T))."""
    torch.manual_seed(0)
    logits = torch.randn(V, device=dev) * 3
    n = 200_000
    seed = torch.tensor([1234], device=dev, dtype=torch.long)
    rows = logits.expand(4096, V).contiguous()
    samples = []
    for i in range(n // 4096 + 1):
        seed += 1
        samples.append(K.sample_topk(rows, temp, top_k, seed, call_id=0))
    s = torch.cat(samples)[:n]
    emp = torch.bincount(s, minlength=V).float() / n
    l = logits / temp
    k = min(top_k, V)
    kth = torch.topk(l, k).values[-1]
    p = torch.where(l >= kth, l, torch.full_like(l, float("-inf"))).softmax(-1)
    assert emp[p == 0].sum() == 0, "sampled a token outside the top-k set"
    tv = 0.5 * (emp - p).abs().sum().item()
    assert tv < 0.02, f"total variation {tv}"


def test_sample_topk_respects_masked():
    logits = torch.randn(8, 2048, device=dev)
    logits[:, 100:] = float("-inf")
    seed = torch.tensor([7], device=dev, dtype=torch.long)
    out = K.sample_topk(logits, 0.9, 50, seed, call_id=3)
    assert (out < 100).all()
