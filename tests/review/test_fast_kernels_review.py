"""Review tests for qwen_tts/core/models/fast_kernels.py (runs on GPU, or on CPU via the Triton interpreter).

Beyond tests/test_fast_kernels.py this covers: non-power-of-2 widths (mask paths), extreme magnitudes,
the real model's head geometry, radix-select ties / -inf rows, and the qk_norm_rope cos/sin batch contract.
"""
import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("fast_kernels_review", ROOT / "qwen_tts/core/models/fast_kernels.py")
K = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(K)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT, EPS = torch.bfloat16, 1e-6
pytestmark = pytest.mark.skipif(not K.HAS_TRITON, reason="needs triton")


def _exact(a, b):
    return (a == b).float().mean().item()


@pytest.mark.parametrize("n", [1024, 2048, 1000])          # 1000: BLOCK=1024 with a masked tail
@pytest.mark.parametrize("scale", [1e-3, 3.0, 300.0])      # tiny / normal / massive-activation rows
def test_rmsnorm_bitexact(n, scale):
    g = torch.Generator().manual_seed(n)
    x = (torch.randn(3, n, generator=g) * scale).to(DT).to(DEV)
    w = torch.randn(n, generator=g).to(DT).to(DEV)
    # Reduction order differs (tree vs torch's), so allow a vanishing fraction of 1-ulp flips.
    assert _exact(K.rmsnorm(x, w, EPS), K.rmsnorm_ref(x, w, EPS)) > 0.995


def test_add_rmsnorm_residual_exact_and_massive_channel():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(2, 1024, generator=g)
    x[:, 17] = 2.0e4                                       # Talker/CP have channels ~1e4-1e5 x median rms
    x = x.to(DT).to(DEV)
    r = torch.randn(2, 1024, generator=g).to(DT).to(DEV)
    w = torch.randn(1024, generator=g).to(DT).to(DEV)
    s, y = K.add_rmsnorm(x, r, w, EPS)
    s_ref, y_ref = K.add_rmsnorm_ref(x, r, w, EPS)
    assert torch.equal(s, s_ref)
    assert _exact(y, y_ref) > 0.995


@pytest.mark.parametrize("nh,nkv,B,S", [(16, 8, 1, 1), (16, 8, 1, 2), (16, 8, 3, 1), (16, 8, 1, 7)])
def test_qk_norm_rope_model_geometry(nh, nkv, B, S):
    hd = 128
    g = torch.Generator().manual_seed(nh * 100 + S)
    qkv = torch.randn(B, S, (nh + 2 * nkv) * hd, generator=g).to(DT).to(DEV)
    qn = torch.randn(hd, generator=g).to(DT).to(DEV)
    kn = torch.randn(hd, generator=g).to(DT).to(DEV)
    pos = torch.randint(0, 4000, (B, S), generator=g)
    inv = 1.0 / (1e6 ** (torch.arange(0, hd, 2).float() / hd))
    ang = pos[..., None].float() * inv
    ang = torch.cat([ang, ang], -1)
    cos, sin = ang.cos().to(DT).to(DEV), ang.sin().to(DT).to(DEV)
    q, k, v = qkv.clone().split([nh * hd, nkv * hd, nkv * hd], -1)
    q_ref, k_ref = K.qk_norm_rope_ref(q.reshape(B, S, nh, hd), k.reshape(B, S, nkv, hd), qn, kn, cos, sin, EPS)
    q, k, v = qkv.split([nh * hd, nkv * hd, nkv * hd], -1)
    v_before = v.clone()
    q, k = K.qk_norm_rope(q.view(B, S, nh, hd), k.view(B, S, nkv, hd), qn, kn, cos, sin, EPS)
    assert _exact(q, q_ref) > 0.995 and _exact(k, k_ref) > 0.995
    assert torch.equal(v, v_before), "kernel must not touch the v slice"


def test_qk_norm_rope_broadcast_cos():
    """cos/sin of shape [1,S,D] with B>1 is legal for the torch reference (broadcast), but the original kernel
    indexed COS + tok*D for tok < B*S, i.e. it read past the end of the table (garbage / NaN rows for b>0).
    Fixed on the review branch by expanding cos/sin to [B,S,D] first."""
    B, S, nh, nkv, hd = 3, 1, 16, 8, 128
    g = torch.Generator().manual_seed(3)
    qkv = torch.randn(B, S, (nh + 2 * nkv) * hd, generator=g).to(DT).to(DEV)
    qn = torch.randn(hd, generator=g).to(DT).to(DEV)
    kn = torch.randn(hd, generator=g).to(DT).to(DEV)
    ang = torch.rand(1, S, hd // 2, generator=g) * 50
    ang = torch.cat([ang, ang], -1)
    cos, sin = ang.cos().to(DT).to(DEV), ang.sin().to(DT).to(DEV)
    q, k, _ = qkv.clone().split([nh * hd, nkv * hd, nkv * hd], -1)
    q_ref, k_ref = K.qk_norm_rope_ref(q.reshape(B, S, nh, hd), k.reshape(B, S, nkv, hd), qn, kn, cos, sin, EPS)
    q, k, _ = qkv.split([nh * hd, nkv * hd, nkv * hd], -1)
    q, k = K.qk_norm_rope(q.view(B, S, nh, hd), k.view(B, S, nkv, hd), qn, kn, cos, sin, EPS)
    assert torch.isfinite(q.float()).all() and torch.isfinite(k.float()).all()
    assert _exact(q, q_ref) > 0.995 and _exact(k, k_ref) > 0.995


@pytest.mark.parametrize("n", [3072, 1000])
def test_silu_mul(n):
    g = torch.Generator().manual_seed(n)
    gu = (torch.randn(2, 2 * n, generator=g) * 4).to(DT).to(DEV)
    a, b = gu.chunk(2, -1)
    ref = torch.nn.functional.silu(a) * b
    out = K.silu_mul(gu)
    # GPU tl.exp is ex2.approx based -> occasional 1-ulp flips vs torch; never more than 1 ulp.
    ulp = (ref.float().abs() * 2 ** -7).clamp_min(1e-30)
    assert ((out.float() - ref.float()).abs() <= ulp * 1.01).all()


def _kept_set(logits, temp, k):
    l = logits.float() / temp
    kth = torch.topk(l, min(k, l.shape[-1])).values[-1]
    return l >= kth


@pytest.mark.parametrize("case", ["ties", "neg_inf", "k_ge_finite"])
def test_sample_topk_support(case):
    """Samples must stay in HF's top-k set (ties at the k-th value kept, -inf never sampled)."""
    V, k = 2048, 50
    g = torch.Generator().manual_seed(7)
    logits = torch.randn(V, generator=g)
    if case == "ties":
        logits = torch.randint(0, 6, (V,), generator=g).float()       # heavy ties at the threshold
    elif case == "neg_inf":
        logits[100:] = float("-inf")
    elif case == "k_ge_finite":
        logits[:] = float("-inf"); logits[:20] = torch.randn(20, generator=g)  # fewer finite than k
    rows = logits.expand(256, V).contiguous().to(DEV)
    keep = _kept_set(logits, 0.9, k) & torch.isfinite(logits)
    seed = torch.tensor([99], dtype=torch.long, device=DEV)
    seen = torch.zeros(V, dtype=torch.bool)
    for _ in range(4):
        seed += 1
        out = K.sample_topk(rows, 0.9, k, seed, call_id=2).cpu()
        assert keep[out].all(), "sampled outside the HF top-k support"
        seen[out] = True
    if case != "ties":
        assert seen.sum() > 1


def test_sample_topk_rows_and_calls_independent():
    """Same seed, different call_id / row -> different Philox streams (no accidental reuse)."""
    V = 2048
    logits = torch.zeros(64, V, device=DEV)       # uniform -> sample == argmax of Gumbel noise
    seed = torch.tensor([5], dtype=torch.long, device=DEV)
    a = K.sample_topk(logits, 1.0, None, seed, call_id=0).cpu()
    b = K.sample_topk(logits, 1.0, None, seed, call_id=1).cpu()
    assert len(set(a.tolist())) > 32                # rows differ
    assert (a != b).float().mean() > 0.9            # call sites differ


def test_sample_topk_offset_range():
    """Philox offsets are (call_id*4096 + row)*BLOCK + col in int32. Document the safe envelope:
    call_id < 2^31 / (4096*BLOCK). For the talker (V=3072 -> BLOCK 4096) that is call_id < 128; the fast
    path uses call_id 0..15. Rows must stay < 4096 or streams of neighbouring call_ids overlap."""
    BLOCK = 4096
    assert (15 * 4096 + 4095) * BLOCK + BLOCK - 1 < 2 ** 31
    assert (128 * 4096) * BLOCK >= 2 ** 31
