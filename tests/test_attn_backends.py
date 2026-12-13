"""Attention-with-KV-cache backends (sdpa / triton) vs an fp32 reference, incl. graph capture."""
import pytest
import torch

from qwen_tts.core.models import attn_backends as A
from qwen_tts.core.models import fast_kernels as K

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
dev, dt = "cuda", torch.bfloat16
NH, NKV, HD = 16, 8, 128  # Qwen3-TTS talker / code predictor


def _backends():
    out = ["sdpa"]
    if K.HAS_TRITON and getattr(A, "attn_with_kvcache_triton", None) is not None:
        out.append("triton")
    return out


def _fn(name):
    return A.attn_with_kvcache_sdpa if name == "sdpa" else A.attn_with_kvcache_triton


def _case(B, S, L, seqlens):
    torch.manual_seed(0)
    kc = torch.randn(B, NKV, L, HD, device=dev, dtype=dt)
    vc = torch.randn(B, NKV, L, HD, device=dev, dtype=dt)
    q = torch.randn(B, S, NH, HD, device=dev, dtype=dt)
    k = torch.randn(B, S, NKV, HD, device=dev, dtype=dt)
    v = torch.randn(B, S, NKV, HD, device=dev, dtype=dt)
    sl = torch.tensor(seqlens, device=dev, dtype=torch.int32)
    return q, k, v, kc, vc, sl


@pytest.mark.parametrize("backend", _backends())
@pytest.mark.parametrize(
    "B,S,L,seqlens",
    [
        (1, 1, 64, [0]),            # first token
        (1, 1, 2304, [1500]),       # long talker cache
        (3, 1, 2304, [5, 700, 2200]),  # ragged batch
        (2, 2, 32, [0, 9]),         # code predictor first step (S=2)
        (1, 37, 256, [0]),          # prefill
        (4, 1, 17, [3, 16, 10, 2]),  # code predictor cache (17 slots)
    ],
)
def test_matches_reference(backend, B, S, L, seqlens):
    q, k, v, kc, vc, sl = _case(B, S, L, seqlens)
    kc_ref, vc_ref = kc.clone(), vc.clone()
    for b in range(B):
        kc_ref[b, :, seqlens[b] : seqlens[b] + S] = k[b].transpose(0, 1)
        vc_ref[b, :, seqlens[b] : seqlens[b] + S] = v[b].transpose(0, 1)
    ref = A.attn_with_kvcache_ref(q, kc_ref, vc_ref, [s + S for s in seqlens])
    out = _fn(backend)(q, kc, vc, k, v, sl)
    assert out.shape == (B, S, NH, HD) and out.dtype == dt
    # cache append is exact and touches only the S new slots
    assert torch.equal(kc, kc_ref) and torch.equal(vc, vc_ref)
    err = (out.float() - ref).abs().max().item()
    assert err < 2e-2, err


@pytest.mark.parametrize("backend", _backends())
def test_graph_replay_matches_eager(backend):
    B, S, L = 2, 1, 512
    q, k, v, kc, vc, sl = _case(B, S, L, [100, 300])
    fn = _fn(backend)
    kc0, vc0 = kc.clone(), vc.clone()
    eager = fn(q, kc, vc, k, v, sl).clone()
    # capture on fresh copies, then replay with the cache reset
    kc.copy_(kc0); vc.copy_(vc0)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(q, kc, vc, k, v, sl)  # warmup (triton JIT) outside capture
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn(q, kc, vc, k, v, sl)
    kc.copy_(kc0); vc.copy_(vc0)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)
    # a new position through the same graph (static buffers updated in place)
    sl += 1
    g.replay()
    kc2, vc2 = kc0.clone(), vc0.clone()
    for b, p in enumerate([100, 300]):
        kc2[b, :, p : p + 1] = k[b].transpose(0, 1)
        vc2[b, :, p : p + 1] = v[b].transpose(0, 1)
        kc2[b, :, p + 1 : p + 2] = k[b].transpose(0, 1)
        vc2[b, :, p + 1 : p + 2] = v[b].transpose(0, 1)
    ref = A.attn_with_kvcache_ref(q, kc2, vc2, [102, 302])
    assert (out.float() - ref).abs().max().item() < 2e-2


@pytest.mark.parametrize("backend", _backends())
def test_k_v_with_different_strides(backend):
    """k fresh (reference rope output), v a view into a fused qkv buffer."""
    B, S, L = 2, 1, 300
    torch.manual_seed(1)
    qkv = torch.randn(B, S, (NH + 2 * NKV) * HD, device=dev, dtype=dt)
    q, k, v = qkv.split([NH * HD, NKV * HD, NKV * HD], dim=-1)
    q, v = q.view(B, S, NH, HD), v.view(B, S, NKV, HD)
    k = k.reshape(B, S, NKV, HD).clone()
    kc = torch.randn(B, NKV, L, HD, device=dev, dtype=dt)
    vc = torch.randn(B, NKV, L, HD, device=dev, dtype=dt)
    seqlens = [7, 250]
    sl = torch.tensor(seqlens, device=dev, dtype=torch.int32)
    kc_ref, vc_ref = kc.clone(), vc.clone()
    for b in range(B):
        kc_ref[b, :, seqlens[b]] = k[b, 0]
        vc_ref[b, :, seqlens[b]] = v[b, 0]
    ref = A.attn_with_kvcache_ref(q, kc_ref, vc_ref, [s + S for s in seqlens])
    out = _fn(backend)(q, kc, vc, k, v, sl)
    assert torch.equal(kc, kc_ref) and torch.equal(vc, vc_ref)
    assert (out.float() - ref).abs().max().item() < 2e-2
