"""GPU tests: FastVocoder / cconv vs the eager decoder modules (random weights, small and full-size configs)."""
import os
os.environ.setdefault("C2W_AUTOTUNE", "0")  # single kernel config: keeps compile time of the tests low
import copy

import pytest
import torch

from qwen_tts.core.tokenizer_12hz import modeling_qwen3_tts_tokenizer_v2 as M
from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2DecoderConfig

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _cfg(full=False, attn="eager"):
    c = Qwen3TTSTokenizerV2DecoderConfig()
    c.codebook_dim = 512
    c.upsample_rates, c.upsampling_ratios = list(c.upsample_rates), list(c.upsampling_ratios)
    if not full:
        c.latent_dim, c.decoder_dim, c.upsample_rates = 64, 96, [4, 3, 2]
        c.hidden_size, c.intermediate_size, c.num_hidden_layers, c.num_attention_heads = 64, 128, 2, 4
        c.num_key_value_heads, c.head_dim, c.codebook_size = 4, 16, 64
    c._attn_implementation = attn
    return c


def _dec(full=False, dtype=torch.float32, seed=0, attn="eager"):
    torch.manual_seed(seed)
    d = M.Qwen3TTSTokenizerV2Decoder(_cfg(full, attn)).cuda().eval()
    with torch.no_grad():  # non-trivial snake / layer-scale parameters
        for m in d.modules():
            if isinstance(m, M.SnakeBeta):
                m.alpha.uniform_(-0.5, 0.5)
                m.beta.uniform_(-0.5, 0.5)
            if isinstance(m, (torch.nn.Conv1d, torch.nn.ConvTranspose1d)) and m.bias is not None:
                m.bias.normal_(0, 0.02)
    return d.to(dtype)


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


@pytest.mark.parametrize("taps,dil,cin,n,t,xoff", [(7, 1, 96, 96, 300, 0), (7, 9, 64, 128, 257, 0),
                                                   (1, 1, 192, 192, 129, 0), (2, 1, 40, 72, 77, 0),
                                                   (7, 3, 96, 1, 333, 0), (7, 3, 32, 48, 100, 18)])
def test_cconv_vs_conv1d_fp32(taps, dil, cin, n, t, xoff):
    from fast_c2w import cconv
    torch.manual_seed(1)
    B = 2
    x = torch.randn(B, cin, t + xoff, device="cuda", dtype=torch.float64)
    w = torch.randn(n, cin, taps, device="cuda", dtype=torch.float64) / (cin * taps) ** 0.5
    b = torch.randn(n, device="cuda", dtype=torch.float64)
    pad = (taps - 1) * dil
    ref = torch.nn.functional.conv1d(torch.nn.functional.pad(x, (pad, 0)), w, b, dilation=dil)[..., xoff:]
    y = cconv(x.float().transpose(1, 2).contiguous(), w.float().permute(2, 1, 0).contiguous(), b.float(), dil=dil, x_off=xoff)
    assert _rel(y.transpose(1, 2), ref) < 1e-5


@pytest.mark.parametrize("full", [False, True])
def test_vocoder_fp32_matches_eager(full):
    """fp32 fused vs fp64 eager must be as close as fp32 eager (cuDNN, TF32 off) vs fp64 eager."""
    from fast_c2w import FastVocoder
    torch.backends.cudnn.allow_tf32 = False
    d = _dec(full, torch.float32)
    d64 = copy.deepcopy(d).double()
    fv = FastVocoder(d, dtype=torch.float32)
    T4 = 24 if full else 40
    h = torch.randn(2, d.config.latent_dim, T4, device="cuda")
    with torch.inference_mode():
        r32, r64 = h, h.double()
        for b, b64 in zip(d.decoder, d64.decoder):
            r32, r64 = b(r32), b64(r64)
        r32, r64 = r32.clamp(-1, 1), r64.clamp(-1, 1)
        y = fv(h)
    assert y.shape == r64.shape
    e_eager, e_fast = _rel(r32, r64), _rel(y, r64)
    print(f"fp32 rel err vs fp64: eager {e_eager:.2e} fast {e_fast:.2e}")
    assert e_fast < max(2 * e_eager, 1e-5)


def test_vocoder_bf16_no_worse_than_eager_bf16():
    """bf16 fused path vs fp32 eager must be at least as close as bf16 eager vs fp32 eager."""
    from fast_c2w import FastVocoder
    d32 = _dec(True, torch.float32)
    d16 = copy.deepcopy(d32).to(torch.bfloat16)
    fv = FastVocoder(d16)
    h = torch.randn(1, d32.config.latent_dim, 32, device="cuda")
    with torch.inference_mode():
        r32, r16 = h, h.bfloat16()
        for b32, b16 in zip(d32.decoder, d16.decoder):
            r32, r16 = b32(r32), b16(r16)
        y = fv(h.bfloat16())
    e_eager, e_fast = _rel(r16.clamp(-1, 1), r32.clamp(-1, 1)), _rel(y, r32.clamp(-1, 1))
    print(f"rel err vs fp32: eager bf16 {e_eager:.3e}  fast bf16 {e_fast:.3e}")
    assert e_fast <= e_eager * 1.05


@pytest.mark.parametrize("mode,B,T", [("eager", 2, 13), ("graph", 1, 13), ("graph", 1, 75), ("graph", 2, 9), ("graph", 1, 400)])
def test_install_full_decoder_matches(mode, B, T):
    from fast_c2w import install, uninstall
    d = _dec(False, torch.float32, attn="sdpa" if mode == "graph" else "eager")
    codes = torch.randint(0, d.config.codebook_size, (B, d.config.num_quantizers, T), device="cuda")
    with torch.inference_mode():
        ref = d(codes)
        install(d, mode=mode)
        y = d(codes)
        uninstall(d)
        ref2 = d(codes)
    assert torch.equal(ref, ref2)
    assert _rel(y, ref) < 1e-4
    if mode == "graph" and B == 1 and T <= 336:
        assert len(d._bucket_graphs.graphs) == 1  # the call went through a captured bucket graph


@pytest.mark.parametrize("B,chunks", [(1, [1]), (2, [3, 1, 4]), (1, [16])])
def test_fused_streaming_matches_full(B, chunks):
    from fast_c2w import FusedStreamingCode2Wav
    from stream_c2w import stream_decode
    d = _dec(False, torch.float32)
    codes = torch.randint(0, d.config.codebook_size, (B, d.config.num_quantizers, 21), device="cuda")
    with torch.inference_mode():
        ref = d(codes)
        sc = FusedStreamingCode2Wav(d, batch=B, max_chunk=16)
        y = stream_decode(sc, codes, chunks)
        sc.reset()
        y2 = stream_decode(sc, codes, chunks)
    assert y.shape == ref.shape
    assert _rel(y, ref) < 1e-4, _rel(y, ref)
    assert torch.equal(y, y2)


def test_fused_streaming_graph():
    from fast_c2w import FusedStreamingCode2Wav
    from stream_c2w import GraphedStep, stream_decode
    d = _dec(False, torch.float32)
    codes = torch.randint(0, d.config.codebook_size, (1, d.config.num_quantizers, 12), device="cuda")
    with torch.inference_mode():
        sc = FusedStreamingCode2Wav(d, batch=1, max_chunk=4)
        ref = stream_decode(sc, codes, [4])
        sc.reset()
        g = GraphedStep(sc, 4)
        outs = [g(codes[..., i:i + 4]).clone() for i in range(0, 12, 4)]
    assert torch.equal(torch.cat(outs, -1), ref)


def test_fused_streaming_compile_front_graph():
    """compile_front (torch.compile of quantizer / transformer / upsamplers) under a CUDA Graph == full forward."""
    from fast_c2w import FusedStreamingCode2Wav
    from stream_c2w import GraphedStep
    d = _dec(False, torch.float32)
    codes = torch.randint(0, d.config.codebook_size, (1, d.config.num_quantizers, 12), device="cuda")
    with torch.inference_mode():
        ref = d(codes)
        sc = FusedStreamingCode2Wav(d, batch=1, max_chunk=4, compile_front=True)
        g = GraphedStep(sc, 4)
        y = torch.cat([g(codes[..., i:i + 4]).clone() for i in range(0, 12, 4)], -1)
    assert _rel(y, ref) < 1e-4, _rel(y, ref)


@pytest.mark.parametrize("C,dil,xoff,raw,dtype", [(96, 1, 0, True, torch.float32), (96, 9, 18, False, torch.float32),
                                                  (192, 3, 6, True, torch.bfloat16), (192, 9, 0, False, torch.bfloat16),
                                                  (96, 3, 6, True, torch.bfloat16)])
def test_cunit_matches_two_kernels(C, dil, xoff, raw, dtype):
    """fused residual unit (cunit) == conv1 -> SnakeBeta2 -> conv2 + residual -> SnakeBeta_out with two cconv calls."""
    import fast_c2w as F
    torch.manual_seed(C + dil)
    B, T = 2, 300
    dev = "cuda"
    mk = lambda *s: (torch.randn(*s, device=dev) * 0.05).to(dtype)
    snake = lambda: ((torch.rand(C, device=dev) + 0.5).contiguous(), (torch.rand(C, device=dev) * 0.5).contiguous())
    u = dict(c1=dict(w=mk(7, C, C), b=torch.randn(C, device=dev) * 0.1, dil=dil),
             c2=dict(w=mk(1, C, C), b=torch.randn(C, device=dev) * 0.1, dil=1), s2=snake())
    nact = snake()
    x = mk(B, xoff + T, C)
    res = mk(B, T, C)
    hm = F.cconv(x, u["c1"]["w"], u["c1"]["b"], dil=dil, x_off=xoff, act=u["s2"], raw=False)
    ref = F.cconv(hm, u["c2"]["w"], u["c2"]["b"], res=res, act=nact, raw=raw)
    got = F.cunit(x, u, x_off=xoff, res=res, act=nact, raw=raw)
    ref, got = (ref if raw else (ref,)), (got if raw else (got,))
    for a, b in zip(ref, got):
        tol = 1e-5 if dtype == torch.float32 else 2e-2
        err = ((a.float() - b.float()).norm() / a.float().norm()).item()
        assert err < tol, err
