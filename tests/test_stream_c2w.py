# coding=utf-8
"""CPU equivalence tests: streaming Code2Wav == one full-length decoder forward (random weights).

Run:  PYTHONPATH=<repo>:<repo>/benchmarks/arch_lab python -m pytest -q benchmarks/arch_lab/tests/test_stream_c2w.py
      FULLSIZE=1 ... also runs the full-size (default config) decoder.

Numerics: everything runs in float64 except RoPE and the attention softmax, which the HF module (the reference) always
computes in fp32; PyTorch's CPU cos/sin are vectorised, so the same position can differ by 1 fp32 ulp depending
on the call length. That gives ~1e-8 relative differences in the transformer output, which the random
(chaotic: random SnakeBeta alpha) conv stack then amplifies. Hence three checks:
  * front (quantizer + pre_conv + transformer): rel < 1e-6 (fp32-ulp RoPE);
  * back (conv stack) fed with the same latent:   rel < 1e-9 (pure fp64, isolates the conv-state logic);
  * end to end:                                    rel < 1e-2 (sanity only).
"""
import os

import pytest
import torch

from qwen_tts.core.tokenizer_12hz.configuration_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2DecoderConfig
from qwen_tts.core.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import Qwen3TTSTokenizerV2Decoder
from qwen_tts.core.models.stream_c2w import StreamingCode2Wav, stream_decode


def make_decoder(small=True, window=8, seed=0):
    torch.manual_seed(seed)
    if small:
        cfg = Qwen3TTSTokenizerV2DecoderConfig(
            codebook_size=64, hidden_size=64, latent_dim=96, num_attention_heads=4, num_key_value_heads=4,
            sliding_window=window, intermediate_size=128, num_hidden_layers=3, num_quantizers=16,
            upsample_rates=(4, 3, 2, 2), upsampling_ratios=(2, 2), decoder_dim=128,
        )
        cfg.codebook_dim = 32
    else:  # full-size defaults from the configuration file; codebook_dim is only set by the checkpoint
        cfg = Qwen3TTSTokenizerV2DecoderConfig()
        cfg.codebook_dim = 512
    cfg._attn_implementation = "eager"
    dec = Qwen3TTSTokenizerV2Decoder(cfg).eval().double()
    with torch.no_grad():
        for mod in dec.modules():  # unit-gain init so the waveform is O(0.1) rather than ~1e-7
            if isinstance(mod, (torch.nn.Conv1d, torch.nn.ConvTranspose1d, torch.nn.Linear)):
                w = mod.weight
                fan_in = w.shape[1] * (w.shape[2] if w.dim() == 3 else 1)
                if isinstance(mod, torch.nn.ConvTranspose1d):
                    fan_in = w.shape[0] * w.shape[2] / mod.stride[0]
                if isinstance(mod, torch.nn.Conv1d) and mod.groups > 1:
                    fan_in = w.shape[2]
                w.normal_(0, 1.0 / fan_in ** 0.5)
        for n, p in dec.named_parameters():
            if "cluster_usage" in n:
                p.uniform_(0.5, 2.0)
            elif "embedding_sum" in n or "alpha" in n or "beta" in n:
                p.normal_(0, 0.5)
            elif "layer_scale" in n or n.endswith("gamma"):
                p.normal_(0.2, 0.05)
        # keep the waveform inside the final clamp(-1, 1) so saturation does not hide differences
        for _ in range(20):
            probe = dec(torch.randint(0, cfg.codebook_size, (1, 16, 12)))
            if probe.abs().max() < 0.9:
                break
            dec.decoder[-1].conv.weight.mul_(0.3)
            dec.decoder[-1].conv.bias.mul_(0.3)
    return dec


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def ref_front(dec, codes):
    with torch.no_grad():
        h = dec.quantizer.decode(codes)
        h = dec.pre_conv(h).transpose(1, 2)
        return dec.pre_transformer(inputs_embeds=h).last_hidden_state.permute(0, 2, 1)


def ref_back(dec, h):
    with torch.no_grad():
        for blocks in dec.upsample:
            for b in blocks:
                h = b(h)
        for b in dec.decoder:
            h = b(h)
        return h.clamp(min=-1, max=1)


def run_chunks(fn, x, chunks):
    out, t, i = [], 0, 0
    while t < x.shape[-1]:
        n = min(chunks[i % len(chunks)], x.shape[-1] - t)
        out.append(fn(x[..., t : t + n], n))
        t, i = t + n, i + 1
    return torch.cat(out, dim=-1)


CHUNKS = [[1], [2], [3, 1, 4], [7], [5, 2, 9, 1]]


@pytest.mark.parametrize("chunks", CHUNKS)
def test_front_streaming(chunks):
    dec = make_decoder(window=8)
    codes = torch.randint(0, 64, (2, 16, 29))  # > 3 windows: the KV window slides
    ref = ref_front(dec, codes)
    sc = StreamingCode2Wav(dec, batch=2, max_chunk=16)

    def f(c, n):
        with torch.inference_mode():
            h = sc.front(c)
            sc.pos.add_(n)
            return h

    assert rel(run_chunks(f, codes, chunks), ref) < 1e-6


@pytest.mark.parametrize("chunks", CHUNKS)
def test_back_streaming(chunks):
    dec = make_decoder(window=8)
    h = torch.randn(2, dec.config.latent_dim, 23, dtype=torch.float64)
    ref = ref_back(dec, h)
    assert 0.01 < ref.abs().max() < 1.0
    sc = StreamingCode2Wav(dec, batch=2, max_chunk=16)

    def f(x, n):
        with torch.inference_mode():
            return sc.back(x)

    out = run_chunks(f, h, chunks)
    assert out.shape == ref.shape
    assert rel(out, ref) < 1e-9


@pytest.mark.parametrize("chunks", CHUNKS)
def test_end_to_end(chunks):
    dec = make_decoder(window=8)
    codes = torch.randint(0, 64, (2, 16, 29))
    with torch.no_grad():
        ref = dec(codes)
    sc = StreamingCode2Wav(dec, batch=2, max_chunk=16)
    out = stream_decode(sc, codes, chunks)
    assert out.shape == ref.shape
    assert rel(out, ref) < 1e-2


def test_reset_and_reuse():
    dec = make_decoder(window=5, seed=1)
    h = torch.randn(1, dec.config.latent_dim, 13, dtype=torch.float64)
    ref = ref_back(dec, h)
    sc = StreamingCode2Wav(dec, batch=1, max_chunk=8)
    stream_decode(sc, torch.randint(0, 64, (1, 16, 9)), [3])  # pollute every state buffer
    sc.reset()
    with torch.inference_mode():
        out = run_chunks(lambda x, n: sc.back(x), h, [4])
    assert rel(out, ref) < 1e-9
    assert int(sc.pos) == 0


def test_official_chunked_decode_is_not_exact():
    """The repo's chunked_decode (left context instead of state) differs from a full forward once the stream is
    longer than chunk_size; the stateful runner does not."""
    dec = make_decoder(window=40, seed=2)
    codes = torch.randint(0, 64, (1, 16, 60))
    with torch.no_grad():
        h = ref_front(dec, codes)
        full_back = ref_back(dec, h)
        chunked = dec.chunked_decode(codes, chunk_size=20, left_context_size=5)
        ref = dec(codes)
    sc = StreamingCode2Wav(dec, batch=1, max_chunk=20)
    with torch.inference_mode():
        out = run_chunks(lambda x, n: sc.back(x), h, [20])
    assert rel(out, full_back) < 1e-9
    print("chunked_decode rel err vs full forward:", rel(chunked, ref))
    assert rel(chunked, ref) > 1e-2


@pytest.mark.skipif(not os.environ.get("FULLSIZE"), reason="set FULLSIZE=1 (slow on CPU)")
def test_fullsize():
    dec = make_decoder(small=False, window=72)
    codes = torch.randint(0, 2048, (1, 16, 6))
    ref_h = ref_front(dec, codes)
    sc = StreamingCode2Wav(dec, batch=1, max_chunk=4)

    def f(c, n):
        with torch.inference_mode():
            h = sc.front(c)
            sc.pos.add_(n)
            return h

    assert rel(run_chunks(f, codes, [1, 2, 3]), ref_h) < 1e-6
    h = torch.randn(1, dec.config.latent_dim, 5, dtype=torch.float64)
    ref = ref_back(dec, h)
    sc.reset()
    with torch.inference_mode():
        out = run_chunks(lambda x, n: sc.back(x), h, [1, 3])
    assert rel(out, ref) < 1e-9


def test_chunk_schedule_invariance():
    """Same codes, different chunk schedules -> same samples (fixed RoPE table; fp64 softmax in fp64 mode)."""
    dec = make_decoder(window=6, seed=3)
    codes = torch.randint(0, 64, (1, 16, 23))
    outs = []
    for chunks in ([23], [1], [4], [2, 7, 1]):
        sc = StreamingCode2Wav(dec, batch=1, max_chunk=23)
        outs.append(stream_decode(sc, codes, chunks))
    for o in outs[1:]:
        assert rel(o, outs[0]) < 1e-10  # fp64 round-off only
