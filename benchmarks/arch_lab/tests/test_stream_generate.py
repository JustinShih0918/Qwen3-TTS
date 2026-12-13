# coding=utf-8
"""CPU logic test of StreamingRunner (no GPU): CUDA events/streams are mocked, the generator is a toy with the same
state layout as FastTalkerGenerator, and the reference is the repo's own FastTalkerGenerator.generate (duck-typed).
Checks: frame count and codes identical to the reference loop for sync='item' and sync='lag' (EOS found late),
streamed wav == one-shot streaming decode of the same codes, chunking (first packet, remainder padding).
"""
import contextlib
import time
import types

import pytest
import torch

from qwen_tts.core.models import fast_generate as FG
import stream_generate as SG
from stream_c2w import StreamingCode2Wav, stream_decode
from test_stream_c2w import make_decoder

EOS, H, Q, CB = 100, 8, 16, 64


class _Ev:
    def __init__(self, enable_timing=False):
        self.t = None

    def record(self, stream=None):
        self.t = time.perf_counter()

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return (other.t - self.t) * 1000


class _St:
    def wait_event(self, ev):
        pass

    def wait_stream(self, s):
        pass


@pytest.fixture
def fake_cuda(monkeypatch):
    s = _St()
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: s)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: s)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: s)
    monkeypatch.setattr(torch.cuda, "stream", lambda st: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)


class FakeStack:
    def forward(self, x, ks, vs, seqlens, pos):
        return x.cumsum(1) * 0.01


class FakeGen:
    """Toy generator: deterministic token stream from (seed, step); EOS at frame `eos_at` (or never)."""

    def __init__(self, eos_at):
        self.device, self.dtype = torch.device("cpu"), torch.float32
        self.G, self.H, self.V = Q, H, 128
        self.talker_stack = FakeStack()
        self.codec_head = torch.randn(self.V, H)
        self.eos_at = eos_at
        self._graph_state = None

    def _get_state(self, B, need_len, max_frames, trailing_len, cfg):
        self._seed = torch.zeros(1, dtype=torch.long)
        st = dict(B=B, max_len=need_len, max_frames=max_frames, trailing_len=trailing_len,
                  t_k=[torch.zeros(B, need_len, 1, 1)], t_v=[torch.zeros(B, need_len, 1, 1)],
                  seqlens=torch.zeros(B, dtype=torch.int32), step=torch.zeros(1, dtype=torch.long),
                  n_gen=torch.zeros(1, dtype=torch.long), tok=torch.zeros(B, dtype=torch.long),
                  past_hidden=torch.zeros(B, 1, H), trailing=torch.zeros(B, trailing_len, H),
                  codes=torch.zeros(B, max_frames + 8, Q, dtype=torch.long), hiddens=torch.zeros(B, max_frames + 8, H),
                  seen=torch.zeros(B, self.V, dtype=torch.bool), finished=torch.zeros(B, dtype=torch.bool),
                  suppress=torch.zeros(1, self.V, dtype=torch.bool), eos_onehot=torch.zeros(1, self.V, dtype=torch.bool),
                  eos_t=torch.zeros((), dtype=torch.long))
        return st

    def _talker_sample(self, logits, st, cfg):
        k = int(st["n_gen"])
        tok = torch.tensor([EOS if k == self.eos_at else (int(self._seed) * 7 + k * 13) % CB])
        tok = torch.where(st["finished"], st["eos_t"], tok)
        st["finished"] |= tok == st["eos_t"]
        st["n_gen"] += 1
        return tok

    def _step(self, st, cfg):
        self._seed += 1
        s = int(st["step"])
        codes = (st["tok"] * 3 + torch.arange(1, Q) + s) % CB
        st["codes"][:, s] = torch.cat([st["tok"], codes])
        st["hiddens"][:, s] = st["past_hidden"][:, 0]
        st["step"] += 1
        st["tok"].copy_(self._talker_sample(None, st, cfg))


def make_tts(eos_at, dec):
    m = types.SimpleNamespace(fast_generator=FakeGen(eos_at))
    m.speech_tokenizer = types.SimpleNamespace(model=types.SimpleNamespace(
        decoder=dec, config=types.SimpleNamespace(decoder_config=types.SimpleNamespace(codebook_size=CB))))
    return types.SimpleNamespace(model=m)


def call(gen_fn, max_new):
    torch.manual_seed(5)
    return gen_fn(inputs_embeds=torch.randn(1, 6, H), attention_mask=torch.ones(1, 6, dtype=torch.long),
                  trailing_text_hidden=torch.randn(1, 3, H), tts_pad_embed=torch.zeros(1, 1, H),
                  max_new_tokens=max_new, eos_token_id=EOS, suppress_tokens=[], cfg=FG.SamplingCfg())


@pytest.mark.parametrize("eos_at", [7, 13, 1, None])
@pytest.mark.parametrize("sync,lag", [("item", 1), ("lag", 1), ("lag", 3)])
@pytest.mark.parametrize("first,chunk", [(1, 4), (2, 3), (4, 4)])
@pytest.mark.parametrize("mode", ["ov", "ser", "fsp"])
def test_runner_matches_reference(fake_cuda, eos_at, sync, lag, first, chunk, mode):
    dec = make_decoder(window=6)  # fp64: see test_stream_c2w.py on fp32 round-off amplification
    tts = make_tts(eos_at if eos_at is not None else 10**9, dec)
    g = tts.model.fast_generator
    max_new = 20
    ref_codes, ref_h = call(lambda **k: FG.FastTalkerGenerator.generate(g, **k), max_new)
    r = SG.StreamingRunner(tts, first_chunk=first, chunk=chunk, lag=lag, overlap=mode != "ser", c2w_graph=False,
                           sync=sync, priority=mode == "fsp", first_serial=mode == "fsp").install()
    codes, hid = call(tts.model.fast_generator.generate, max_new)
    r.uninstall()
    assert torch.equal(codes, ref_codes), (codes.shape, ref_codes.shape)
    assert torch.equal(hid, ref_h)
    info = r.last
    n = codes.shape[1]
    assert info["frames"] == n
    if n == 0:
        return
    assert info["chunk_frames"][0] == first or (n < first and info["chunk_frames"][0] == min(n, chunk))
    # streamed audio == streaming decode of the final codes in one go
    sc = StreamingCode2Wav(dec, batch=1, max_chunk=16)
    with torch.inference_mode():
        ref_wav = stream_decode(sc, codes[0].t().unsqueeze(0), [16])
    assert info["wav"].shape == ref_wav.shape
    assert ((info["wav"] - ref_wav).norm() / ref_wav.norm()) < 1e-9
    if sync == "lag" and eos_at is not None:
        assert info["frames_computed"] <= n + lag + 1
