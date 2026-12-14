# coding=utf-8
"""arch_lab StreamingRunner on top of the prefill engine (generation loop only, CUDA events / streams mocked): the
runner must route its prefill through the engine and give the same codes as the plain reference."""
import contextlib
import time
import types

import pytest
import torch

import fast_prompt as FP
import prefill_graph as PG
import stream_generate as SG
from tiny import tiny_model, make_ids, install_flash_ref
from test_prefill_engine import kw, run, GREEDY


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
def env(monkeypatch):
    install_flash_ref(monkeypatch)
    monkeypatch.setattr(PG.PrefillEngine, "graph_factory", staticmethod(lambda fn, buf: types.SimpleNamespace(replay=fn)))
    s = _St()
    monkeypatch.setattr(torch.cuda, "Event", _Ev)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: s)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: s)
    monkeypatch.setattr(torch.cuda, "stream", lambda st: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: None)
    m = tiny_model(dtype=torch.float64)
    m.enable_fast_generate(use_cuda_graph=False, use_triton=False)
    dc = types.SimpleNamespace(codebook_size=64)           # the runner reads the codebook size even with decode=False
    m.speech_tokenizer = types.SimpleNamespace(model=types.SimpleNamespace(config=types.SimpleNamespace(decoder_config=dc)))
    return m, types.SimpleNamespace(model=m)


@pytest.mark.parametrize("sync", ["item", "lag"])
def test_runner_uses_engine(env, sync):
    m, tts = env
    reqs = [(7, "english", "ryan", True), (12, "english", "ryan", True), (5, "chinese", "vivian", False),
            (9, "chinese", "vivian", False)]
    ref = [run(m, kw(n, l, s, ns, **GREEDY), seed=i) for i, (n, l, s, ns) in enumerate(reqs)]
    FP.install(tts)
    gen = PG.install(tts, mode="graph", bucket=8, prefix=True)
    r = SG.StreamingRunner(tts, decode=False, sync=sync, lag=2).install()
    try:
        for i, (n, l, s, ns) in enumerate(reqs):
            c = run(m, kw(n, l, s, ns, **GREEDY), seed=i)
            assert torch.equal(c, ref[i]), (i, sync)
            assert "prefill_ms" in r.last
        assert gen.engine.stats["calls"] == len(reqs)
        assert gen.engine.stats["prefix_hits"] == 2
    finally:
        r.uninstall(); PG.uninstall(tts); FP.uninstall(tts)
    assert m.fast_generator is gen._g
