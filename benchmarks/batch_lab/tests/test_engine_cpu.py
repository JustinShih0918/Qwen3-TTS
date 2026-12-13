"""CPU test of the continuous-batching engine (no GPU; same random-weight real-shape model and reference kernels as
test_bserve_cpu.py).

Greedy decoding (do_sample = sub_do_sample = False), so every request's codes must be identical whether it is served alone
or together with others: this exercises per-slot step / n_gen / seqlen / seen / trailing index, bucket changes (1, 2, 4),
admission into freed slots, slot compaction (moving the last row and its KV prefix), and lagged collection (lag 0 / 2).
"""
import os
import sys
import types

import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from qwen_tts.core.models import fast_generate as FG  # noqa: E402
import bserve  # noqa: E402
import cpu_backend as CB  # noqa: E402
import engine as E  # noqa: E402
from test_bserve_cpu import build_talker, quantize  # noqa: E402


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(FG, "flash_attn_with_kvcache", CB.flash_ref)
    monkeypatch.setattr(FG.K, "sample_topk", CB.det_sample)
    CB.patch_bserve(bserve, monkeypatch)
    monkeypatch.setenv("BS_B1", "1")
    old = FG.F
    yield
    FG.F = old


def make_requests(n, seed=5):
    gen = torch.Generator().manual_seed(seed)
    reqs = []
    for i in range(n):
        L = 5 + (i * 3) % 7
        reqs.append(E.Request(rid=i, inputs_embeds=(torch.randn(1, L, 1024, generator=gen) * 0.5).bfloat16(),
                              trailing=(torch.randn(1, 2 + i % 3, 1024, generator=gen) * 0.5).bfloat16(), max_frames=3 + (i * 2) % 5))
    return reqs


def clone(reqs):
    return [E.Request(rid=r.rid, inputs_embeds=r.inputs_embeds, trailing=r.trailing, max_frames=r.max_frames, arrival=r.arrival) for r in reqs]


@pytest.mark.parametrize("lag", [0, 2])
def test_engine_greedy_matches_solo(setup, lag):
    g = FG.FastTalkerGenerator(build_talker(seed=11), use_cuda_graph=False, use_triton=False)
    ops, prefill = quantize(g)
    FG.F = CB.RefShim(ops, prefill)
    bserve.install(types.SimpleNamespace(model=types.SimpleNamespace(fast_generator=g)), bmax=4)
    cfg = FG.SamplingCfg(do_sample=False, sub_do_sample=False, min_new_tokens=2)
    pad = (torch.randn(1, 1, 1024, generator=torch.Generator().manual_seed(9)) * 0.5).bfloat16()
    mk = lambda: E.BatchEngine(g, pad, eos_token_id=2150, suppress_tokens=[2049], cfg=cfg, bmax=4, buckets=(1, 2, 4),
                               max_len=64, max_trailing=16, use_graph=False, lag=lag)
    reqs = make_requests(6)
    solo = {}
    for r in clone(reqs):
        mk().serve([r], realtime=False)
        solo[r.rid] = torch.stack(r.codes)
    eng = mk()
    batch = clone(reqs)
    eng.serve(batch, realtime=False)
    print(f"lag {lag}: stats {eng.stats}")
    for r in batch:
        got = torch.stack(r.codes)
        assert got.shape == solo[r.rid].shape, (r.rid, got.shape, solo[r.rid].shape)
        assert torch.equal(got, solo[r.rid]), r.rid
    assert eng.stats["moves"] >= 1 and len(eng.stats["by_bucket"]) >= 2
    assert eng.n == 0 and all(s is None for s in eng.slots)
