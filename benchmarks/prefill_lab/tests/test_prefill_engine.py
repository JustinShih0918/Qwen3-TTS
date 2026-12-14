# coding=utf-8
"""PrefillEngine on CPU: the repo's FastTalkerGenerator (eager, torch ops, flash-attn reference) on a random tiny model.
CUDA Graph capture is replaced by "replay = run the captured function again" (graph_factory), so these tests check the
logic (static buffers, padding rows, last-row gather, prefix K/V reuse, state reset, caching of the reset ops, graph keys),
not capture itself; capture is covered by test_prefill_gpu.py on the GPU.

Reference = the unmodified Qwen3TTSForConditionalGeneration.generate + FastTalkerGenerator.generate."""
import types

import pytest
import torch

import fast_prompt as FP
import prefill_graph as PG
from tiny import tiny_model, make_ids, install_flash_ref

GREEDY = dict(do_sample=False, subtalker_dosample=False)
SAMPLED = dict(do_sample=True, subtalker_dosample=True, top_k=20, subtalker_top_k=20)


@pytest.fixture
def env(monkeypatch):
    install_flash_ref(monkeypatch)
    monkeypatch.setattr(PG.PrefillEngine, "graph_factory", staticmethod(lambda fn, buf: types.SimpleNamespace(replay=fn)))
    m = tiny_model(dtype=torch.float64, layers=3)
    m.enable_fast_generate(use_cuda_graph=False, use_triton=False)
    return m, types.SimpleNamespace(model=m)


def kw(n, lang="english", spk="ryan", ns=True, frames=12, seed_ids=0, **extra):
    return dict(input_ids=[make_ids(n, seed=n * 7 + seed_ids)], instruct_ids=[None], languages=[lang], speakers=[spk],
                non_streaming_mode=ns, max_new_tokens=frames, repetition_penalty=1.05, **extra)


def run(m, args, seed=0):
    torch.manual_seed(seed)
    codes, _ = m.generate(**args)
    return codes[0]


REQS = [  # a request sequence that exercises cache hits / misses: (n_text, lang, spk, non_streaming)
    (7, "english", "ryan", True), (13, "english", "ryan", True), (7, "english", "ryan", True), (3, "chinese", "vivian", True),
    (20, "chinese", "vivian", True), (9, "english", "ryan", False), (14, "english", "ryan", False), (5, "auto", None, True),
    (13, "english", "ryan", True), (1, "english", "ryan", True),
]


def reference(m, mode_kw):
    out = []
    for i, (n, lang, spk, ns) in enumerate(REQS):
        out.append(run(m, kw(n, lang, spk, ns, **mode_kw), seed=i))
    return out


@pytest.mark.parametrize("mode,bucket,prefix,sampling", [
    ("eager", 0, False, "sampled"),      # builder + engine eager path: same RNG stream -> bit-identical sampled codes
    ("graph", 0, False, "greedy"),       # exact-length graphs
    ("graph", 16, False, "greedy"),      # bucketed graphs (padding rows)
    ("graph", 8, True, "greedy"),        # bucket + prefix K/V reuse
    ("graph", 0, True, "greedy"),
    ("eager", 0, True, "greedy"),        # eager prefix reuse
])
def test_codes_match_reference(env, mode, bucket, prefix, sampling):
    m, tts = env
    mk = SAMPLED if sampling == "sampled" else GREEDY
    ref = reference(m, mk)
    FP.install(tts)
    gen = PG.install(tts, mode=mode, bucket=bucket, prefix=prefix)
    try:
        for i, (n, lang, spk, ns) in enumerate(REQS):
            c = run(m, kw(n, lang, spk, ns, **mk), seed=i)
            assert torch.equal(c, ref[i]), (i, n, lang, spk, ns, c, ref[i])
        st = gen.engine.stats
        assert st["calls"] == len(REQS)
        if prefix:
            # hits: 2nd/3rd ryan-en-ns, 2nd vivian, 2nd ryan-en-streaming, ryan-en-ns after auto (miss), then hit
            assert st["prefix_hits"] == 5, st
        if mode == "graph":
            rows = set()
            for n, lang, spk, ns in REQS:
                pass
            assert st["eager_fallback"] == 0
            assert st["graphs"] == st["captures"] <= len(REQS)
    finally:
        PG.uninstall(tts); FP.uninstall(tts)


def test_kv_and_logits_close(env):
    """Bucket / prefix rows: K/V of every real position and the first Talker logits equal eager to fp64 round-off."""
    m, tts = env
    g = m.fast_generator
    log = {}
    orig = g._talker_sample

    def spy(logits, st, cfg):
        log.setdefault("l", []).append(logits.clone())
        return orig(logits, st, cfg)

    g._talker_sample = spy
    args = kw(11, **GREEDY, frames=2)
    run(m, args)
    st = g._graph_state
    L = int(st["seqlens"][0]) - 1      # one decode step appended a row
    ref_k = [k[0, :L].clone() for k in st["t_k"]]
    ref_l = log["l"][0]
    FP.install(tts)
    PG.install(tts, mode="graph", bucket=16, prefix=True)
    try:
        for rep in range(2):           # rep 1: prefix hit
            log.clear()
            run(m, args)
            st = g._graph_state
            for a, b in zip(ref_k, st["t_k"]):
                torch.testing.assert_close(b[0, :L], a, rtol=0, atol=1e-10)
            torch.testing.assert_close(log["l"][0], ref_l, rtol=0, atol=1e-10)
    finally:
        PG.uninstall(tts); FP.uninstall(tts)
        del g._talker_sample


def test_bucket_rows():
    assert [PG.bucket_rows(n, 16) for n in (1, 16, 17, 48, 255, 256, 257, 700)] == [16, 16, 32, 48, 256, 256, 512, 1024]
    assert PG.bucket_rows(37, 0) == 37


def test_graph_count_bucket(env):
    m, tts = env
    FP.install(tts)
    gen = PG.install(tts, mode="graph", bucket=16, prefix=False)
    try:
        for n in (3, 5, 8, 9, 12):          # L = 9 + n + 2 = 14..23 -> buckets 16, 32
            run(m, kw(n, **GREEDY, frames=3))
        assert gen.engine.stats["graphs"] == 2
    finally:
        PG.uninstall(tts); FP.uninstall(tts)


def test_invalidate_on_foreign_prefill(env):
    """A prefill that bypasses the engine (here: uninstall -> original generate) must not leave a stale prefix key."""
    m, tts = env
    ref = run(m, kw(6, "chinese", "vivian", **GREEDY))
    FP.install(tts); PG.install(tts, mode="graph", bucket=8, prefix=True)
    run(m, kw(9, **GREEDY))                                   # ryan prefix now cached
    PG.uninstall(tts); FP.uninstall(tts)
    run(m, kw(6, "chinese", "vivian", **GREEDY))              # original path overwrites positions 0..L-1
    FP.install(tts); gen = PG.install(tts, mode="graph", bucket=8, prefix=True)
    try:
        c = run(m, kw(6, "chinese", "vivian", **GREEDY))
        assert torch.equal(c, ref)
        assert gen.engine.stats["prefix_hits"] == 0
    finally:
        PG.uninstall(tts); FP.uninstall(tts)


def test_prefix_eager_equals_graph_and_layer0(env):
    """Mirror of test_prefill_gpu.test_prefix_logic_exact: eager prefix engine == exact-length graph with the same prefix,
    bit for bit; and vs a full prefill the layer-0 K/V (depends only on the input rows) is already round-off close."""
    m, tts = env
    g = m.fast_generator
    args = kw(11, **GREEDY, frames=2)
    run(m, args)
    L = int(g._graph_state["seqlens"][0]) - 1
    full = [(k[0, :L].clone(), v[0, :L].clone()) for k, v in zip(g._graph_state["t_k"], g._graph_state["t_v"])]
    res = {}
    for name, mode in (("e", "eager"), ("g", "graph")):
        FP.install(tts); PG.install(tts, mode=mode, bucket=0, prefix=True)
        try:
            for rep in range(2):
                c = run(m, args)
                st = g._graph_state
                res[(name, rep)] = (c, [(k[0, :L].clone(), v[0, :L].clone()) for k, v in zip(st["t_k"], st["t_v"])])
        finally:
            PG.uninstall(tts); FP.uninstall(tts)
    for rep in range(2):
        assert torch.equal(res[("e", rep)][0], res[("g", rep)][0])
        for (ka, va), (kb, vb) in zip(res[("e", rep)][1], res[("g", rep)][1]):
            assert torch.equal(ka, kb) and torch.equal(va, vb)
    for (k, v), (fk, fv) in zip(res[("g", 1)][1], full):
        torch.testing.assert_close(k, fk, rtol=0, atol=1e-10)
        torch.testing.assert_close(v, fv, rtol=0, atol=1e-10)
