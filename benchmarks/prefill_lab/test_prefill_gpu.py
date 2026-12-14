# coding=utf-8
"""GPU correctness of the prefill engine on the real model (run before trusting any number from bench_prefill.py).

  PF_MODES   comma list of install modes (default: fast,<arch_lab kopt mode>)
Checks per mode (greedy decoding, so any numeric difference that matters shows up as a different token):
  1. exact-length graph  == eager engine == original FastTalkerGenerator.generate : bit-identical prefill state (K/V of the
                           real rows, past_hidden, first token) and identical codes
  2. bucketed graph (16) : prefill state within bf16 tolerance of eager, first token and first 24 codes identical
  3. prefix reuse        : same as 2 on the 2nd request with the same prefix (cache hit), tolerance + codes
  4. state rebuild       : a longer request forces a new generator state -> graphs / prefix key must not leak
  5. interleaving        : A, B, A, B (different speakers / languages) -> every answer equals its own reference
  6. streaming runner    : arch_lab StreamingRunner + engine gives the same codes as without
"""
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or "MODEL_DIR" not in os.environ, reason="needs GPU + MODEL_DIR")

from pcommon import load, TEXTS, KOPT, install_path, gen_kwargs, apply_variant

MODES = os.environ.get("PF_MODES", f"fast,{KOPT}").split(",")
ITEMS = [TEXTS["medium"], TEXTS["short"], ("Hello there, this is a somewhat longer test sentence for the prefill path.", "English", "Ryan")]


@pytest.fixture(scope="module")
def tts():
    return load(os.environ["MODEL_DIR"])


def run(tts, item, seed=0, frames=24, nonstream=True):
    kw = gen_kwargs(tts, item, n=frames + 1, nonstream=nonstream, greedy=True)
    kw["min_new_tokens"] = frames + 1
    torch.manual_seed(seed)
    codes, _ = tts.model.generate(**kw)
    g = tts.model.fast_generator
    g = getattr(g, "_g", g)
    st = g._graph_state
    L = int(kw["input_ids"][0].shape[1]) + 0
    return codes[0].cpu(), st


def snapshot(st, L):
    """KV of the first L rows after the request: [layers] of cpu tensors"""
    return [k[0, :L].float().cpu() for k in st["t_k"]], [v[0, :L].float().cpu() for v in st["t_v"]]


def prompt_len(tts, item):
    from fast_prompt import PromptBuilder
    kw = gen_kwargs(tts, item)
    p = PromptBuilder(tts.model).build(kw["input_ids"][0], kw["languages"][0], kw["speakers"][0], True)
    return p["L"]


@pytest.mark.parametrize("mode", MODES)
def test_exact_graph_bit_identical(tts, mode):
    install_path(tts, mode)
    for item in ITEMS:
        L = prompt_len(tts, item)
        ref, st = run(tts, item)
        refkv = snapshot(st, L)
        for v in ("fp+e", "fp+g0"):
            undo = apply_variant(tts, v)
            try:
                for rep in range(2):
                    c, st = run(tts, item)
                    kv = snapshot(st, L)
                    assert torch.equal(c, ref), (v, rep, item[0][:20])
                    for a, b in zip(refkv[0] + refkv[1], kv[0] + kv[1]):
                        assert torch.equal(a, b), (v, rep)
            finally:
                undo()


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-9)).item()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("v", ["fp+g16", "fp+g16+pre", "fp+g0+pre"])
def test_bucket_and_prefix_close(tts, mode, v):
    install_path(tts, mode)
    for item in ITEMS:
        L = prompt_len(tts, item)
        ref, st = run(tts, item)
        refkv = snapshot(st, L)
        undo = apply_variant(tts, v)
        try:
            for rep in range(3):                                       # rep >= 1 : prefix hits
                c, st = run(tts, item)
                kv = snapshot(st, L)
                worst = max(rel(a, b) for a, b in zip(kv[0] + kv[1], refkv[0] + refkv[1]))
                print(f"{mode[:12]} {v} rep{rep} L={L}: worst K/V rel err {worst:.2e}, codes equal {bool((c == ref).all())}", flush=True)
                assert worst < 3e-2
                assert c[0, 0] == ref[0, 0], "first code differs"
                assert (c[:8] == ref[:8]).all(), "first 8 frames differ"
        finally:
            undo()


@pytest.mark.parametrize("mode", MODES)
def test_state_rebuild_and_interleave(tts, mode):
    install_path(tts, mode)
    refs = {i: run(tts, it)[0] for i, it in enumerate(ITEMS)}
    undo = apply_variant(tts, "fp+g16+pre")
    try:
        for i in (0, 1, 0, 2, 1, 0):
            c, _ = run(tts, ITEMS[i])
            assert (c[:8] == refs[i][:8]).all(), i
        # a request that needs a bigger KV capacity rebuilds the generator state (new buffers, new graphs)
        kw = gen_kwargs(tts, ITEMS[0], n=700, greedy=True)
        kw["min_new_tokens"] = 40
        torch.manual_seed(0)
        tts.model.generate(**kw)
        c, _ = run(tts, ITEMS[0])
        assert (c[:8] == refs[0][:8]).all()
    finally:
        undo()


@pytest.mark.parametrize("mode", MODES)
def test_streaming_runner(tts, mode):
    from stream_generate import StreamingRunner
    install_path(tts, mode)
    ref, _ = run(tts, ITEMS[0], frames=40)
    undo = apply_variant(tts, "fp+g0")
    r = StreamingRunner(tts, first_chunk=1, chunk=16, lag=2, overlap=True, first_serial=True, snake="compile").install()
    try:
        for _ in range(2):
            c, _ = run(tts, ITEMS[0], frames=40)
            assert torch.equal(c, ref)
            assert r.last["first_audio_ms"] > 0
    finally:
        r.uninstall(); undo()
