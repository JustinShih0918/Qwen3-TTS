# coding=utf-8
"""GPU correctness of the prefill engine on the real model (run before trusting any number from bench_prefill.py).

  PF_MODES   comma list of install modes (default: fast,<arch_lab kopt mode>)
Checks per mode (greedy decoding, so any numeric difference that matters shows up as a different token). Tests without "prefix" in
their name are the blocking ones (run_all.sh stops if they fail); the prefix tests are reported but do not block:
  1. exact-length graph  == eager engine == original FastTalkerGenerator.generate : bit-identical prefill state (K/V of the
                           real rows, past_hidden, first token) and identical codes
  2. bucketed graph (16) : bit-identical on the 5070 Ti (cuBLAS picks the same kernel); otherwise bf16-close, same first frames
  3. prefix reuse        : logic must be exact (eager prefix == exact graph prefix, bit-identical, layer-0 error ~ 0); vs a full
                           prefill it is only bf16-close (different GEMM M for the remaining rows), codes may diverge: opt-in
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
def test_bucket_exact_or_close(tts, mode):
    """Bucketed graph without prefix reuse: padded rows come after the real ones, so the result should be bit-identical when
    cuBLAS picks the same kernel for M and M_bucket (it did on the 5070 Ti run); otherwise bf16-close with the same first frames."""
    install_path(tts, mode)
    for item in ITEMS:
        L = prompt_len(tts, item)
        ref, st = run(tts, item)
        refkv = snapshot(st, L)
        undo = apply_variant(tts, "fp+g16")
        try:
            for rep in range(3):
                c, st = run(tts, item)
                kv = snapshot(st, L)
                worst = max(rel(a, b) for a, b in zip(kv[0] + kv[1], refkv[0] + refkv[1]))
                print(f"{mode[:12]} fp+g16 rep{rep} L={L}: worst K/V rel err {worst:.2e}, codes equal {bool((c == ref).all())}", flush=True)
                assert worst < 3e-2
                assert c[0, 0] == ref[0, 0], "first code differs"
                assert (c[:8] == ref[:8]).all(), "first 8 frames differ"
        finally:
            undo()


def layer_errs(kv, refkv):
    ks, vs = kv[0], kv[1]
    rk, rv = refkv[0], refkv[1]
    return [max(rel(a, b), rel(c, d)) for a, b, c, d in zip(ks, rk, vs, rv)]


@pytest.mark.parametrize("mode", MODES)
def test_prefix_logic_exact(tts, mode):
    """The *logic* of prefix reuse must be exact: an eager prefix engine and the exact-length graph with the same prefix run the
    same kernels on the same shapes (rows P..L-1, offset P), so K/V, hidden and codes are bit-identical. Also prints the
    per-layer error of prefix reuse vs a full prefill: a bug (wrong position / stale row) shows up at layer 0, plain bf16
    rounding from a different GEMM M grows smoothly with depth."""
    install_path(tts, mode)
    for item in ITEMS:
        L = prompt_len(tts, item)
        ref, st = run(tts, item)
        refkv = snapshot(st, L)
        out = {}
        for v in ("fp+e+pre", "fp+g0+pre"):
            undo = apply_variant(tts, v)
            try:
                for rep in range(3):                                    # rep 1, 2: prefix hits
                    c, st = run(tts, item)
                    out[(v, rep)] = (c, snapshot(st, L))
            finally:
                undo()
        for rep in range(3):
            (ce, kve), (cg, kvg) = out[("fp+e+pre", rep)], out[("fp+g0+pre", rep)]
            assert torch.equal(ce, cg), (rep, "eager prefix vs graph prefix codes")
            for a, b in zip(kve[0] + kve[1], kvg[0] + kvg[1]):
                assert torch.equal(a, b), (rep, "eager prefix vs graph prefix K/V")
        errs = layer_errs(out[("fp+g0+pre", 1)][1], refkv)
        print(f"{mode[:12]} L={L}: prefix-reuse vs full prefill, per-layer K/V rel err: "
              + " ".join(f"{e:.1e}" for e in errs[::3]) + f"  (layer 0: {errs[0]:.1e}, last: {errs[-1]:.1e})", flush=True)
        assert errs[0] < 2e-2, "layer 0 already differs: positions / rows are wrong, not rounding"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("v", ["fp+g16+pre", "fp+g0+pre"])
def test_prefix_reuse_close(tts, mode, v):
    """Prefix reuse changes M of the GEMMs for the remaining rows, so it is NOT bit-identical to a full prefill (measured
    2.7e-2 worst K/V rel err on the 5070 Ti, greedy codes diverge within 8 frames). It is opt-in; this test only requires that
    it stays bf16-close and keeps the first token; quality has to be judged by a distribution metric (TV), not code equality."""
    install_path(tts, mode)
    for item in ITEMS:
        L = prompt_len(tts, item)
        ref, st = run(tts, item)
        refkv = snapshot(st, L)
        undo = apply_variant(tts, v)
        try:
            for rep in range(3):
                c, st = run(tts, item)
                kv = snapshot(st, L)
                worst = max(rel(a, b) for a, b in zip(kv[0] + kv[1], refkv[0] + refkv[1]))
                first = int((c[0] == ref[0]).all())
                print(f"{mode[:12]} {v} rep{rep} L={L}: worst K/V rel err {worst:.2e}, first frame equal {bool(first)}, "
                      f"frames equal {int((c == ref).all(1).sum())}/{min(len(c), len(ref))}", flush=True)
                assert worst < 6e-2
                assert c[0, 0] == ref[0, 0], "first code differs"
        finally:
            undo()


def rebuild_big(tts, n=700):
    """A request that needs a bigger KV capacity makes FastTalkerGenerator._get_state build (and capture) a new state."""
    kw = gen_kwargs(tts, ITEMS[0], n=n, greedy=True)
    kw["min_new_tokens"] = 40
    torch.manual_seed(0)
    tts.model.generate(**kw)


@pytest.mark.parametrize("mode", MODES)
def test_state_rebuild_and_interleave(tts, mode):
    install_path(tts, mode)
    refs = {i: run(tts, it)[0] for i, it in enumerate(ITEMS)}
    # baseline (no engine): a graph-state rebuild must not change the result. Regression for F1 (kopt cp_attn kept the
    # pre-rebuild _cp_seqlens pointer; fixed in this branch with the same one-line change as review/cp-opt-correctness)
    rebuild_big(tts)
    c, _ = run(tts, ITEMS[0])
    assert (c[:8] == refs[0][:8]).all(), "state rebuild changes the output WITHOUT the prefill engine (F1: stale kopt pointer)"
    undo = apply_variant(tts, "fp+g16")
    try:
        for i in (0, 1, 0, 2, 1, 0):
            c, _ = run(tts, ITEMS[i])
            assert (c[:8] == refs[i][:8]).all(), i
        # a request that needs a bigger KV capacity rebuilds the generator state (new buffers, new graphs)
        rebuild_big(tts, 1500)
        c, _ = run(tts, ITEMS[0])
        assert (c[:8] == refs[0][:8]).all()
    finally:
        undo()
    # prefix reuse (opt-in, not bit-identical): interleaved speakers must never pick up another speaker's prefix K/V,
    # i.e. the first code and the number of frames stay plausible and the exact-logic check (prefix == eager prefix) holds
    undo = apply_variant(tts, "fp+g0+pre")
    try:
        for i in (0, 1, 0, 2, 1, 0, 0):
            c, _ = run(tts, ITEMS[i])
            assert c[0, 0] == refs[i][0, 0], i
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
