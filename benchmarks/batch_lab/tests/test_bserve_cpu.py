"""End-to-end CPU wiring test of the batched decode path (no GPU).

A FastTalkerGenerator is built around a random-weight Talker / Code Predictor with the real 0.6B shapes (hidden 1024,
16 q / 8 kv heads, head_dim 128, MLP 3072, CP 5 layers, 15 CP heads; the Talker has 2 layers instead of 28 to keep the
CPU time low). Weights are quantized like the recommended config (CP stack W4 g64, CP heads / Talker / codec head W8).

Reference = the repo's own FastTalkerGenerator decode loop (eager, torch ops, flash-attn replaced by a torch reference) with a
row-wise quantized F.linear shim, i.e. what B independent quantized single-stream runs compute.
Test    = the same generator after ``bserve.install``: every CUDA launch of the batched path (BatchCP / BatchTalker / BShim)
is executed by the Python reference kernels in cpu_backend.py through the real bound arguments (pointer -> tensor).

Checks
  * teacher-forced logits (Talker + all 15 CP steps, every frame, every row) agree with the reference (cosine, max diff),
    with rows of different prompt lengths (per-row Talker seqlen / KV offsets) for B = 1, 3, 8;
  * free-running generation with the device sampler path (kb_sample stand-in with Triton addressing) gives the same codes;
  * the expected kernels were launched (no silent fallback to the torch path).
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

NS = types.SimpleNamespace
EOS = 2150


def _lin(i, o, gen, scale=None):
    m = torch.nn.Linear(i, o, bias=False)
    m.weight.data = (torch.randn(o, i, generator=gen) * (scale or i ** -0.5)).to(torch.bfloat16)
    return m


def _norm(n, gen):
    return NS(weight=(1.0 + 0.1 * torch.randn(n, generator=gen)).to(torch.bfloat16))


def _layer(gen):
    return NS(self_attn=NS(q_proj=_lin(1024, 2048, gen), k_proj=_lin(1024, 1024, gen), v_proj=_lin(1024, 1024, gen),
                           o_proj=_lin(2048, 1024, gen), q_norm=_norm(128, gen), k_norm=_norm(128, gen)),
              mlp=NS(gate_proj=_lin(1024, 3072, gen), up_proj=_lin(1024, 3072, gen), down_proj=_lin(3072, 1024, gen)),
              input_layernorm=_norm(1024, gen), post_attention_layernorm=_norm(1024, gen))


def _emb(n, gen):
    e = torch.nn.Embedding(n, 1024)
    e.weight.data = (torch.randn(n, 1024, generator=gen) * 0.5).to(torch.bfloat16)
    return e


def build_talker(seed=0, talker_layers=2):
    gen = torch.Generator().manual_seed(seed)
    inv = 1.0 / (10000 ** (torch.arange(0, 128, 2).float() / 128))
    ccfg = NS(num_attention_heads=16, num_key_value_heads=8, head_dim=128, rms_norm_eps=1e-6)
    tcfg = NS(num_code_groups=16, hidden_size=1024, vocab_size=3072, code_predictor_config=ccfg, rms_norm_eps=1e-6,
              max_position_embeddings=4096, num_attention_heads=16, num_key_value_heads=8, head_dim=128)
    cp = NS(model=NS(layers=[_layer(gen) for _ in range(5)], norm=_norm(1024, gen), rotary_emb=NS(inv_freq=inv),
                     codec_embedding=[_emb(2048, gen) for _ in range(15)]),
            lm_head=[_lin(1024, 2048, gen) for _ in range(15)], small_to_mtp_projection=torch.nn.Identity())
    talker = NS(config=tcfg, code_predictor=cp,
                model=NS(layers=[_layer(gen) for _ in range(talker_layers)], norm=_norm(1024, gen), rotary_emb=NS(inv_freq=inv),
                         codec_embedding=_emb(3072, gen)),
                codec_head=_lin(1024, 3072, gen))
    return talker


def quantize(g):
    ops, prefill = {}, set()
    for L in g.cp_stack.layers:
        for w in (L.w_qkv, L.w_o, L.w_gu, L.w_down):
            ops[id(w)] = CB.FakeGemv(w, 4); prefill.add(id(w))
    for L in g.talker_stack.layers:
        for w in (L.w_qkv, L.w_o, L.w_gu, L.w_down):
            ops[id(w)] = CB.FakeGemv(w, 8)
    for h in g.cp_heads:
        ops[id(h)] = CB.FakeGemv(h, 8)
    ops[id(g.codec_head)] = CB.FakeGemv(g.codec_head, 8)
    return ops, prefill


def inputs(B, frames, seed=1):
    gen = torch.Generator().manual_seed(seed)
    L = 9
    lengths = [L - (b % 4) for b in range(B)]                 # different prompt lengths -> per-row seqlens differ
    emb = (torch.randn(B, L, 1024, generator=gen) * 0.5).to(torch.bfloat16)
    mask = torch.zeros(B, L, dtype=torch.long)
    for b, n in enumerate(lengths):
        mask[b, L - n:] = 1
    trailing = (torch.randn(B, 3, 1024, generator=gen) * 0.5).to(torch.bfloat16)
    pad = (torch.randn(1, 1, 1024, generator=gen) * 0.5).to(torch.bfloat16)
    return dict(inputs_embeds=emb, attention_mask=mask, trailing_text_hidden=trailing, tts_pad_embed=pad,
                max_new_tokens=frames + 1, eos_token_id=EOS, suppress_tokens=[2049, 2050], cfg=FG.SamplingCfg(min_new_tokens=frames + 2))


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(FG, "flash_attn_with_kvcache", CB.flash_ref)
    monkeypatch.setattr(FG.K, "sample_topk", CB.det_sample)
    CB.patch_bserve(bserve, monkeypatch)
    old_f = FG.F
    yield
    FG.F = old_f


def _run(g, kw, force=None):
    if force is not None:
        g.debug_force, g.debug_log, g._dbg_tok, g._dbg_frame = force, dict(talker=[], cp=[]), 0, 0
    try:
        codes, hid = g.generate(**kw)
        return codes, hid, g.debug_log
    finally:
        g.debug_force = None


def _cos(a, b):
    return torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


@pytest.mark.parametrize("B", [1, 3, 8])
def test_teacher_forced_logits(setup, B, monkeypatch):
    monkeypatch.setenv("BS_B1", "1")
    talker = build_talker()
    g = FG.FastTalkerGenerator(talker, use_cuda_graph=False, use_triton=False)
    ops, prefill = quantize(g)
    FG.F = CB.RefShim(ops, prefill)
    frames = 3
    kw = inputs(B, frames)
    gen = torch.Generator().manual_seed(2)
    force = dict(tok=torch.randint(0, 2048, (B, frames + 1), generator=gen), cp=torch.randint(0, 2048, (B, frames, 15), generator=gen))
    c_ref, h_ref, log_ref = _run(g, kw, force)
    CB.CALLS.clear()
    bserve.install(types.SimpleNamespace(model=types.SimpleNamespace(fast_generator=g)), bmax=8)
    c_b, h_b, log_b = _run(g, kw, force)
    assert torch.equal(c_ref, c_b)                            # forced codes
    assert len(log_ref["cp"]) == len(log_b["cp"]) == frames * 15
    assert len(log_ref["talker"]) == len(log_b["talker"]) == frames + 1
    cps = [_cos(a, b) for a, b in zip(log_ref["cp"], log_b["cp"])]
    tks = [_cos(a[torch.isfinite(a)], b[torch.isfinite(b)]) for a, b in zip(log_ref["talker"], log_b["talker"])]
    hc = _cos(h_ref, h_b)
    print(f"B={B} CP logits min cos {min(cps):.6f}  Talker logits min cos {min(tks):.6f}  hidden cos {hc:.6f}  calls {dict(CB.CALLS)}")
    assert min(cps) > 0.999 and min(tks) > 0.999 and hc > 0.999
    # per-row: every row must match its own reference row (catches row mix-ups that a global cosine could hide)
    for a, b in zip(log_ref["cp"], log_b["cp"]):
        for r in range(B):
            assert _cos(a[r], b[r]) > 0.999
    assert CB.CALLS.get("cpb_attn_pre") == frames * 5 and CB.CALLS.get("cpb_attn") == frames * 14 * 5
    assert CB.CALLS.get("talkb_attn") == frames * 2 and CB.CALLS.get("k_add_rmsnorm") == frames


def test_free_running_sampler_path(setup, monkeypatch):
    """Device sampler (kb_sample, Triton offsets) + fused embedding gather vs the reference torch path.

    The reference kernels sum in a different order than the torch path, so the logits differ by ~1 bf16 ulp and a near-tie
    can flip one sampled code, after which that row diverges autoregressively (rows 2 and 3 of this setup, margins 0.03 and
    0.017 against logit differences 0.04 and 0.06). So instead of demanding identical codes we record every sampling event
    of both runs and require: the same call_id sequence, and for every row the FIRST differing sample is a near-tie, i.e. its
    top-1/top-2 score margin is within the logit difference of the two runs at that event, and that difference is still
    only a few bf16 ulps. A wiring error (wrong row, stride,
    step, Philox offset or embedding) produces a clear (large-margin) mismatch and fails."""
    rec = []

    def recorder(logits, temperature, top_k, seed, call_id):
        x = logits.float() / (temperature or 1.0)
        B_, V = x.shape
        kth = torch.topk(x, top_k, -1).values[:, -1:]
        noise = CB.det_noise(int(seed.view(-1)[0]), call_id, B_, V)
        sc = torch.where(x >= kth, x.double() + noise, torch.tensor(-float("inf"), dtype=torch.float64))
        top2 = sc.topk(2, -1).values
        c = sc.argmax(-1)
        rec[-1].append((call_id, c.clone(), (top2[:, 0] - top2[:, 1]).float(), x.clone()))
        return c

    monkeypatch.setattr(CB, "det_sample", recorder)          # used by the CPU kb_sample kernel
    monkeypatch.setattr(FG.K, "sample_topk", recorder)       # used by the reference path
    B, frames = 4, 4
    talker = build_talker(seed=3)
    g = FG.FastTalkerGenerator(talker, use_cuda_graph=False, use_triton=False)
    g.use_triton = True                                       # sampler only (stacks were built without Triton)
    ops, prefill = quantize(g)
    FG.F = CB.RefShim(ops, prefill)
    kw = inputs(B, frames, seed=4)
    rec.append([])
    torch.manual_seed(0)
    c_ref, h_ref, _ = _run(g, kw)
    bserve.install(types.SimpleNamespace(model=types.SimpleNamespace(fast_generator=g)), bmax=8)
    CB.CALLS.clear()
    rec.append([])
    torch.manual_seed(0)
    c_b, h_b, _ = _run(g, kw)
    assert CB.CALLS.get("kb_sample") == frames * 15
    ref, bat = rec
    assert [e[0] for e in ref] == [e[0] for e in bat]       # same sampling sequence (15 CP steps + Talker per frame)
    same_rows = 0
    for r in range(B):
        first = next((i for i, (a, b) in enumerate(zip(ref, bat)) if a[1][r] != b[1][r]), None)
        if first is None:
            same_rows += 1
            continue
        a, b = ref[first], bat[first]
        diff = (a[3][r] - b[3][r]).abs().max().item()
        margin = min(a[2][r].item(), b[2][r].item())
        print(f"row {r}: first flip at event {first} (call_id {a[0]}), margin {margin:.4f}, logit diff {diff:.4f}")
        assert diff < 0.15, (r, first, diff)                 # logits still agree (a few bf16 ulps at |x| ~ 4) ...
        assert margin <= 2 * diff + 1e-3, (r, first, margin, diff)   # ... and the flip is a near-tie
        assert first > 0                                     # the very first sample of every row must agree
    print(f"identical rows {same_rows}/{B}  calls {dict(CB.CALLS)}")
    assert same_rows >= 1
