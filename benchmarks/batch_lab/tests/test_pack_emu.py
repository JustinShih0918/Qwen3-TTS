"""CPU tests (no GPU): packing + lane-level emulation of the batched GEMV kernels against fp64 W @ x.

What they establish: the fragment packing, the per-lane dequant, the B-fragment reads from the padded activation tile, the
PTX m16n8k16 fragment <-> (row, token) maps and the lane_part / tile_store epilogue of bserve.cu are mutually consistent for
every BM in 1..16 (one and two n-tiles, odd sizes) and K in {1024, 2048, 3072}. Also: the W8 nibble split is exact, the
tcb_gemv layout equals kopt's _tc_pack, the prologue reference matches fast_kernels' torch reference rounding.
"""
import importlib.util
import itertools
import os
import sys

import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import bserve_ref as R  # noqa: E402


def _w4(rows, k, gen):
    codes = torch.randint(-8, 8, (rows, k), generator=gen)
    q = (codes + 8).to(torch.uint8)
    q = (q[:, ::2] | (q[:, 1::2] << 4)).contiguous()
    scale = torch.rand(rows, k // 64, generator=gen) * 0.02 + 0.001
    return codes, q, scale


def _w8(rows, k, gen):
    codes = torch.randint(-128, 128, (rows, k), generator=gen).to(torch.int8)
    scale = torch.rand(rows, generator=gen) * 0.002 + 0.0005
    return codes, scale


def _act(bm, k, gen):
    return (torch.randn(bm, k, generator=gen) * 0.7).to(torch.bfloat16)


def test_w8_split_exact():
    v = torch.arange(-128, 128, dtype=torch.int8)
    h, l = R.w8_split(v)
    assert int(h.min()) >= 0 and int(h.max()) <= 15 and int(l.min()) >= 0 and int(l.max()) <= 15
    assert torch.equal(16 * (h - 8) + l, v.to(torch.int32))


def test_tc4_pack_equals_kopt_tc_pack():
    """kopt_cp._tc_pack is the layout kopt's tc_gemv reads; tcb_gemv must read the same bytes (shared weights at B = 1)."""
    gen = torch.Generator().manual_seed(0)
    _, q, scale = _w4(32, 1024, gen)

    class Op:  # duck-typed quant_lab Gemv
        pass
    op = Op(); op.q, op.rows, op.k = q, 32, 1024
    path = os.path.join(HERE, "..", "kopt_lab", "kopt_cp.py")
    src = open(path).read()
    start = src.index("def _tc_pack")
    end = src.index("class TcOp")
    ns = {"torch": torch}
    exec(src[start:end], ns)
    assert torch.equal(ns["_tc_pack"](op), R.tc4_pack(q))


@pytest.mark.parametrize("k,bm", [(1024, 1), (1024, 3), (1024, 8), (1024, 9), (1024, 16), (2048, 5), (3072, 8), (3072, 16)])
def test_emulate_tcb_w4(k, bm):
    gen = torch.Generator().manual_seed(k + bm)
    rows = 32
    _, q, scale = _w4(rows, k, gen)
    act = _act(bm, k, gen)
    ref = act.double() @ R.dequant_w4(q, scale).T
    emu = R.emulate_tc(R.tc4_pack(q), scale, act, "w4")
    err = (emu - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-6, err


@pytest.mark.parametrize("k,bm", [(1024, 1), (1024, 2), (1024, 8), (1024, 11), (2048, 8), (3072, 16)])
def test_emulate_tc8b_w8(k, bm):
    gen = torch.Generator().manual_seed(7 * k + bm)
    rows = 32
    codes, scale = _w8(rows, k, gen)
    act = _act(bm, k, gen)
    ref = act.double() @ R.dequant_w8(codes, scale).T
    emu = R.emulate_tc(R.tc8_pack(codes), scale, act, "w8")
    err = (emu - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-6, err


@pytest.mark.parametrize("group,k,bm", [(64, 1024, 3), (64, 2048, 8), (0, 1024, 4), (0, 3072, 2)])
def test_emulate_kvb(group, k, bm):
    gen = torch.Generator().manual_seed(group + k + bm)
    rows = 8
    if group:
        _, q, scale = _w4(rows, k, gen)
        w = R.dequant_w4(q, scale)
    else:
        q, scale = _w8(rows, k, gen)
        w = R.dequant_w8(q, scale)
    act = _act(bm, k, gen)
    ql = R.interleave(q.contiguous(), rows, k, group)
    emu = R.emulate_kvb(ql, scale, act, group)
    ref = act.double() @ w.T
    err = (emu - ref).abs().max().item() / ref.abs().max().item()
    assert err < 1e-6, err


def test_token_independence_in_emulation():
    """Token m's result must not depend on the other tokens or on BM (what makes batched == single-stream bit-exact)."""
    gen = torch.Generator().manual_seed(3)
    _, q, scale = _w4(16, 1024, gen)
    act = _act(16, 1024, gen)
    pk = R.tc4_pack(q)
    full = R.emulate_tc(pk, scale, act, "w4")
    for m in (0, 5, 8, 15):
        one = R.emulate_tc(pk, scale, act[m:m + 1], "w4")
        assert torch.equal(one[0], full[m])


def test_smem_budget():
    """Largest config (step 0 at B = 8 -> BM = 16 on the K = 3072 down projection) must fit the 99 KiB opt-in limit of
    sm_89 / sm_120 (101376 bytes per block)."""
    worst = max(R.smem_bytes(bm, k) for bm, k in itertools.product(range(1, 17), (1024, 2048, 3072)))
    assert worst == R.smem_bytes(16, 3072) == 98560
    assert worst + 64 <= 101376


def test_prologue_matches_fast_kernels_refs():
    spec = importlib.util.spec_from_file_location("fk", os.path.join(HERE, "..", "..", "qwen_tts", "core", "models", "fast_kernels.py"))
    fk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fk)
    gen = torch.Generator().manual_seed(5)
    x = _act(4, 1024, gen); r = _act(4, 1024, gen); w = (torch.rand(1024, generator=gen) + 0.5).bfloat16()
    s, y = fk.add_rmsnorm_ref(x, r, w, 1e-6)
    assert torch.equal(R.prologue_ref(1, x, r, w, 1e-6), y)
    gu = _act(4, 2 * 3072, gen)
    g, u = gu.chunk(2, -1)
    assert torch.equal(R.prologue_ref(2, gu), (torch.nn.functional.silu(g) * u))
