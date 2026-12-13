"""CPU test of the host-side weight re-layouts in kopt_cp.py against a layout-faithful emulation of the device code.

* P1 kv_gemv: _interleave() + the lane/unit/scale addressing of kv_gemv (SK=1)   -> must equal the fp64 dequant GEMV.
* P6 tc_gemv: _tc_pack() + the mma.sync m16n8k16 (row.col) A/B/C fragment ownership from the PTX ISA, the
  nibble->bf16 trick and the per-(row, group) scale epilogue                       -> must equal the fp64 dequant GEMV.
The emulation accumulates in fp64, so any mismatch beyond 1e-9 is an indexing / packing bug, not rounding.
"""
import types

import numpy as np
import pytest
import torch

import stub_pkg
from gemv_ref import pack_w4, ref_fp64, emulate_cp_gemv

stub_pkg.install()
import kopt_cp  # noqa: E402


def _op(codes, scales, group):
    q = pack_w4(codes) if group else codes.contiguous()
    return types.SimpleNamespace(rows=codes.shape[0], k=codes.shape[1], group=group, q=q, scale=scales.float())


def _case(rows, k, group, seed):
    g = torch.Generator().manual_seed(seed)
    lo, hi = (-8, 7) if group else (-128, 127)
    codes = torch.randint(lo, hi + 1, (rows, k), generator=g, dtype=torch.int16).to(torch.int8)
    scales = (torch.rand(rows, k // group, generator=g) if group else torch.rand(rows, generator=g)) * 1e-2 + 1e-4
    x = torch.randn(k, generator=g); x[7] = 900.0
    return codes, scales, x.to(torch.bfloat16)


def _bf16_words(x):
    """activation as the kernel sees it in shared memory: uint4 chunks of 8 bf16 -> float64 [k/8, 8]."""
    return x.double().numpy().reshape(-1, 8)


def emulate_kv_gemv(x, w_il, scales, group, rows, k):
    UPC = 4 if group else 2
    ITS = k // 8 // 32 // UPC
    hs = _bf16_words(x)
    wil = w_il.contiguous().view(torch.int32).numpy().reshape(rows, ITS, 32, 4)   # uint4 per (row, it, lane)
    s = scales.double().numpy()
    out = np.zeros(rows)
    for row in range(rows):
        lanes = np.zeros(32)
        for lane in range(32):
            for c in range(ITS):
                qa = [int(v) & 0xFFFFFFFF for v in wil[row, c, lane]]
                for u in range(UPC):
                    unit = 32 * (UPC * c + u) + lane
                    a = hs[unit]
                    if group:
                        q = qa[u]
                        part = sum(a[2 * j] * (((q >> (8 * j)) & 15) - 8) + a[2 * j + 1] * (((q >> (8 * j + 4)) & 15) - 8) for j in range(4))
                        lanes[lane] += part * s[row, unit // (group // 8)]
                    else:
                        words = (qa[2 * u], qa[2 * u + 1])
                        for j in range(4):
                            wd = words[0] if j < 2 else words[1]
                            sh = (j & 1) * 16
                            b0 = np.int8(np.uint8((wd >> sh) & 0xFF)); b1 = np.int8(np.uint8((wd >> (sh + 8)) & 0xFF))
                            lanes[lane] += a[2 * j] * float(b0) + a[2 * j + 1] * float(b1)
        out[row] = lanes.sum() * (1.0 if group else s[row])
    return out


@pytest.mark.parametrize("k", [1024, 2048, 3072])
@pytest.mark.parametrize("group", [0, 64])
def test_kv_gemv_interleave(k, group):
    rows = 4
    codes, scales, x = _case(rows, k, group, seed=k + group)
    op = _op(codes, scales, group)
    kopt_cp._PACK.clear()
    w_il = kopt_cp._interleave(op)
    got = emulate_kv_gemv(x, w_il, scales, group, rows, k)
    np.testing.assert_allclose(got, ref_fp64(x, codes, scales, group), rtol=1e-12, atol=1e-9)
    # same per-lane unit order as cp_gemv_p -> the README's "SK=1 is bit-exact with cp_gemv_p" claim is structurally sound
    np.testing.assert_allclose(emulate_cp_gemv(x, op.q, scales, group), got, rtol=1e-12, atol=1e-9)


def _mma_a_index(lane, reg, half):
    """PTX ISA mma.m16n8k16 .bf16 A fragment (row-major 16x16): returns (row, col)."""
    g, tig = lane // 4, lane % 4
    row = g + (8 if reg in (1, 3) else 0)
    col = 2 * tig + half + (8 if reg in (2, 3) else 0)
    return row, col


def emulate_tc_gemv(x_tokens, w_tc, scales, rows, k):
    """x_tokens: [MT, k] bf16. Emulates tc_gemv's data flow: per (tile, group, k-step) rebuild the 16x16 A tile from the 32
    lanes' fragments, multiply by B (= activations, column n = token n), accumulate per group, scale per (row, group)."""
    NG = k // 64
    T = rows // 16
    W = w_tc.view(torch.int32).numpy().reshape(T, NG, 32, 4)
    xs = x_tokens.double().numpy()
    s = scales.double().numpy()
    out = np.zeros((xs.shape[0], rows))
    for t in range(T):
        for grp in range(NG):
            cacc = np.zeros((16, xs.shape[0]))
            for kk in range(4):
                A = np.full((16, 16), np.nan)
                for lane in range(32):
                    word = int(W[t, grp, lane, kk]) & 0xFFFFFFFF
                    for reg in range(4):
                        v = (word >> (4 * reg)) & 0x000F000F
                        for half, nib in ((0, v & 0xF), (1, (v >> 16) & 0xF)):
                            r, c = _mma_a_index(lane, reg, half)
                            A[r, c] = nib - 8          # bf16(128 + n) * 1 - 136, exact
                assert not np.isnan(A).any(), "fragment layout leaves holes in the A tile"
                ks = grp * 4 + kk
                B = xs[:, ks * 16:(ks + 1) * 16].T     # [16 k, MT]
                cacc += A @ B
            out[:, t * 16:(t + 1) * 16] += (cacc * s[t * 16:(t + 1) * 16, grp][:, None]).T
    return out


@pytest.mark.parametrize("k", [1024, 3072])
@pytest.mark.parametrize("mt", [1, 2])
def test_tc_gemv_fragment_layout(k, mt):
    rows = 32
    codes, scales, x = _case(rows, k, 64, seed=k * mt)
    x2 = torch.stack([x, x.flip(0)])[:mt]
    op = _op(codes, scales, 64)
    w_tc = kopt_cp._tc_pack(op)
    got = emulate_tc_gemv(x2, w_tc, scales, rows, k)
    ref = np.stack([ref_fp64(x2[m], codes, scales, 64) for m in range(mt)])
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-9)


def test_tc_gemv_k_must_be_multiple_of_512():
    """tc_gemv splits the K/64 scale groups over 8 warps (GPW = NG/8, integer division): K % 512 != 0 would silently drop
    groups. All current call sites (K = 1024 qkv/gu, 3072 down) satisfy it; the review branch adds a static_assert."""
    src = (stub_pkg.ROOT / "benchmarks/kopt_lab/kopt_cp.cu").read_text()
    assert "static_assert(NG % 8 == 0" in src
