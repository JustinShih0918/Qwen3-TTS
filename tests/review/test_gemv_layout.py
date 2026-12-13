"""CPU test: cp_gemv.cu addressing / nibble packing / group-scale indexing vs an fp64 dequant reference.

Also checks the packing guards added to gemv.Gemv on the review branch (code range for W4, pointer alignment).
"""
import contextlib
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from gemv_ref import emulate_cp_gemv, pack_w4, ref_fp64

QLAB = Path(__file__).resolve().parents[2] / "benchmarks" / "quant_lab"


def _case(rows, k, group, seed, extreme=False):
    g = torch.Generator().manual_seed(seed)
    qmax = 7 if group else 127
    lo = -8 if group else -128
    codes = torch.randint(lo, qmax + 1, (rows, k), generator=g, dtype=torch.int16).to(torch.int8)
    if extreme:
        codes[0] = lo
        codes[1] = qmax
        codes[2, ::2], codes[2, 1::2] = lo, qmax
    if group:
        scales = torch.rand(rows, k // group, generator=g) * 1e-2 + 1e-4
        scales[:, 0] *= 1e3                                     # wide dynamic range across groups
    else:
        scales = torch.rand(rows, generator=g) * 1e-2 + 1e-4
    x = torch.randn(k, generator=g)
    x[k // 3] = 3e3                                             # massive activation channel
    return codes, scales, x.to(torch.bfloat16)


@pytest.mark.parametrize("k", [1024, 2048, 3072])
@pytest.mark.parametrize("group", [0, 32, 64, 128])
def test_layout_matches_reference(k, group):
    rows = 6
    codes, scales, x = _case(rows, k, group, seed=k + group, extreme=True)
    packed = pack_w4(codes) if group else codes.contiguous()
    got = emulate_cp_gemv(x, packed, scales, group)
    ref = ref_fp64(x, codes, scales, group)
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-9)


def test_w4_code_out_of_range_corrupts_neighbour():
    """Why Gemv must range-check: a W4 code of +8 becomes 16 after the +8 offset and spills into the
    neighbouring nibble (silent wrong answer, not a crash)."""
    k, group = 1024, 64
    codes, scales, x = _case(2, k, group, seed=1)
    bad = codes.clone()
    bad[0, 10] = 8
    got = emulate_cp_gemv(x, pack_w4(bad), scales, group)
    ref = ref_fp64(x, bad, scales, group)
    assert abs(got[0] - ref[0]) > 1e-6 * max(1.0, abs(ref[0]))


def _import_gemv(monkeypatch):
    sys.path.insert(0, str(QLAB))
    import gemv
    monkeypatch.setattr(gemv, "_load", lambda device, k, group: (None, None))
    monkeypatch.setattr(torch.cuda, "device", lambda d: contextlib.nullcontext())
    return gemv


def test_gemv_rejects_out_of_range_w4_codes(monkeypatch):
    gemv = _import_gemv(monkeypatch)
    codes, scales, _ = _case(4, 1024, 64, seed=2)
    gemv.Gemv(codes, scales, 64)                        # in range: fine
    codes[1, 3] = 8
    with pytest.raises(AssertionError):
        gemv.Gemv(codes, scales, 64)


def test_gemv_rejects_misaligned_w8_codes(monkeypatch):
    gemv = _import_gemv(monkeypatch)
    codes, scales, _ = _case(5, 1024, 0, seed=3)
    flat = torch.empty(codes.numel() + 4, dtype=torch.int8)
    view = flat[4:].view(5, 1024)                       # contiguous but data_ptr % 8 == 4
    view.copy_(codes)
    assert view.is_contiguous() and view.data_ptr() % 8 != 0
    with pytest.raises(AssertionError):
        gemv.Gemv(view, scales, 0)


def test_gemv_packing_matches_reference_packer(monkeypatch):
    gemv = _import_gemv(monkeypatch)
    codes, scales, _ = _case(3, 2048, 128, seed=4, extreme=True)
    assert torch.equal(gemv.Gemv(codes, scales, 128).q, pack_w4(codes))
