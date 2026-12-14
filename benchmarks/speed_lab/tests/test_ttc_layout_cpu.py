"""CPU test of the KOPT_TTC selection in kopt_cp.share_layout: Talker W4 g64 matrices named in KOPT_TTC_MATS become
TcOp, W8 / other matrices stay KvOp, CP selection (KOPT_TC) unchanged. TcOp / KvOp are replaced by recording fakes
(the real ones need CUDA); their numerics are covered by tests/review/test_kopt_layouts.py."""
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests" / "review"))
import stub_pkg  # noqa: E402

stub_pkg.install()
import kopt_cp  # noqa: E402


class FakeKv:
    def __init__(self, op, nw):
        self.kind, self.op = "kv", op


class FakeTc(FakeKv):
    def __init__(self, op):
        self.kind, self.op = "tc", op


def layers(n):
    return [types.SimpleNamespace(**{f"w_{m}": torch.empty(1) for m in ("qkv", "o", "gu", "down")}) for _ in range(n)]


@pytest.fixture
def setup(monkeypatch):
    g = types.SimpleNamespace(cp_stack=types.SimpleNamespace(layers=layers(5)), talker_stack=types.SimpleNamespace(layers=layers(28)))

    def build(talker_group):
        ops = {}
        for L in g.cp_stack.layers:
            for m in ("qkv", "o", "gu", "down"):
                ops[id(getattr(L, "w_" + m))] = types.SimpleNamespace(group=64, name=f"c.{m}")
        for L in g.talker_stack.layers:
            for m in ("qkv", "o", "gu", "down"):
                ops[id(getattr(L, "w_" + m))] = types.SimpleNamespace(group=talker_group, name=f"t.{m}")
        monkeypatch.setattr(kopt_cp, "FG", types.SimpleNamespace(F=types.SimpleNamespace(ops=ops)))
        return ops
    monkeypatch.setattr(kopt_cp, "KvOp", FakeKv)
    monkeypatch.setattr(kopt_cp, "TcOp", FakeTc)
    for k in ("KOPT_TTC", "KOPT_TTC_MATS", "KOPT_TC_MATS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("KOPT_GEMV", "v128")
    monkeypatch.setenv("KOPT_TC", "1")
    return g, build


def kinds(ops):
    out = {}
    for v in ops.values():
        out.setdefault(v.op.name, set()).add(v.kind)
    return out


def test_default_talker_stays_kv(setup):
    g, build = setup
    ops = build(64)
    kopt_cp.share_layout(g)
    k = kinds(ops)
    assert k["c.qkv"] == k["c.gu"] == k["c.down"] == {"tc"} and k["c.o"] == {"kv"}
    assert all(k[f"t.{m}"] == {"kv"} for m in ("qkv", "o", "gu", "down"))


def test_ttc_talker_w4(setup, monkeypatch):
    g, build = setup
    monkeypatch.setenv("KOPT_TTC", "1")
    ops = build(64)
    kopt_cp.share_layout(g)
    k = kinds(ops)
    assert k["t.qkv"] == k["t.gu"] == k["t.down"] == {"tc"} and k["t.o"] == {"kv"}


def test_ttc_mats(setup, monkeypatch):
    g, build = setup
    monkeypatch.setenv("KOPT_TTC", "1")
    monkeypatch.setenv("KOPT_TTC_MATS", "qkv,gu")
    ops = build(64)
    kopt_cp.share_layout(g)
    k = kinds(ops)
    assert k["t.qkv"] == k["t.gu"] == {"tc"} and k["t.down"] == {"kv"}


def test_ttc_ignores_w8_talker(setup, monkeypatch):
    g, build = setup
    monkeypatch.setenv("KOPT_TTC", "1")
    ops = build(0)                                   # W8 per-row: group 0 -> TcOp would assert
    kopt_cp.share_layout(g)
    assert all(kinds(ops)[f"t.{m}"] == {"kv"} for m in ("qkv", "o", "gu", "down"))
