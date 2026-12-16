"""CPU: speed_knobs.load_tail_heads writes distilled heads into packed W8 ops (quant_lab Gemv layout and kopt KvOp P1
interleaved layout) in place, W8 RTN per row."""
import sys
import types
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import speed_knobs as SK  # noqa: E402


class Gemv:
    def __init__(self, w):
        sc = w.abs().amax(1) / 127
        self.q = (w / sc[:, None]).round().to(torch.int8).contiguous()
        self.scale, self.group = sc.float(), 0


class KvOp(Gemv):
    def __init__(self, w):
        super().__init__(w)
        N, K = self.q.shape
        self.q = self.q.view(torch.int64).view(N, K // 8 // 32 // 2, 2, 32).permute(0, 1, 3, 2).contiguous()


def deinterleave(q, N, K):
    return q.permute(0, 1, 3, 2).contiguous().view(torch.int8).view(N, K)


def test_load_tail_heads(tmp_path, monkeypatch):
    torch.manual_seed(0)
    N, K, Kp = 256, 1024, 12
    heads = [torch.randn(N, K) for _ in range(15)]
    ops = {id(w): (KvOp(w) if j % 2 else Gemv(w)) for j, w in enumerate(heads)}
    before = {j: ops[id(heads[j])].q.clone() for j in range(15)}
    ptrs = {j: ops[id(heads[j])].q.data_ptr() for j in range(15)}
    stub = types.ModuleType("kopt_cp")
    stub.FG = types.SimpleNamespace(F=types.SimpleNamespace(ops=ops))
    monkeypatch.setitem(sys.modules, "kopt_cp", stub)
    new = {Kp: {j: torch.randn(N, K).bfloat16() for j in range(Kp, 15)}}
    torch.save(dict(heads=new), tmp_path / "d.pt")
    g = types.SimpleNamespace(cp_heads=heads)
    SK.load_tail_heads(g, Kp, str(tmp_path / "d.pt"))
    for j in range(15):
        op = ops[id(heads[j])]
        assert op.q.data_ptr() == ptrs[j]                         # in place: bound Launch pointers stay valid
        if j < Kp:
            assert torch.equal(op.q, before[j])                   # heads of generated codebooks untouched
            continue
        q = deinterleave(op.q, N, K) if isinstance(op, KvOp) else op.q
        w = new[Kp][j].float()
        deq = q.float() * op.scale[:, None]
        assert ((deq - w).abs().max(1).values <= op.scale * 0.5 + 1e-6).all()   # RTN: error <= half a step
        assert torch.allclose(op.scale, w.abs().amax(1) / 127)
