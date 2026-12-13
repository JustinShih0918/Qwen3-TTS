"""CPU regression test: raw pointers baked into the fused / kopt CP Launch objects must track the generator's
current graph-state tensors.

FastTalkerGenerator._get_state() rebuilds the state (new KV caches, new ``_cp_seqlens`` tensors, new CUDA graph) whenever a
request needs a longer KV cache, more frames, a longer text, or a different sampling config. The CP attention Launch objects
in fused_cp.install_fused / kopt_cp.install_fused are created lazily per (layer, step) and cached. The KV-cache pointers are
refreshed on every call, but the ``seqlen`` pointer (arg 7) was bound once to ``g._cp_seqlens[step]`` -> after a rebuild the
kernel reads ``n`` from a freed allocation (whatever the caching allocator put there next). n selects the RoPE row, the
KV slot that gets written and the attention length, so a wrong n silently corrupts the CP output.
"""
import ctypes as ct
import importlib
import types

import pytest
import torch

import stub_pkg

FG = stub_pkg.install()


class _Op:
    def __init__(self, rows, k, group):
        self.rows, self.k, self.group = rows, k, group
        self.q = torch.zeros(rows, k // (2 if group else 1), dtype=torch.uint8)
        self.scale = torch.ones(rows, k // group if group else 1)
        self.device = torch.device("cpu")


def _fake_generator():
    H, G = 1024, 16
    L = lambda: types.SimpleNamespace(
        w_qkv=torch.zeros(4096, H), w_o=torch.zeros(H, 2048), w_gu=torch.zeros(6144, H), w_down=torch.zeros(H, 3072),
        ln1=torch.ones(H), ln2=torch.ones(H), qn=torch.ones(128), kn=torch.ones(128))
    st = types.SimpleNamespace(layers=[L() for _ in range(5)], final_norm=torch.ones(H), eps=1e-6,
                               cos=torch.ones(G + 1, 128), sin=torch.zeros(G + 1, 128))
    g = types.SimpleNamespace(cp_stack=st, cp_proj=None, G=G, cp_heads=[torch.zeros(2048, H) for _ in range(15)],
                              talker_embed=torch.zeros(3072, H), cp_embeds=[torch.zeros(2048, H) for _ in range(15)],
                              debug_force=None, use_triton=True, _code_predictor=lambda *a: None)
    ops = {}
    for Lw in st.layers:
        ops[id(Lw.w_qkv)] = _Op(4096, 1024, 64); ops[id(Lw.w_o)] = _Op(1024, 2048, 64)
        ops[id(Lw.w_gu)] = _Op(6144, 1024, 64); ops[id(Lw.w_down)] = _Op(1024, 3072, 64)
    for h in g.cp_heads:
        ops[id(h)] = _Op(2048, 1024, 0)
    return g, ops


def _build_state(g):
    """What FastTalkerGenerator._build_state does to the CP metadata on every (re)build."""
    g._cp_seqlens = [torch.full((1,), j, dtype=torch.int32) for j in range(g.G + 1)]
    g._cp_caches = ([torch.zeros(1, g.G + 1, 8, 128) for _ in range(5)], [torch.zeros(1, g.G + 1, 8, 128) for _ in range(5)])


@pytest.mark.parametrize("modname", ["fused_cp", "kopt_cp"])
def test_attention_seqlen_pointer_follows_state_rebuild(modname, monkeypatch):
    mod = importlib.import_module(modname)
    for k in ("KOPT_GEMV", "KOPT_PDL", "KOPT_SAMPLE", "KOPT_STEP0", "KOPT_TC", "KOPT_ATTN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(mod, "_fn", lambda device, name, defs: (None, name))
    calls = []

    def fake_call(self):
        calls.append((self.fn, [a.value for a in self.args]))
    monkeypatch.setattr(mod.Launch, "__call__", fake_call)
    if hasattr(mod, "pdl_on"):
        monkeypatch.setattr(mod, "pdl_on", lambda dev=None: False)

    g, ops = _fake_generator()
    monkeypatch.setattr(FG, "F", types.SimpleNamespace(ops=ops), raising=False)
    tts = types.SimpleNamespace(model=types.SimpleNamespace(fast_generator=g))
    _build_state(g)
    mod.install_fused(tts)

    def attn_seqlen_ptrs(step_j):
        calls.clear()
        g._fused_step(torch.zeros(1, 1, 1024, dtype=torch.bfloat16), step_j, *g._cp_caches)
        return [args[7] for fn, args in calls if fn == "cp_attn"]

    first = attn_seqlen_ptrs(3)
    assert first and all(p == g._cp_seqlens[4].data_ptr() for p in first)
    keep_old = g._cp_seqlens            # keep the old tensors alive so the CPU allocator cannot hand out the same address
    _build_state(g)                     # graph state rebuilt (longer request / new cfg)
    assert g._cp_seqlens[4].data_ptr() != keep_old[4].data_ptr()
    second = attn_seqlen_ptrs(3)
    assert all(p == g._cp_seqlens[4].data_ptr() for p in second), \
        f"{modname}: cp_attn still reads seqlen from the previous graph state's tensor"
