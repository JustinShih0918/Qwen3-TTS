"""Install packed-weight GEMVs on any subset of Talker / CP / heads through an F.linear shim (no changes to qwen_tts).

cfg = {component: (bits, group, method)}; bits 8 -> per-row int8 GEMV, bits 4 -> grouped int4 GEMV. Single-row BF16 inputs of a
registered weight go to the GEMV; everything else (Talker prefill, ...) keeps the BF16 weights. With cp_prefill_gemv the CP's
2-token prefill step runs the GEMV twice instead of streaming the BF16 stack (150 MiB/frame).
Codes come from qstore (precomputed, e.g. GPTAQ) when present, else qc.quantize(weight, ..., gram).
"""
import torch
import torch.nn.functional as TF

from qwen_tts.core.models import fast_generate as FG
from gemv import Gemv
import gptq_core as qc


def make_gemv(w, bits, group, method, gram, qs=None):
    g = 0 if bits == 8 else group
    assert bits in (4, 8) and (bits == 8 or group in (32, 64, 128)), (bits, group)
    if qs is not None:
        codes, s = qs[0].to(w.device), qs[1].to(w.device)
    else:
        codes, s = qc.quantize(w, bits, group if bits == 4 else -1, method, gram)
    return Gemv(codes.contiguous(), s[:, 0] if bits == 8 else s, g)


class _Shim:
    def __init__(self, ops, prefill):
        self.ops, self.prefill = ops, prefill

    def __getattr__(self, name):
        return getattr(TF, name)

    def linear(self, x, w, b=None):
        op = self.ops.get(id(w))
        if op is not None and b is None and x.is_contiguous():
            if x.numel() == op.k:
                return op(x.view(-1)).view(*x.shape[:-1], op.rows)
            if id(w) in self.prefill and x.numel() == 2 * op.k:
                xs = x.view(2, op.k)
                return torch.stack([op(xs[0]), op(xs[1])], 0).view(*x.shape[:-1], op.rows)
        return TF.linear(x, w, b)


def install(tts, cfg, grams, skip=(), cp_prefill_gemv=False, qstore=None):
    """Call after configure(tts, 'fast'|'fast-eager-triton') and before the first generation."""
    g = tts.model.fast_generator
    assert g._graph_state is None, "install before capture"
    qstore = qstore or {}
    ops, prefill = {}, set()
    items = []
    for tag, stack in (("t", g.talker_stack), ("c", g.cp_stack)):
        for i, L in enumerate(stack.layers):
            for nm in ("qkv", "o", "gu", "down"):
                items.append((f"{tag}{i}.{nm}", f"{tag}_" + ("attn" if nm in ("qkv", "o") else "mlp"), getattr(L, "w_" + nm)))
    items.append(("t.head", "t_head", g.codec_head))
    items += [(f"c.head{j}", "c_head", h) for j, h in enumerate(g.cp_heads)]
    for key, comp, w in items:
        spec = cfg.get(comp)
        if spec is None or spec[0] >= 16 or key in skip:
            continue
        bits, group, method = spec
        ops[id(w)] = make_gemv(w, bits, group, method, grams.get(key), qstore.get((key, bits, group if bits == 4 else -1, method)))
        if key.startswith("c") and cp_prefill_gemv and key[1].isdigit():
            prefill.add(id(w))
    FG.F = _Shim(ops, prefill)
    return len(ops)


def uninstall():
    FG.F = TF
