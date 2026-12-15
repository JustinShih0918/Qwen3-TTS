# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""Weight-only quantization of the fast path's decode GEMVs (W8 per-row / W4 grouped), for the Triton
GEMV backend (``gemv='triton'``, the ROCm default).

The storage format, the weight names and the QAD codes are those of the cp-opt branch
(``benchmarks/quant_lab``): its qstore files map ``(name, bits, group, method)`` to ``(codes int8
[N, K], scales fp32)``. cp-opt hooks its CUDA GEMVs in through an ``F.linear`` shim; the Triton path
calls ``gemv_kernels.linear`` instead, so here the packed weights are registered by BF16 weight in
``gemv_kernels`` and ``linear`` / ``gemv_silu_mul`` pick them up. Rows beyond a weight's
``max_rows`` (Talker prefill, batch > 1) keep using the BF16 weight, as in cp-opt.

Components (cp-opt's names): ``c_attn`` / ``c_mlp`` (code predictor stack), ``c_head`` (its 15
heads), ``t_attn`` / ``t_mlp`` (Talker stack), ``t_head`` (codec head). Methods: a qstore method
name (``qad``, ``qadint4``, ...) loads the codes from the qstore; ``rtn`` quantizes here (absmax).
"""
import os
from typing import Dict, Optional, Tuple

import torch

from . import gemv_kernels as GK

# cp-opt's recommended config is CP W4 QAD + heads W8 + Talker W8 (GPTQ). GPTQ needs calibration
# Gram matrices, so "T8r" is the same layout with round-to-nearest Talker codes.
CONFIGS: Dict[str, Dict[str, Tuple[int, int, str]]] = {
    "cp4qad": {"c_attn": (4, 64, "qad"), "c_mlp": (4, 64, "qad")},
    "cp4qad+h8": {"c_attn": (4, 64, "qad"), "c_mlp": (4, 64, "qad"), "c_head": (8, -1, "rtn")},
    "cp4qad+h8+T8r": {"c_attn": (4, 64, "qad"), "c_mlp": (4, 64, "qad"), "c_head": (8, -1, "rtn"),
                      "t_attn": (8, -1, "rtn"), "t_mlp": (8, -1, "rtn"), "t_head": (8, -1, "rtn")},
    "cp4qad+h8+T4qad": {"c_attn": (4, 64, "qad"), "c_mlp": (4, 64, "qad"), "c_head": (8, -1, "rtn"),
                        "t_attn": (4, 64, "qadint4"), "t_mlp": (4, 64, "qadint4"), "t_head": (8, -1, "rtn")},
    "h8+T8r": {"c_head": (8, -1, "rtn"), "t_attn": (8, -1, "rtn"), "t_mlp": (8, -1, "rtn"), "t_head": (8, -1, "rtn")},
}
QSTORE_FILES = ("qad_cp_a_qstore.pt", "qad_t_c_qstore.pt")


def quantize_rtn(w, bits: int, group: int):
    """Symmetric absmax round-to-nearest: w [N, K] -> (codes int8 [N, K], scales fp32 [N, K/g]).
    group <= 0 means one scale per row."""
    N, K = w.shape
    qmax = 2 ** (bits - 1) - 1
    g = K if group <= 0 else group
    G = w.float().view(N, K // g, g)
    s = (G.abs().amax(-1) / qmax).clamp_min(1e-12)
    codes = (G / s[..., None]).round().clamp(-qmax, qmax).to(torch.int8).view(N, K)
    return codes, s


def default_qstore_dir() -> Optional[str]:
    """QAD_QSTORE_DIR, else cp-opt's default location (``../quant_lab/results`` next to the repo)."""
    d = os.environ.get("QAD_QSTORE_DIR")
    if d:
        return d
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    d = os.path.join(os.path.dirname(repo), "quant_lab", "results")
    return d if os.path.isdir(d) else None


def load_qstore(qdir: Optional[str], methods) -> dict:
    """Load the qstore files in qdir that hold the needed methods (weights_only: tensors only)."""
    need = {m for m in methods if m != "rtn"}
    if not need:
        return {}
    if not qdir:
        raise FileNotFoundError(f"quant methods {sorted(need)} need the QAD qstore files {QSTORE_FILES}: "
                                "set QAD_QSTORE_DIR or pass qstore_dir")
    qs = {}
    for f in QSTORE_FILES:
        p = os.path.join(qdir, f)
        if os.path.exists(p):
            qs.update(torch.load(p, map_location="cpu", weights_only=True))
    missing = need - {k[3] for k in qs}
    if missing:
        raise FileNotFoundError(f"no qstore entries for methods {sorted(missing)} in {qdir}")
    return qs


def named_weights(g):
    """(name, component, bf16 weight) for every decode GEMV weight of a FastTalkerGenerator."""
    items = []
    for tag, stack in (("t", g.talker_stack), ("c", g.cp_stack)):
        for i, L in enumerate(stack.layers):
            for nm in ("qkv", "o", "gu", "down"):
                comp = f"{tag}_" + ("attn" if nm in ("qkv", "o") else "mlp")
                items.append((f"{tag}{i}.{nm}", comp, getattr(L, "w_" + nm)))
    items.append(("t.head", "t_head", g.codec_head))
    items += [(f"c.head{j}", "c_head", h) for j, h in enumerate(g.cp_heads)]
    return items


def install(g, config, qstore_dir: Optional[str] = None, cp_prefill: bool = True) -> dict:
    """Quantize the decode GEMVs of FastTalkerGenerator ``g``. ``config`` is a CONFIGS name or a
    {component: (bits, group, method)} dict. With ``cp_prefill`` the code predictor stack's 2-token
    prefill also uses the packed weights (cp-opt's cp_prefill_gemv), so every CP step sees the same
    quantized weights. Returns a summary (counts and bytes)."""
    if g.linear is not GK.linear:
        raise RuntimeError("quantized GEMVs need gemv='triton' (gemv_kernels.linear)")
    cfg = CONFIGS[config] if isinstance(config, str) else dict(config)
    qs = load_qstore(qstore_dir or default_qstore_dir(), [m for _, _, m in cfg.values()])
    uninstall(g)
    n, bf16_bytes, q_bytes = 0, 0, 0
    for name, comp, w in named_weights(g):
        spec = cfg.get(comp)
        if spec is None or spec[0] >= 16:
            continue
        bits, group, method = spec
        if method == "rtn":
            codes, s = quantize_rtn(w, bits, group if bits == 4 else -1)
        else:
            codes, s = qs[(name, bits, group if bits == 4 else -1, method)]
        if bits == 8:
            s = s.reshape(-1)
        max_rows = 2 if (cp_prefill and name[0] == "c" and name[1].isdigit()) else 1
        qw = GK.QWeight(w, codes.to(w.device), s.to(w.device), group if bits == 4 else 0, max_rows=max_rows)
        GK.register_quant(qw)
        n += 1
        bf16_bytes += w.numel() * w.element_size()
        q_bytes += qw.nbytes()
    g._graph_state = None  # captured graphs hold the old kernels: recapture on the next generate
    g.quant_config = config if isinstance(config, str) else "custom"
    return dict(weights=n, bf16_mib=bf16_bytes / 2**20, packed_mib=q_bytes / 2**20)


def uninstall(g=None):
    GK.clear_quant()
    if g is not None:
        g._graph_state = None
        g.quant_config = None
