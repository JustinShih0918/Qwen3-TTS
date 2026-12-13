"""Sequential GPTAQ (asymmetric calibration) on the real model, fake-quant in place, results cached for real kernels.

For each projection (in execution order) the *actual* input is recorded with all earlier projections already
quantized and later ones still BF16; the *reference* input comes from the all-BF16 model on the same forced codec
history. gram = E[xa^T xa], cross = E[(xr - xa)^T xa]. Mode "layer" collects once per transformer layer (Talker),
mode "proj" once per projection (CP).
"""
import torch, torch.nn.functional as F
from qlab import CALIB, MAXTOK
from labbase import gen_codes, run_fast_forced
import gptq_core as qc


def forced_calib(lab, frames=90):
    sets = []
    for text, lang, spk in CALIB:
        inputs = ([text], [lang], [spk])
        codes, _ = gen_codes(lab.tts, *inputs, max_new_tokens=frames)
        c = codes[0]; n = len(c)
        tok = torch.full((1, n + 1), lab.eos, dtype=torch.long, device="cuda"); tok[0, :n] = c[:, 0]
        cp = c[:, 1:].unsqueeze(0).clone()
        sets.append((inputs, dict(tok=tok, cp=cp)))
    return sets


@torch.inference_mode()
def capture(lab, sets, keys):
    names = {id(lab.targets[k]): k for k in keys}
    store = {k: [] for k in keys}
    real = F.linear
    def spy(x, w, b=None):
        k = names.get(id(w))
        if k is not None:
            store[k].append(x.reshape(-1, x.shape[-1]).float())
        return real(x, w, b)
    F.linear = spy
    try:
        for inputs, force in sets:
            run_fast_forced(lab.tts, inputs, force)
    finally:
        F.linear = real
    return {k: torch.cat(v) for k, v in store.items()}


@torch.inference_mode()
def run(lab, sets, comps, bits, group, method, ref_cache, qstore, mode="proj", damping=0.01, alpha=1.0):
    """Quantize `comps` (e.g. ('c_attn','c_mlp')) with `method` in {gptaq, clip-gptaq}; fills qstore."""
    lab.restore()
    keys_all = [k for c in comps for k in lab.select(c)]
    stack_tag = keys_all[0][0]
    order = []
    nl = max(int(k[1:].split(".")[0]) for k in keys_all if k[1].isdigit()) + 1
    for i in range(nl):
        order.append([f"{stack_tag}{i}.{n}" for n in ("qkv", "o", "gu", "down") if f"{stack_tag}{i}.{n}" in keys_all])
    groups = [[k] for layer in order for k in layer] if mode == "proj" else order
    for grp in groups:
        for k in grp:
            if k not in ref_cache:
                pass
        act = capture(lab, sets, grp)
        for k in grp:
            xa = act[k]; xr = ref_cache[k]
            n = xa.shape[0]; assert xr.shape == xa.shape, (k, xr.shape, xa.shape)
            gram = xa.T @ xa / n
            cross = (xr - xa).T @ xa / n
            codes, s = qc.quantize(lab.orig[k], bits, group, method, gram, damping, cross, alpha)
            qstore[(k, bits, group, method)] = (codes.cpu(), s.cpu())
            lab.targets[k].copy_(qc.dequant(codes, s, group).to(lab.targets[k].dtype))
    lab.restore_keys = None
