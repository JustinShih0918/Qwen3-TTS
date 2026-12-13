"""Shared setup for batch_lab GPU scripts: model load, path install per mode, batched generate args, timing.

Modes (name[:ENV=V;ENV=V]):
  bf16            team fast path, BF16 weights (static batch of B, CUDA Graph per B)
  q               + quant_lab real.install (cp4+h8+T8 RTN codes; the shim only intercepts 1 row, so B > 1 decode is BF16)
  bs              + bserve.install (batched W4/W8 kernels for B rows; B = 1 stays on the shim path unless BS_B1=1)
  bsk             + bserve + kopt_cp.install with the koptT switches (B = 1 on kopt, B > 1 on bserve) = recommended serving
  kopt            q + kopt only (B = 1 reference; B > 1 falls back to BF16)
Default env for bsk / kopt: the koptT switches below (can be overridden in the mode string).
"""
import os
import statistics
import time

import torch

import configs as C
import real
from labbase import configure, load, TEXTS  # noqa: F401  (re-exported)

KOPT_T = dict(KOPT_GEMV="v128", KOPT_NW="8", KOPT_PDL="1", KOPT_SAMPLE="cuda", KOPT_STEP0="1", KOPT_TC="1")
BS_FLAGS = ("BS_W4", "BS_W8", "BS_PDL", "BS_B1", "BS_SAMPLE")
CFG_NAME = os.environ.get("KOPT_CFG", "cp4+h8+T8")


def parse_mode(m):
    name, _, kv = m.partition(":")
    env = dict(p.split("=", 1) for p in kv.split(";") if p)
    return name, env


def rtn_cfg(name=CFG_NAME):
    spec = C.CONFIGS[name]
    return spec, {k: (b, g, "rtn") for k, (b, g, m) in spec["cfg"].items()}


def install_mode(tts, mode, backend="fast", bmax=8):
    import kopt_cp
    import bserve
    name, env = parse_mode(mode)
    for k in tuple(kopt_cp.FLAGS) + BS_FLAGS:
        os.environ.pop(k, None)
    if name.startswith(("bsk", "kopt")):
        os.environ.update(KOPT_T)
    os.environ.update(env)
    real.uninstall()
    configure(tts, backend)                   # fresh FastTalkerGenerator (new graph state)
    g = tts.model.fast_generator
    if name.startswith("bf16"):
        return g
    spec, cfg = rtn_cfg()
    real.install(tts, cfg, {}, cp_prefill_gemv=spec.get("cp_prefill_gemv", False))
    if name.startswith("bs"):
        bserve.install(tts, bmax=bmax)
    if name.startswith(("bsk", "kopt")):
        kopt_cp.install(tts, talker=True)
    return g


def gen_args(tts, frames, B, text="medium", texts=None):
    """B requests (same text unless texts given), fixed length: min_new_tokens = max_new_tokens = frames + 1."""
    items = texts or [TEXTS[text]] * B
    ids = tts._tokenize_texts([tts._build_assistant_text(t) for t, _, _ in items])
    kw = tts._merge_generate_kwargs(max_new_tokens=frames + 1)
    kw["min_new_tokens"] = frames + 1
    return dict(input_ids=ids, instruct_ids=[None] * len(items), languages=[l for _, l, _ in items],
                speakers=[s for _, _, s in items], non_streaming_mode=True, **kw)


def timed(tts, args, seed):
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    codes, _ = tts.model.generate(**args)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, codes


def median(v):
    return statistics.median(v)
