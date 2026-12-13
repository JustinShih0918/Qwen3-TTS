"""Shared setup for kopt_lab scripts: model load, quant config install, path selection (base / fused / kopt)."""
import os, statistics, time, torch
import real, configs as C
from labbase import load, configure, TEXTS

CFG_NAME = os.environ.get("KOPT_CFG", "cp4+h8+T8")       # RTN codes: traffic/timing identical to the QAD variant (same packed format)


def rtn_cfg(name=CFG_NAME):
    spec = C.CONFIGS[name]
    return spec, {k: (b, g, "rtn") for k, (b, g, m) in spec["cfg"].items()}


def parse_mode(m):
    """'name' or 'name:K=V;K=V' -> (path, env). path in base|fused|fusedT|kopt|koptT (prefix of name)."""
    name, _, kv = m.partition(":")
    env = dict(p.split("=", 1) for p in kv.split(";") if p)
    return name, env


def install_mode(tts, mode, backend="fast"):
    """Fresh install of one path. Returns the fast generator."""
    import kopt_cp
    name, env = parse_mode(mode)
    for k in kopt_cp.FLAGS: os.environ.pop(k, None)
    os.environ.update(env)
    spec, cfg = rtn_cfg()
    real.uninstall(); configure(tts, backend)
    real.install(tts, cfg, {}, cp_prefill_gemv=spec.get("cp_prefill_gemv", False))
    g = tts.model.fast_generator
    if name.startswith("fused"):
        import fused_cp
        fused_cp.install_fused(tts)
        if name.startswith("fusedT"): fused_cp.install_fused_talker(tts)
    elif name.startswith("kopt"):
        kopt_cp.install(tts, talker=name.startswith("koptT"))
    return g


def gen_args(tts, frames, text="medium"):
    t, lang, spk = TEXTS[text]
    ids = tts._tokenize_texts([tts._build_assistant_text(t)])
    kw = tts._merge_generate_kwargs(max_new_tokens=frames + 1); kw["min_new_tokens"] = frames + 1
    return dict(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw)


def timed(tts, args, seed):
    torch.manual_seed(seed); torch.cuda.synchronize(); t0 = time.perf_counter()
    codes, _ = tts.model.generate(**args)
    torch.cuda.synchronize(); return (time.perf_counter() - t0) / int(codes[0].shape[0]) * 1000, codes[0]
