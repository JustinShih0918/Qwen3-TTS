"""Like quant_lab/profile_ncu.py, but NOCP=1 replaces the code predictor by a constant (shape-preserving) so that
(full graph bytes - noCP graph bytes) = CP-attributable DRAM/L2 traffic. usage: python ncu_real.py <config> <frames>"""
import sys, os, torch
import real, configs as C
from labbase import load, configure, TEXTS
name, frames = sys.argv[1], int(sys.argv[2])
spec = C.CONFIGS[name]
cfg = {k: (b, g, "rtn") for k, (b, g, m) in spec["cfg"].items()}
tts = load(os.environ["MODEL_DIR"]); configure(tts, "fast")
real.install(tts, cfg, {}, cp_prefill_gemv=spec.get("cp_prefill_gemv", False))
g = tts.model.fast_generator
if os.environ.get("NOCP") == "1":
    def fake(past_hidden, tok0, cp_k, cp_v, cfg_):
        B = tok0.shape[0]
        return (torch.zeros(B, g.G - 1, dtype=torch.long, device=tok0.device), torch.zeros(B, 1, g.H, dtype=past_hidden.dtype, device=tok0.device) + past_hidden)
    g._code_predictor = fake
if os.environ.get("NOCP") == "2":
    orig = g._code_predictor
    def twice(*a):
        orig(*a); return orig(*a)
    g._code_predictor = twice
text, lang, spk = TEXTS["medium"]
ids = tts._tokenize_texts([tts._build_assistant_text(text)])
kw = tts._merge_generate_kwargs(max_new_tokens=frames + 1); kw["min_new_tokens"] = frames + 1
def run():
    return tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw)
run(); run(); torch.cuda.synchronize()
with torch.cuda.profiler.profile():
    run(); torch.cuda.synchronize()
print("profiled", name, frames, os.environ.get("NOCP"), flush=True)
