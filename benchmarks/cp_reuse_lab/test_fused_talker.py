"""Per-call comparison: fused Talker decode vs unfused (same inputs/caches), trajectory follows the unfused path."""
import os, sys, torch
import real, configs as C
from labbase import load, configure, TEXTS
import fused_cp
name = sys.argv[1] if len(sys.argv) > 1 else "cp4+h8+T8"
spec = C.CONFIGS[name]; cfg = {k: (b, g, "rtn") for k, (b, g, m) in spec["cfg"].items()}
tts = load(os.environ["MODEL_DIR"]); configure(tts, "fast")
real.install(tts, cfg, {}, cp_prefill_gemv=spec.get("cp_prefill_gemv", False))
fused_cp.install_fused(tts); g = fused_cp.install_fused_talker(tts)
g.use_cuda_graph = False
st = g.talker_stack; fused, orig = st.forward, st._orig_forward
log = []
def cmp(x, kc, vc, sl, pos):
    if x.shape[0] != 1 or x.shape[1] != 1: return orig(x, kc, vc, sl, pos)
    hf = fused(x, kc, vc, sl, pos).clone()
    ko = [k[0, int(sl[0])].clone() for k in kc[:3]]
    ho = orig(x, kc, vc, sl, pos)
    c = torch.nn.functional.cosine_similarity(hf.float().flatten(), ho.float().flatten(), dim=0).item()
    log.append((c, (hf.float() - ho.float()).abs().max().item(), int(sl[0])))
    return ho
st.forward = cmp
text, lang, spk = TEXTS["medium"]
ids = tts._tokenize_texts([tts._build_assistant_text(text)])
kw = tts._merge_generate_kwargs(max_new_tokens=60)
torch.manual_seed(0)
tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw)
cs = [l[0] for l in log]
print("calls", len(log), "min cos", min(cs), "mean cos", sum(cs) / len(cs), "max abs", max(l[1] for l in log), "seqlen range", log[0][2], log[-1][2])
