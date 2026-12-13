import os, sys, torch
import real, configs as C
from labbase import load, configure, TEXTS
from qwen_tts.core.models import fast_generate as FG
from qwen_tts.core.models import fast_kernels as K
import fused_cp
spec = C.CONFIGS["cp4+h8"]; cfg = {k: (b, g, "rtn") for k, (b, g, m) in spec["cfg"].items()}
tts = load(os.environ["MODEL_DIR"]); configure(tts, "fast")
real.install(tts, cfg, {}, cp_prefill_gemv=True)
g = tts.model.fast_generator
text, lang, spk = TEXTS["medium"]
ids = tts._tokenize_texts([tts._build_assistant_text(text)])
kw = tts._merge_generate_kwargs(max_new_tokens=21); kw["min_new_tokens"] = 21
tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw)
fused_cp.install_fused(tts)
torch.manual_seed(0)
def rep(name, a, b):
    a = a.float().flatten(); b = b.float().flatten()
    print(f"{name:10s} maxabs {(a-b).abs().max().item():.4f}  ref_absmax {a.abs().max().item():.3f}  cos {torch.nn.functional.cosine_similarity(a,b,dim=0).item():.6f}", flush=True)
with torch.inference_mode():
    st = g._graph_state; stk = g.cp_stack; L = stk.layers[0]
    ckA = [c.clone() for c in st["cp_k"]]; vA = [c.clone() for c in st["cp_v"]]
    ckB = [c.clone() for c in st["cp_k"]]; vB = [c.clone() for c in st["cp_v"]]
    x2 = (torch.randn(1, 2, 1024, device="cuda") * 0.5).bfloat16()
    for ck, cv in ((ckA, vA), (ckB, vB)): stk.forward(x2, ck, cv, g._cp_seqlens[0], g._cp_pos_prefill)
    j = 1; x1 = (torch.randn(1, 1, 1024, device="cuda") * 0.5).bfloat16()
    g._fused_step(x1, j, ckB, vB)
    fb = g._fb
    pos = g._cp_pos[2]; cos = stk.cos[pos]; sin = stk.sin[pos]
    x = x1; h = K.rmsnorm(x, stk.layers[0].ln1, stk.eps)
    for i, L in enumerate(stk.layers):
        qkv = FG.F.linear(h, L.w_qkv); rep(f"L{i} qkv", qkv, fb["qkv"][i])
        q, k, v = qkv.split([2048, 1024, 1024], dim=-1)
        q = q.view(1, 1, 16, 128); k = k.view(1, 1, 8, 128); v = v.view(1, 1, 8, 128)
        q, k = K.qk_norm_rope(q, k, L.qn, L.kn, cos, sin, stk.eps)
        o = FG.flash_attn_with_kvcache(q, ckA[i], vA[i], k=k, v=v, cache_seqlens=g._cp_seqlens[2], causal=True, num_splits=1)
        rep(f"L{i} attn", o, fb["ao"][i])
        o = FG.F.linear(o.view(1, 1, 2048), L.w_o); rep(f"L{i} o", o, fb["od"][i])
        x, h = K.add_rmsnorm(x, o, L.ln2, stk.eps); rep(f"L{i} xb", x, fb["xb"][i])
        gu = FG.F.linear(h, L.w_gu); rep(f"L{i} gu", gu, fb["gu"][i])
        o = FG.F.linear(K.silu_mul(gu), L.w_down); rep(f"L{i} down", o, fb["dn"][i])
        nxt = stk.layers[i + 1].ln1 if i + 1 < 5 else stk.final_norm
        x, h = K.add_rmsnorm(x, o, nxt, stk.eps)
    rep("logits", FG.F.linear(h[:, -1], g.cp_heads[1]), fb["logits"])
