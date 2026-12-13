import os, sys, torch
import real, configs as C
from labbase import load, configure, TEXTS
from qwen_tts.core.models import fast_generate as FG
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
with torch.inference_mode():
    st = g._graph_state; stk = g.cp_stack
    ckA = [c.clone() for c in st["cp_k"]]; vA = [c.clone() for c in st["cp_v"]]
    ckB = [c.clone() for c in st["cp_k"]]; vB = [c.clone() for c in st["cp_v"]]
    x2 = (torch.randn(1, 2, 1024, device="cuda") * 0.5).bfloat16()
    for ck, cv in ((ckA, vA), (ckB, vB)): stk.forward(x2, ck, cv, g._cp_seqlens[0], g._cp_pos_prefill)
    worst = 0
    print('x2 sum', x2.float().sum().item())
    for j in range(1, 6):
        x1 = (torch.randn(1, 1, 1024, device="cuda") * 0.5).bfloat16()
        hA = stk.forward(x1, ckA, vA, g._cp_seqlens[j + 1], g._cp_pos[j + 1]); lA = FG.F.linear(hA[:, -1], g.cp_heads[j]).float()
        print('x1 sum', x1.float().sum().item(), 'hA absmax', hA.abs().max().item())
        lB = g._fused_step(x1, j, ckB, vB).float().clone()
        d = (lA - lB).abs().max().item(); cos = torch.nn.functional.cosine_similarity(lA, lB).item()
        kd = max((ckA[i][0, j + 1] .float() - ckB[i][0, j + 1].float()).abs().max().item() for i in range(5))
        vd = max((vA[i][0, j + 1].float() - vB[i][0, j + 1].float()).abs().max().item() for i in range(5))
        print(f"step {j}: logits maxabs diff {d:.4f} (ref range {lA.abs().max().item():.2f}) cos {cos:.6f} argmax {int(lA.argmax())==int(lB.argmax())} kdiff {kd:.4f} vdiff {vd:.4f}", flush=True)
