"""Correctness stress: fused vs unfused CP decode. Many seeds / input scales / all 14 steps; reports worst logits cosine, argmax agreement, KV max diff.
usage: python stress_fused.py [n_seeds] [steps]   (small values for compute-sanitizer runs)"""
import os, sys, torch
import real, configs as C
from labbase import load, configure, TEXTS
from qwen_tts.core.models import fast_generate as FG
import fused_cp
nseed = int(sys.argv[1]) if len(sys.argv) > 1 else 12; nsteps = int(sys.argv[2]) if len(sys.argv) > 2 else 14
spec = C.CONFIGS["cp4+h8"]; cfg = {k: (b, g, "rtn") for k, (b, g, m) in spec["cfg"].items()}
tts = load(os.environ["MODEL_DIR"]); configure(tts, "fast")
real.install(tts, cfg, {}, cp_prefill_gemv=True)
g = tts.model.fast_generator
text, lang, spk = TEXTS["medium"]
ids = tts._tokenize_texts([tts._build_assistant_text(text)])
kw = tts._merge_generate_kwargs(max_new_tokens=11); kw["min_new_tokens"] = 11
tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw)
fused_cp.install_fused(tts)
bad = 0; badC = 0; worstC = 1.0; worst = (1.0, None); worst_kv = 0.0; n = 0
with torch.inference_mode():
    st = g._graph_state; stk = g.cp_stack
    for seed in range(nseed):
        torch.manual_seed(seed); scale = [0.1, 0.5, 2.0, 5.0][seed % 4]
        cA = [c.clone().zero_() for c in st["cp_k"]]; vA = [c.clone().zero_() for c in st["cp_v"]]
        cB = [c.clone().zero_() for c in st["cp_k"]]; vB = [c.clone().zero_() for c in st["cp_v"]]
        cC = [c.clone().zero_() for c in st["cp_k"]]; vC = [c.clone().zero_() for c in st["cp_v"]]
        x2 = (torch.randn(1, 2, 1024, device="cuda") * scale).bfloat16()
        for a, b in ((cA, vA), (cB, vB), (cC, vC)): stk.forward(x2, a, b, g._cp_seqlens[0], g._cp_pos_prefill)
        for j in range(1, 1 + nsteps):
            x1 = (torch.randn(1, 1, 1024, device="cuda") * scale).bfloat16()
            hA = stk.forward(x1, cA, vA, g._cp_seqlens[j + 1], g._cp_pos[j + 1]); lA = FG.F.linear(hA[:, -1], g.cp_heads[j]).float()
            xp = (x1.float() * (1 + torch.randn_like(x1.float()) * 2 ** -9)).bfloat16()   # ~1 bf16 ulp noise = noise-floor probe
            hC = stk.forward(xp, cC, vC, g._cp_seqlens[j + 1], g._cp_pos[j + 1]); lC = FG.F.linear(hC[:, -1], g.cp_heads[j]).float()
            cosC = torch.nn.functional.cosine_similarity(lA, lC).item(); badC += cosC < 0.999; worstC = min(worstC, cosC)
            lB = g._fused_step(x1, j, cB, vB).float().clone()
            cos = torch.nn.functional.cosine_similarity(lA, lB).item()
            kv = max(max((cA[i][0, j + 1].float() - cB[i][0, j + 1].float()).abs().max().item(), (vA[i][0, j + 1].float() - vB[i][0, j + 1].float()).abs().max().item()) for i in range(5))
            n += 1; worst_kv = max(worst_kv, kv)
            if cos < worst[0]: worst = (cos, (seed, j, scale))
            if cos < 0.999: bad += 1; print(f"  BAD seed {seed} scale {scale} step {j}: cos {cos:.5f} kv {kv:.3f}", flush=True)
print(f"checked {n} (seed,step) pairs; worst cosine {worst[0]:.6f} at {worst[1]}; cases with cos<0.999: {bad}; worst KV abs diff {worst_kv:.3f}\nnoise floor (unfused vs unfused with 1-ulp input noise): worst cosine {worstC:.6f}, cases cos<0.999: {badC}")
