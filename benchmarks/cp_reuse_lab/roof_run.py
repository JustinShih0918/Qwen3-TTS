"""Profile only graph replays of the fused decode step (B=1). env: FUSED=0/1/2 (0 none, 1 CP, 2 CP+Talker), SKIP replays, N replays profiled."""
import os, sys, torch
import real, configs as C
from labbase import load, configure, TEXTS
import fused_cp
name = "cp4+h8+T8"; spec = C.CONFIGS[name]; cfg = {k: (b, g, "rtn") for k, (b, g, m) in spec["cfg"].items()}
tts = load(os.environ["MODEL_DIR"]); configure(tts, "fast")
real.install(tts, cfg, {}, cp_prefill_gemv=spec.get("cp_prefill_gemv", False))
F = int(os.environ.get("FUSED", "2"))
if F >= 1: fused_cp.install_fused(tts)
if F >= 2: fused_cp.install_fused_talker(tts)
SKIP, N = int(os.environ.get("SKIP", "40")), int(os.environ.get("N", "2")); cnt = [0]
orig = torch.cuda.CUDAGraph.replay; cu = torch.cuda.cudart()
def replay(self):
    i = cnt[0]; cnt[0] += 1
    if i == SKIP: torch.cuda.synchronize(); cu.cudaProfilerStart()
    orig(self)
    if i == SKIP + N - 1: torch.cuda.synchronize(); cu.cudaProfilerStop()
torch.cuda.CUDAGraph.replay = replay
text, lang, spk = TEXTS["medium"]
ids = tts._tokenize_texts([tts._build_assistant_text(text)])
kw = tts._merge_generate_kwargs(max_new_tokens=120); kw["min_new_tokens"] = 120
torch.manual_seed(0)
tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw)
print("replays", cnt[0], flush=True)
