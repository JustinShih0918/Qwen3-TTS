"""Real CP (quant_lab shim, W4g64 stack + W8 heads, prefill GEMV) captured as its own CUDA graph.
cold = replayed after a 450 MB streaming read (Talker emulation); warm = back-to-back. Reports time; with --ncu runs profiler range."""
import sys, os, statistics, torch
import real, configs as C
from labbase import load, configure, TEXTS
from qwen_tts.core.models.fast_generate import SamplingCfg
ncu = "--ncu" in sys.argv
name = "cp4+h8+T8"; spec = C.CONFIGS[name]
cfg = {k: (b, g, "rtn") for k, (b, g, m) in spec["cfg"].items()}
tts = load(os.environ["MODEL_DIR"]); configure(tts, "fast")
real.install(tts, cfg, {}, cp_prefill_gemv=True)
g = tts.model.fast_generator
text, lang, spk = TEXTS["medium"]
ids = tts._tokenize_texts([tts._build_assistant_text(text)])
kw = tts._merge_generate_kwargs(max_new_tokens=41); kw["min_new_tokens"] = 41
tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw)
torch.set_grad_enabled(False); _im = torch.inference_mode(); _im.__enter__()
st = g._graph_state; sc = SamplingCfg(*st["cfg_key"])
st["tok"].fill_(5); st["past_hidden"].normal_()
s = torch.cuda.Stream()
with torch.cuda.stream(s):
    for _ in range(2): g._code_predictor(st["past_hidden"], st["tok"], st["cp_k"], st["cp_v"], sc)
torch.cuda.synchronize()
gcp = torch.cuda.CUDAGraph()
with torch.cuda.graph(gcp, stream=s):
    g._code_predictor(st["past_hidden"], st["tok"], st["cp_k"], st["cp_v"], sc)
big = torch.randint(0, 100, (450 * 2**20,), dtype=torch.uint8, device="cuda")
gfl = torch.cuda.CUDAGraph()
with torch.cuda.graph(gfl, stream=s):
    big.view(torch.int32).sum()
for _ in range(5): gfl.replay(); gcp.replay()
torch.cuda.synchronize()
if ncu:
    with torch.cuda.profiler.profile():
        if os.environ.get("NODE") == "1":
            for _ in range(3): gcp.replay()
            torch.cuda.synchronize(); sys.exit()
        for _ in range(6): gfl.replay(); gcp.replay()      # cold: flush then CP
        for _ in range(6): gcp.replay()                    # warm
        torch.cuda.synchronize()
    print("profiled"); sys.exit()
ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
cold, warm = [], []
for _ in range(100):
    gfl.replay(); ev[0].record(); gcp.replay(); ev[1].record(); torch.cuda.synchronize(); cold.append(ev[0].elapsed_time(ev[1]))
for _ in range(100):
    ev[0].record(); gcp.replay(); ev[1].record(); torch.cuda.synchronize(); warm.append(ev[0].elapsed_time(ev[1]))
print(f"CP graph time: cold(after 450MB stream) {statistics.median(cold):.3f} ms, warm {statistics.median(warm):.3f} ms")
