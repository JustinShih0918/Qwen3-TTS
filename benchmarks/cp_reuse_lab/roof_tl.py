"""Kernel timeline (Kineto) of graph replays: per-frame busy/idle + per-category time. FUSED=0/1/2"""
import os, json, collections, torch
import real, configs as C
from labbase import load, configure, TEXTS
import fused_cp
from torch.profiler import profile, ProfilerActivity
name = "cp4+h8+T8"; spec = C.CONFIGS[name]; cfg = {k: (b, g, "rtn") for k, (b, g, m) in spec["cfg"].items()}
tts = load(os.environ["MODEL_DIR"]); configure(tts, "fast")
real.install(tts, cfg, {}, cp_prefill_gemv=spec.get("cp_prefill_gemv", False))
F = int(os.environ.get("FUSED", "2"))
if F >= 1: fused_cp.install_fused(tts)
if F >= 2: fused_cp.install_fused_talker(tts)
text, lang, spk = TEXTS["medium"]
ids = tts._tokenize_texts([tts._build_assistant_text(text)])
kw = tts._merge_generate_kwargs(max_new_tokens=121); kw["min_new_tokens"] = 121
def run():
    torch.manual_seed(0); return tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw)
run(); run(); torch.cuda.synchronize()
SKIP, N = 40, 20; cnt = [0]; orig = torch.cuda.CUDAGraph.replay; prof = profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU])
marks = []
def replay(self):
    i = cnt[0]; cnt[0] += 1
    if i == SKIP: torch.cuda.synchronize(); prof.start()
    orig(self)
    if i == SKIP + N - 1: torch.cuda.synchronize(); prof.stop()
torch.cuda.CUDAGraph.replay = replay
run()
ks = sorted([(e["ts"], e["dur"], e["name"]) for e in json.loads(open((prof.export_chrome_trace("/tmp/t.json"), "/tmp/t.json")[1]).read())["traceEvents"] if e.get("cat") == "kernel"])
t0, t1 = ks[0][0], max(a + b for a, b, _ in ks)
busy = sum(b for _, b, _ in ks)
# merge-union busy (kernels in a graph are serialized, so union == sum unless overlap)
u = 0; end = -1
for a, b, _ in ks:
    s, e = a, a + b
    if e > end: u += e - max(s, end); end = e
frames = N
def cat(n):
    if "cp_gemv" in n: return "GEMV(packed)"
    if "flash" in n: return "attention(flash)"
    if "cp_attn" in n or "attn_split" in n: return "attention(fused CUDA)"
    if "sample" in n: return "sampling"
    if "rmsnorm" in n or "qk_norm" in n or "silu" in n: return "norm/rope/silu"
    return "other"
d = collections.defaultdict(lambda: [0, 0.0])
for _, b, n in ks: c = cat(n); d[c][0] += 1; d[c][1] += b
print(f"FUSED={F} replays {frames}  wall/frame {(t1 - t0) / frames / 1000:.3f} ms  kernel-union/frame {u / frames / 1000:.3f} ms  idle {100 * (1 - u / (t1 - t0)):.1f}%  kernels/frame {len(ks) / frames:.0f}")
for c, (n, t) in sorted(d.items(), key=lambda x: -x[1][1]): print(f"  {c:24s} {n / frames:7.1f}/frame  {t / frames / 1000:.3f} ms  avg {t / n:.2f} us")
# gap histogram
gaps = [ks[i + 1][0] - (ks[i][0] + ks[i][1]) for i in range(len(ks) - 1)]
gaps = [g for g in gaps if g < 200]
print("median gap us", sorted(gaps)[len(gaps) // 2], "mean", sum(gaps) / len(gaps), "sum/frame ms", sum(gaps) / frames / 1000)
