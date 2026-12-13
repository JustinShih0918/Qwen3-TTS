import os, sys, time, collections, torch
from torch.profiler import profile, ProfilerActivity
from torch.autograd import DeviceType
import real, configs as C
from labbase import load, configure, TEXTS
import fused_cp
mode = sys.argv[1]; FR = 150
spec = C.CONFIGS["cp4+h8+T8"]; cfg = {k: (b, g, "rtn") for k, (b, g, m) in spec["cfg"].items()}
tts = load(os.environ["MODEL_DIR"]); configure(tts, "fast")
real.install(tts, cfg, {}, cp_prefill_gemv=True)
if mode == "fused": fused_cp.install_fused(tts)
text, lang, spk = TEXTS["medium"]
ids = tts._tokenize_texts([tts._build_assistant_text(text)])
kw = tts._merge_generate_kwargs(max_new_tokens=FR + 1); kw["min_new_tokens"] = FR + 1
def run():
    torch.manual_seed(7); return tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw)
run(); run(); torch.cuda.synchronize()
t0 = time.perf_counter(); run(); torch.cuda.synchronize(); wall = time.perf_counter() - t0
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    run(); torch.cuda.synchronize()
ks = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
agg = collections.defaultdict(lambda: [0.0, 0])
for e in ks:
    n = e.name[:70]; a = agg[n]; a[0] += e.device_time; a[1] += 1
tot = sum(a[0] for a in agg.values())
print(f"[{mode}] wall {wall/FR*1000:.3f} ms/frame, GPU kernel sum {tot/1000/FR:.3f}, kernels/frame {len(ks)/FR:.0f}")
for n, a in sorted(agg.items(), key=lambda kv: -kv[1][0])[:14]:
    print(f"   {a[0]/1000/FR:6.3f} ms  {a[1]/FR:6.1f}/frame  avg {a[0]/a[1]:6.2f} us  {n}")
