"""Full per-kernel profile of a lab config (CUDA Graph, B=1, medium text, 150 frames) with a CP/Talker/other split.
variant=full: normal; variant=nocp: code predictor replaced by a shape-preserving constant (so full - nocp = CP).
usage: python prof_full.py <config> <variant:full|nocp> [fused]   -> results/prof_full_<config>_<variant>.json"""
import json, os, sys, time, collections, torch
from torch.profiler import profile, ProfilerActivity
from torch.autograd import DeviceType
QL = "/home/dev/quant_lab"; HERE = os.getcwd()
name, variant = sys.argv[1], sys.argv[2]; fused = "fused" in sys.argv[3:]; FR = 150
import real, configs as C
from labbase import load, configure, TEXTS
os.chdir(QL); spec = C.CONFIGS[name]; qs = C.load_qstore(spec); os.chdir(HERE)
tts = load(os.environ["MODEL_DIR"]); configure(tts, "fast")
cfg = {k: (b, g, m if m.startswith("qad") else "rtn") for k, (b, g, m) in spec["cfg"].items()}   # traffic is quantizer-independent; only QAD codes come from the qstore
real.install(tts, cfg, {}, cp_prefill_gemv=spec.get("cp_prefill_gemv", False), qstore=qs)
g = tts.model.fast_generator
if fused:
    import fused_cp; fused_cp.install_fused(tts)
if variant == "nocp":
    def fake(past_hidden, tok0, cp_k, cp_v, cfg_):
        B = tok0.shape[0]
        return (torch.zeros(B, g.G - 1, dtype=torch.long, device=tok0.device), past_hidden.clone())
    g._code_predictor = fake
text, lang, spk = TEXTS["medium"]
ids = tts._tokenize_texts([tts._build_assistant_text(text)])
kw = tts._merge_generate_kwargs(max_new_tokens=FR + 1); kw["min_new_tokens"] = FR + 1
FRAMES = []
def run():
    torch.manual_seed(7); r = tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw); FRAMES.append(int(r[0][0].shape[0])); return r
run(); run(); torch.cuda.synchronize()
t0 = time.perf_counter(); run(); torch.cuda.synchronize(); wall = time.perf_counter() - t0
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    run(); torch.cuda.synchronize()
FR = FRAMES[-1]   # actual generated frames of the profiled run (may differ from the requested count)
ks = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
agg = collections.defaultdict(lambda: [0.0, 0])
for e in ks:
    n = e.name[:90]; a = agg[n]; a[0] += e.device_time; a[1] += 1
tot = sum(a[0] for a in agg.values())
out = dict(config=name, variant=variant, fused=fused, frames=FR, wall_ms_per_frame=wall / FRAMES[-2] * 1000, kernel_ms_per_frame=tot / 1000 / FR, kernels_per_frame=len(ks) / FR,
           kernels={n: dict(ms=a[0] / 1000 / FR, per_frame=a[1] / FR, avg_us=a[0] / a[1]) for n, a in sorted(agg.items(), key=lambda kv: -kv[1][0])})
json.dump(out, open(f"{HERE}/results/prof_full_{name.replace('+','_')}_{variant}{'_fused' if fused else ''}.json", "w"), indent=1)
print(f"[{name} {variant} fused={fused}] frames {FR} wall {wall/FRAMES[-2]*1000:.3f} kernel-sum {tot/1000/FR:.3f} kernels/frame {len(ks)/FR:.0f}")
