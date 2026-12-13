"""torch.profiler kernel-time breakdown per generated frame + D2D bandwidth, for lab configs (CUDA Graph path)."""
import json, os, sys, time, collections
import torch
from torch.profiler import profile, ProfilerActivity
from torch.autograd import DeviceType
import real, configs as C
from labbase import load, configure, TEXTS
from qlab import meta

names = sys.argv[1:]
FR = 150
tts = load(os.environ["MODEL_DIR"])
text, lang, spk = TEXTS["medium"]
ids = tts._tokenize_texts([tts._build_assistant_text(text)])
kw = tts._merge_generate_kwargs(max_new_tokens=FR + 1); kw["min_new_tokens"] = FR + 1
def run():
    torch.manual_seed(7)
    return tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw)

# achievable DRAM bandwidth (D2D copy of 1 GiB)
a = torch.empty(2**29, dtype=torch.bfloat16, device="cuda"); b = torch.empty_like(a)
for _ in range(3): b.copy_(a)
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(10): b.copy_(a)
torch.cuda.synchronize(); dt = (time.perf_counter() - t) / 10
bw = 2 * a.numel() * 2 / dt / 1e9
del a, b
print(f"D2D copy bandwidth: {bw:.0f} GB/s", flush=True)

def family(k):
    kl = k.lower()
    if "cp_gemv" in kl: return "packed GEMV (W4/W8)"
    if "flash" in kl: return "flash-attn"
    if any(x in kl for x in ("gemv", "gemm", "cutlass", "xmma", "cublas", "nvjet")): return "cuBLAS GEMM/GEMV (BF16)"
    if "topk" in kl or "sample" in kl or "sort" in kl or "radix" in kl: return "sampling/top-k"
    if "triton" in kl or kl.startswith("_") or "kernel" in kl and ("rms" in kl or "rope" in kl or "silu" in kl): return "triton fused (norm/rope/silu)"
    if "memcpy" in kl or "copy" in kl or "memset" in kl: return "copy/memset"
    return "other elementwise"

res = {}
for name in names:
    spec = C.CONFIGS[name]
    real.uninstall(); configure(tts, "fast")
    cfg = {k: (b_, g_, "rtn") for k, (b_, g_, m_) in spec["cfg"].items()}
    real.install(tts, cfg, {}, cp_prefill_gemv=spec.get("cp_prefill_gemv", False), qstore=C.load_qstore(spec))
    run(); run(); torch.cuda.synchronize()
    t0 = time.perf_counter(); run(); torch.cuda.synchronize(); wall = time.perf_counter() - t0
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        run(); torch.cuda.synchronize()
    ks = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
    tot = sum(e.device_time for e in ks)
    fam = collections.defaultdict(lambda: [0.0, 0])
    for e in ks:
        f = fam[family(e.name)]; f[0] += e.device_time; f[1] += 1
    res[name] = dict(frames=FR, wall_ms_per_frame=wall / FR * 1000, gpu_kernel_ms_per_frame=tot / 1000 / FR,
                     kernels_per_frame=len(ks) / FR,
                     families={k: dict(ms_per_frame=v[0] / 1000 / FR, pct=v[0] / tot * 100, kernels_per_frame=v[1] / FR) for k, v in sorted(fam.items(), key=lambda kv: -kv[1][0])})
    print(f"{name}: wall {wall/FR*1000:.3f} ms/frame, GPU kernel sum {tot/1000/FR:.3f}, kernels/frame {len(ks)/FR:.0f}", flush=True)
    for k, v in res[name]["families"].items(): print(f"   {k:30s} {v['ms_per_frame']:.3f} ms ({v['pct']:.1f}%) {v['kernels_per_frame']:.0f}/frame", flush=True)
json.dump(dict(meta=meta(), d2d_GBps=bw, results=res), open(os.environ.get("PROF_OUT", "results/prof_lab.json"), "w"), indent=1)
