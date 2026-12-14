"""Positive control for the compute-sanitizer --kernel-name filters: which kernels does the san_driver workload really launch, and how
often? A 0-error sanitizer log proves nothing for a kernel that was never launched (or whose name the filter does not match; the tool
does not complain about an empty match). Run this on the same mode as sanitizer_windowed.sh and compare the counts.
usage: python kernel_census.py [mode]    (default: koptT with all switches, PDL=1; SAN_FRAMES default 3)"""
import os, sys, json
import torch
from torch.profiler import profile, ProfilerActivity
from common import load, install_mode, gen_args, run, save, ALL_KOPT

FILTERS = ["kv_gemv", "kv_gemv2", "tc_gemv", "cp_attn", "cp_attn_pre", "attn_split", "k_sample", "k_add_rmsnorm", "cp_gemv", "cp_gemv_p"]
mode = sys.argv[1] if len(sys.argv) > 1 else f"koptT:{ALL_KOPT}"
FR = int(os.environ.get("SAN_FRAMES", 3))
tts = load(os.environ["MODEL_DIR"])
install_mode(tts, mode, backend="fast-eager-triton")
args = gen_args(tts, FR, "short")
run(tts, args, seed=1)                                   # warm (compile, state build)
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    run(tts, args, seed=1)
names = {}
for e in prof.events():
    if e.device_type == torch.autograd.DeviceType.CUDA:
        names[e.name] = names.get(e.name, 0) + 1
res = {}
for f in FILTERS:
    hit = {n: c for n, c in names.items() if f in n}                       # same substring semantics as --kernel-name kns=
    res[f] = dict(launches=sum(hit.values()), distinct_names=len(hit), examples=sorted(hit, key=hit.get, reverse=True)[:3])
    print(f"{f:16s} launches={res[f]['launches']:6d} names={res[f]['distinct_names']:3d} {'<-- NEVER LAUNCHED: its sanitizer 0 errors is vacuous' if not hit else ''}")
print("most frequent kernels:"); [print(f"  {c:6d} {n[:110]}") for n, c in sorted(names.items(), key=lambda x: -x[1])[:12]]
save("kernel_census", dict(mode=mode, frames=FR, filters=res, top=dict(sorted(names.items(), key=lambda x: -x[1])[:40])))
