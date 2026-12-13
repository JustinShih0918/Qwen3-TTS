"""Run a quant_lab script with the kopt decode path. ALIAS_KOPT=a,b registers configs 'a+kopt', 'b+kopt' (same cfg) whose
real.install() is followed by kopt_cp.install(tts) with the KOPT_* switches from the environment; other configs are unchanged.
usage: KOPT_...=... ALIAS_KOPT=cp4+h8+T8 python kopt_run.py <quant_lab script> [args...]"""
import os, runpy, sys
import real, configs as C
import kopt_cp
_orig, KOPT_CFGS = real.install, set()

def install(tts, cfg, grams, *a, **k):
    n = _orig(tts, cfg, grams, *a, **k)
    if id(cfg) in KOPT_CFGS: kopt_cp.install(tts)
    return n

real.install = install
for base in filter(None, os.environ.get("ALIAS_KOPT", "").split(",")):
    spec = dict(C.CONFIGS[base]); spec["cfg"] = dict(spec["cfg"]); C.CONFIGS[base + "+kopt"] = spec; KOPT_CFGS.add(id(spec["cfg"]))
script = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(os.path.join(os.environ.get("QUANT_LAB", "/home/dev/quant_lab"), script), run_name="__main__")
