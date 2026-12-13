"""Run a quant_lab script with the fused CP decode path switched on.
  FUSED_CP=1            -> every real.install() is followed by fused_cp.install_fused()
  ALIAS_FUSED=a,b       -> also register configs 'a+fused', 'b+fused' (same cfg, fused) next to 'a', 'b'
Default (neither set) leaves behaviour unchanged. usage: python fused_run.py <quant_lab script> [args...]"""
import os, runpy, sys
import real, configs as C
import fused_cp
_orig, FUSED_CFGS, FUSEDT_CFGS = real.install, set(), set()

def install(tts, cfg, grams, *a, **k):
    n = _orig(tts, cfg, grams, *a, **k)
    if os.environ.get("FUSED_CP") == "1" or id(cfg) in FUSED_CFGS or id(cfg) in FUSEDT_CFGS:
        fused_cp.install_fused(tts)
        if os.environ.get("FUSED_TALKER") == "1" or id(cfg) in FUSEDT_CFGS: fused_cp.install_fused_talker(tts)
    return n

real.install = install
for base in filter(None, os.environ.get("ALIAS_FUSED", "").split(",")):
    spec = dict(C.CONFIGS[base]); spec["cfg"] = dict(spec["cfg"]); C.CONFIGS[base + "+fused"] = spec; FUSED_CFGS.add(id(spec["cfg"]))
for base in filter(None, os.environ.get("ALIAS_FUSEDT", "").split(",")):
    spec = dict(C.CONFIGS[base]); spec["cfg"] = dict(spec["cfg"]); C.CONFIGS[base + "+fusedT"] = spec; FUSEDT_CFGS.add(id(spec["cfg"]))
script = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(os.path.join(os.environ.get("QUANT_LAB", "/home/dev/quant_lab"), script), run_name="__main__")
