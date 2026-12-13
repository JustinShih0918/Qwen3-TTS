"""Compile every production kernel of cp_reuse_lab / kopt_lab / quant_lab for sm_80/86/89/90/120 with NVRTC (no GPU needed)
and report registers, spills, local memory and whether griddepcontrol made it into SASS.

usage: python tests/review/compile_matrix.py [--json out.json]
"""
import itertools, json, re, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from nvrtc_tools import compile_cubin, sass, ptxas_stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
LOAD = (ROOT / "benchmarks/quant_lab/cp_load.cuh").read_bytes() + b"\n"
SRC = {
    "quant_lab": LOAD + (ROOT / "benchmarks/quant_lab/cp_gemv.cu").read_bytes(),
    "fused": LOAD + (ROOT / "benchmarks/cp_reuse_lab/fused_cp.cu").read_bytes(),
    "kopt": LOAD + (ROOT / "benchmarks/kopt_lab/kopt_cp.cu").read_bytes(),
}


def configs():
    for K, G in ((1024, 0), (2048, 0), (3072, 0), (1024, 64), (2048, 64), (3072, 64)):
        yield "quant_lab", dict(K=K, GROUP=G, HINT=0)
        for PRO in (0, 1, 2):
            if PRO == 1 and K != 1024:
                continue
            yield "fused", dict(K=K, GROUP=G, PRO=PRO, HINT=0)
            for PDL in (0, 1):
                yield "kopt", dict(K=K, GROUP=G, PRO=PRO, NW=8, SK=1, PDL=PDL, HINT=0)
                if G:
                    yield "kopt", dict(K=K, GROUP=G, PRO=PRO, MT=1, PDL=PDL, HINT=0)
                    yield "kopt", dict(K=K, GROUP=G, PRO=PRO, MT=2, PDL=PDL, HINT=0)
    yield "fused", dict(K=1024, GROUP=0, NSPLIT=8, MAXCH=512, HINT=0)
    for PDL in (0, 1):
        yield "kopt", dict(K=1024, GROUP=0, NSPLIT=8, MAXCH=512, SV=2048, CH=64, MAXSP=128, PDL=PDL, HINT=0)


FUNC_RE = re.compile(r"Function properties for (\w+)\n.*?(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\n.*?Used (\d+) registers", re.S)


def per_function(log):
    out = {}
    for m in FUNC_RE.finditer(log):
        out[m.group(1)] = dict(stack=int(m.group(2)), spill_st=int(m.group(3)), spill_ld=int(m.group(4)), regs=int(m.group(5)))
    return out


def main():
    rows, fails = [], []
    for arch in (80, 86, 89, 90, 120):
        for lib, cfg in configs():
            opts = [f"-D{k}={v}" for k, v in cfg.items()]
            try:
                cub, log = compile_cubin(SRC[lib], arch, opts)
            except RuntimeError as e:
                fails.append((arch, lib, cfg, str(e)[-500:]))
                continue
            s = sass(cub)
            gdc = s.count("ACQBULK") + s.count("PREEXIT")   # SASS of griddepcontrol.wait / launch_dependents
            rows.append(dict(arch=arch, lib=lib, cfg=cfg, funcs=per_function(log), griddep_sass=gdc))
    worst = {}
    for r in rows:
        for fn, st in r["funcs"].items():
            key = (r["arch"], r["lib"], fn)
            w = worst.setdefault(key, dict(regs=0, spill=0, stack=0))
            w["regs"] = max(w["regs"], st["regs"]); w["spill"] = max(w["spill"], st["spill_st"] + st["spill_ld"]); w["stack"] = max(w["stack"], st["stack"])
    print(f"compiled {len(rows)} module configs, {len(fails)} failures")
    for f in fails:
        print("FAIL", f)
    print("arch lib       function            max_regs  max_spill_bytes  max_stack")
    for (arch, lib, fn), w in sorted(worst.items()):
        print(f"sm_{arch:<3} {lib:9s} {fn:20s} {w['regs']:8d} {w['spill']:16d} {w['stack']:10d}")
    pdl = {(r["arch"], r["cfg"].get("PDL")): 0 for r in rows if r["lib"] == "kopt"}
    for r in rows:
        if r["lib"] == "kopt":
            pdl[(r["arch"], r["cfg"].get("PDL"))] += r["griddep_sass"]
    print("griddepcontrol instructions in kopt SASS by (arch, PDL):", pdl)
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(dict(rows=rows, fails=fails), indent=1))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
