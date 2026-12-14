"""Compile every batch_lab kernel configuration with NVRTC for sm_89 (RTX 4090) and sm_120 (RTX 5070 Ti) without a GPU,
and collect ptxas resource usage (registers, spill stores/loads, static shared memory) for the configurations the serving
path launches.

usage: python compile_check.py [--nvrtc /path/libnvrtc.so] [--ptxas /path/ptxas] [--out results/compile_check.json] [--quick]
The source is quant_lab/cp_load.cuh + kopt_lab/kopt_cp.cu + batch_lab/bserve.cu, exactly as bserve.py builds it.
"""
import argparse, ctypes as ct, glob, itertools, json, os, re, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CU = ["quant_lab/cp_load.cuh", "kopt_lab/kopt_cp.cu", "batch_lab/bserve.cu"]


def source():
    return b"\n".join((ROOT / p).read_bytes() for p in CU)


def find_nvrtc():
    try:
        import torch
        return f"libnvrtc.so.{torch.version.cuda.split('.')[0]}"
    except Exception:
        pass
    c = sorted(glob.glob(os.path.join(sys.prefix, "lib/python*/site-packages/nvidia/**/libnvrtc.so*"), recursive=True))
    return c[-1] if c else "libnvrtc.so"


class Rtc:
    def __init__(self, lib):
        self.lib = ct.CDLL(lib)
        major, minor = ct.c_int(), ct.c_int()
        self.lib.nvrtcVersion(ct.byref(major), ct.byref(minor))
        self.version = f"{major.value}.{minor.value}"

    def compile(self, src, opts, want="cubin"):
        prog = ct.c_void_p()
        self.lib.nvrtcCreateProgram(ct.byref(prog), src, b"bserve.cu", 0, None, None)
        o = [s.encode() for s in opts]
        r = self.lib.nvrtcCompileProgram(prog, len(o), (ct.c_char_p * len(o))(*o))
        n = ct.c_size_t()
        self.lib.nvrtcGetProgramLogSize(prog, ct.byref(n))
        log = ct.create_string_buffer(n.value)
        self.lib.nvrtcGetProgramLog(prog, log)
        out = None
        if not r:
            if want == "ptx":
                self.lib.nvrtcGetPTXSize(prog, ct.byref(n)); buf = ct.create_string_buffer(n.value); self.lib.nvrtcGetPTX(prog, buf)
                out = buf.value
            else:
                self.lib.nvrtcGetCUBINSize(prog, ct.byref(n)); buf = ct.create_string_buffer(n.value); self.lib.nvrtcGetCUBIN(prog, buf)
                out = buf.raw
        self.lib.nvrtcDestroyProgram(ct.byref(prog))
        return r, log.value.decode(errors="replace"), out


def configs(quick=False):
    """(K, GROUP, PRO) shapes the serving path uses: CP W4 qkv/gu (1024, PRO 1), o (2048, PRO 0), down (3072, PRO 2);
    W8 Talker qkv/gu (1024, 1), o (2048, 0), down (3072, 2), heads (1024, 1)."""
    shapes = [(1024, 64, 1), (2048, 64, 0), (3072, 64, 2), (1024, 0, 1), (2048, 0, 0), (3072, 0, 2), (1024, 64, 0), (1024, 0, 0)]
    bms = (1, 2, 8, 16) if quick else (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16)
    for (k, g, pro), bm, pdl in itertools.product(shapes, bms, (0, 1)):
        yield dict(K=k, GROUP=g, PRO=pro, BM=bm, PDL=pdl)


KERNELS = ("tcb_gemv", "tc8b_gemv", "kvb_gemv", "cpb_attn", "cpb_attn_pre", "talkb_attn", "kb_sample")


def ptxas_info(ptxas, ptx, arch):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "k.ptx"; p.write_bytes(ptx)
        r = subprocess.run([ptxas, f"-arch={arch}", "-v", str(p), "-o", str(Path(d) / "k.cubin")], capture_output=True, text=True)
        txt = r.stdout + r.stderr
    info, cur = {}, None
    for line in txt.splitlines():
        m = re.search(r"Compiling entry function '(\w+)'", line)
        if m: cur = m.group(1); info[cur] = {}; continue
        if cur is None: continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m: info[cur].update(stack=int(m.group(1)), spill_st=int(m.group(2)), spill_ld=int(m.group(3)))
        m = re.search(r"Used (\d+) registers", line)
        if m: info[cur]["regs"] = int(m.group(1))
        m = re.search(r"(\d+) bytes smem", line)
        if m: info[cur]["smem_static"] = int(m.group(1))
    return {k: v for k, v in info.items() if k in KERNELS}, r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvrtc", default=None)
    ap.add_argument("--ptxas", default=None)
    ap.add_argument("--out", default=str(HERE / "results" / "compile_check.json"))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    rtc = Rtc(a.nvrtc or find_nvrtc())
    src = source()
    res = dict(nvrtc=rtc.version, time=time.strftime("%Y-%m-%d %H:%M:%S"), arches={}, ptxas={})
    for arch in ("sm_89", "sm_120"):
        bad, n, t0 = [], 0, time.time()
        for c in configs(a.quick):
            opts = [f"--gpu-architecture={arch}", "-DHINT=0"] + [f"-D{k}={v}" for k, v in c.items()]
            r, log, _ = rtc.compile(src, opts)
            n += 1
            if r:
                bad.append(dict(cfg=c, log=log[-600:]))
                print("FAIL", arch, c, log[-600:], flush=True)
        res["arches"][arch] = dict(configs=n, failures=len(bad), fail=bad, seconds=round(time.time() - t0, 1))
        print(f"{arch}: {n} configs, {len(bad)} failures ({time.time() - t0:.0f} s)", flush=True)
        if a.ptxas:
            for c in ([dict(K=1024, GROUP=64, PRO=1, BM=bm, PDL=1) for bm in (1, 8, 16)] +
                      [dict(K=3072, GROUP=64, PRO=2, BM=bm, PDL=1) for bm in (1, 8, 16)] +
                      [dict(K=2048, GROUP=0, PRO=0, BM=bm, PDL=1) for bm in (1, 8, 16)] +
                      [dict(K=3072, GROUP=0, PRO=2, BM=bm, PDL=1) for bm in (1, 8)]):
                opts = [f"--gpu-architecture=compute_{arch[3:]}", "-DHINT=0"] + [f"-D{k}={v}" for k, v in c.items()]
                r, log, ptx = rtc.compile(src, opts, want="ptx")
                if r:
                    print("PTX FAIL", c, log[-300:]); continue
                info, rc = ptxas_info(a.ptxas, ptx, arch)
                key = f"{arch} K{c['K']} G{c['GROUP']} PRO{c['PRO']} BM{c['BM']}"
                res["ptxas"][key] = info
                want = ("tcb_gemv", "kvb_gemv") if c["GROUP"] else ("tc8b_gemv", "kvb_gemv")
                print(key, {k: info.get(k) for k in want}, flush=True)
    Path(a.out).parent.mkdir(exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    sys.exit(1 if any(v["failures"] for v in res["arches"].values()) else 0)


if __name__ == "__main__":
    main()
