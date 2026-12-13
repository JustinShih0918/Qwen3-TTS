"""Compile every kopt kernel configuration with NVRTC for sm_89 (RTX 4090) and sm_120 without a GPU. usage: python compile_check.py"""
import ctypes as ct, itertools, os, torch
from pathlib import Path
QL = Path(os.environ.get("QUANT_LAB", "/home/dev/quant_lab"))
rtc = ct.CDLL(f"libnvrtc.so.{torch.version.cuda.split('.')[0]}")
src = (QL / "cp_load.cuh").read_bytes() + b"\n" + (Path(__file__).parent / "kopt_cp.cu").read_bytes()
cfgs = []
for K, G in ((1024, 64), (2048, 64), (3072, 64), (1024, 0), (2048, 0), (3072, 0)):
    for PRO, PDL in itertools.product((0, 1, 2), (0, 1)):
        if PRO == 1 and K != 1024: continue
        cfgs.append(dict(K=K, GROUP=G, PRO=PRO, PDL=PDL, NW=8, SK=1, MT=1))
        if G: cfgs.append(dict(K=K, GROUP=G, PRO=PRO, PDL=PDL, NW=8, SK=1, MT=2))
cfgs.append(dict(K=1024, GROUP=0, CH=64, MAXSP=128, PDL=1, SV=2048))
bad = 0
for arch in ("sm_89", "sm_120"):
    for c in cfgs:
        prog = ct.c_void_p(); rtc.nvrtcCreateProgram(ct.byref(prog), src, b"kopt_cp.cu", 0, None, None)
        o = [f"--gpu-architecture={arch}".encode(), b"-DHINT=0"] + [f"-D{k}={v}".encode() for k, v in c.items()]
        r = rtc.nvrtcCompileProgram(prog, len(o), (ct.c_char_p * len(o))(*o))
        if r:
            n = ct.c_size_t(); rtc.nvrtcGetProgramLogSize(prog, ct.byref(n)); log = ct.create_string_buffer(n.value); rtc.nvrtcGetProgramLog(prog, log)
            print("FAIL", arch, c, log.value.decode()[-400:]); bad += 1
        rtc.nvrtcDestroyProgram(ct.byref(prog))
    print(arch, "configs", len(cfgs), "failures", bad)
