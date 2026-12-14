"""Offline (no GPU needed) NVRTC compile + SASS inspection helpers for the review tests.

Uses libnvrtc from the CUDA pip wheels (nvidia-cuda-nvrtc) and cuobjdump/nvdisasm shipped with Triton.
Everything here runs on a CPU-only machine; it proves a kernel *compiles* for an arch and lets us read
register / spill counts and the actual load widths in SASS. It does not prove the kernel is correct.
"""
from __future__ import annotations

import ctypes as ct
import glob
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def _find(pattern_list):
    import site
    roots = site.getsitepackages() + [site.getusersitepackages()]
    for root in roots:
        for pat in pattern_list:
            hits = sorted(glob.glob(os.path.join(root, pat)))
            if hits:
                return hits[-1]
    return None


def nvrtc_lib():
    path = os.environ.get("NVRTC_LIB") or _find(["nvidia/cu13/lib/libnvrtc.so.13", "nvidia/cuda_nvrtc/lib/libnvrtc.so.12"])
    if path is None:
        raise FileNotFoundError("libnvrtc not found; pip install nvidia-cuda-nvrtc (or set NVRTC_LIB)")
    return ct.CDLL(path)


def tool(name):
    p = shutil.which(name) or _find([f"triton/backends/nvidia/bin/{name}"])
    if p is None:
        raise FileNotFoundError(name)
    return p


def compile_cubin(src: bytes, arch: int, opts=()):
    """Returns (cubin bytes, compile log str)."""
    rtc = nvrtc_lib()
    prog = ct.c_void_p()
    st = rtc.nvrtcCreateProgram(ct.byref(prog), src, b"k.cu", 0, None, None)
    assert st == 0, st
    try:
        all_opts = [f"--gpu-architecture=sm_{arch}".encode(), b"-Xptxas", b"-v", *[o.encode() for o in opts]]
        arr = (ct.c_char_p * len(all_opts))(*all_opts)
        rc = rtc.nvrtcCompileProgram(prog, len(all_opts), arr)
        size = ct.c_size_t()
        rtc.nvrtcGetProgramLogSize(prog, ct.byref(size))
        log = ct.create_string_buffer(size.value)
        rtc.nvrtcGetProgramLog(prog, log)
        log = log.value.decode(errors="replace")
        if rc:
            raise RuntimeError(f"NVRTC failed for sm_{arch}:\n{log}")
        rtc.nvrtcGetCUBINSize(prog, ct.byref(size))
        cubin = ct.create_string_buffer(size.value)
        assert rtc.nvrtcGetCUBIN(prog, cubin) == 0
        return cubin.raw, log
    finally:
        rtc.nvrtcDestroyProgram(ct.byref(prog))


def sass(cubin: bytes) -> str:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "k.cubin"
        f.write_bytes(cubin)
        return subprocess.run([tool("cuobjdump"), "-sass", str(f)], capture_output=True, text=True, check=True).stdout


def ptxas_stats(log: str):
    """Parse 'Used N registers' and spill stores/loads from an -Xptxas -v log."""
    regs = re.findall(r"Used (\d+) registers", log)
    spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
    return dict(registers=int(regs[-1]) if regs else None,
                spill_store=int(spills[-1][0]) if spills else None,
                spill_load=int(spills[-1][1]) if spills else None)


def load_widths(sass_text: str):
    """Count global loads by width, e.g. {'LDG.E.128': 4, 'LDG.E': 4}."""
    out = {}
    for m in re.finditer(r"\b(LDG(?:\.[A-Z0-9_:]+)*)\b", sass_text):
        out[m.group(1)] = out.get(m.group(1), 0) + 1
    return out
