"""Hint-capable batch-1 packed GEMV (same kernel source as quant_lab/gemv.py, vendored read-only from quant_lab).
hint: 0 normal, 1 L2::evict_first, 2 L2::evict_last on weight+scale loads. Weights may live in a caller-owned arena."""
import ctypes as ct, functools, sys, os
from pathlib import Path
import torch

QL = Path(os.environ.get("QUANT_LAB", "/home/dev/quant_lab"))


def _check(s, op):
    if s: raise RuntimeError(f"{op} failed with status {s}")


@functools.lru_cache(None)
def load_kernel(device, k, group, hint):
    major, minor = torch.cuda.get_device_capability(device)
    win = sys.platform == "win32"; ver = torch.version.cuda.split(".")[0]
    driver = ct.CDLL("nvcuda.dll" if win else "libcuda.so.1")
    rtc = ct.CDLL(f"nvrtc64_{ver}0_0.dll" if win else f"libnvrtc.so.{ver}")
    src = (QL / "cp_load.cuh").read_bytes() + b"\n" + (QL / "cp_gemv.cu").read_bytes()
    prog = ct.c_void_p()
    _check(rtc.nvrtcCreateProgram(ct.byref(prog), src, b"cp_gemv.cu", 0, None, None), "create")
    opts = (ct.c_char_p * 4)(f"-DK={k}".encode(), f"--gpu-architecture=sm_{major}{minor}".encode(),
                             f"-DGROUP={group}".encode(), f"-DHINT={hint}".encode())
    size = ct.c_size_t()
    if rtc.nvrtcCompileProgram(prog, len(opts), opts):
        rtc.nvrtcGetProgramLogSize(prog, ct.byref(size)); log = ct.create_string_buffer(size.value)
        rtc.nvrtcGetProgramLog(prog, log); raise RuntimeError(log.value.decode(errors="replace"))
    _check(rtc.nvrtcGetCUBINSize(prog, ct.byref(size)), "size")
    cubin = ct.create_string_buffer(size.value); _check(rtc.nvrtcGetCUBIN(prog, cubin), "cubin")
    rtc.nvrtcDestroyProgram(ct.byref(prog))
    module, fn = ct.c_void_p(), ct.c_void_p()
    _check(driver.cuModuleLoadData(ct.byref(module), cubin), "load")
    _check(driver.cuModuleGetFunction(ct.byref(fn), module, b"cp_gemv"), "getfn")
    return driver, fn


class Gemv2:
    """q: uint8/int8 tensor (W4: [rows,k/2] packed, W8: [rows,k]); scale: fp32 ([rows,k/group] or [rows])."""

    def __init__(self, rows, k, group, q, scale, hint=0):
        self.rows, self.k, self.group, self.q, self.scale = rows, k, group, q, scale
        self.device = q.device
        self.set_hint(hint)

    def set_hint(self, hint):
        self.hint = hint
        with torch.cuda.device(self.device):
            self.driver, self.fn = load_kernel(self.device, self.k, self.group, hint)

    @property
    def nbytes(self):
        return self.q.numel() * self.q.element_size() + self.scale.numel() * 4

    def __call__(self, x, y=None):
        if y is None: y = x.new_empty((self.rows,))
        args = [ct.c_void_p(t.data_ptr()) for t in (x, self.q, self.scale, y)] + [ct.c_int(self.rows)]
        params = (ct.c_void_p * len(args))(*(ct.addressof(a) for a in args))
        with torch.cuda.device(self.device):
            stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
            _check(self.driver.cuLaunchKernel(self.fn, (self.rows + 3) // 4, 1, 1, 128, 1, 1, 0, stream, params, None), "launch")
        return y
