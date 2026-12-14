"""Lab-local packed batch-1 GEMV (W8 per-row / W4 grouped), vendored kernel source from the Codex experiment branch
(cp_gemv.cu + cp_load.cuh, commit ae79028 + local L2-hint edits; sha256 in VENDORED.sha256). Independent of qwen_tts internals:
the lab hooks it in through the F.linear shim in real.py, so it runs on the team's unmodified fast_generate (100ee98)."""
import ctypes as ct, functools, sys
from pathlib import Path
import torch


def _check(status, op):
    if status:
        raise RuntimeError(f"{op} failed with status {status}")


@functools.lru_cache(None)
def _load(device, k, group):
    major, minor = torch.cuda.get_device_capability(device)
    win = sys.platform == "win32"
    ver = torch.version.cuda.split(".")[0]
    driver = ct.CDLL("nvcuda.dll" if win else "libcuda.so.1")
    rtc = ct.CDLL(f"nvrtc64_{ver}0_0.dll" if win else f"libnvrtc.so.{ver}")
    here = Path(__file__).parent
    src = (here / "cp_load.cuh").read_bytes() + b"\n" + (here / "cp_gemv.cu").read_bytes()
    prog = ct.c_void_p()
    _check(rtc.nvrtcCreateProgram(ct.byref(prog), src, b"cp_gemv.cu", 0, None, None), "create")
    try:
        opts = (ct.c_char_p * 4)(f"-DK={k}".encode(), f"--gpu-architecture=sm_{major}{minor}".encode(),
                                 f"-DGROUP={group}".encode(), b"-DHINT=0")
        size = ct.c_size_t()
        if rtc.nvrtcCompileProgram(prog, len(opts), opts):
            rtc.nvrtcGetProgramLogSize(prog, ct.byref(size))
            log = ct.create_string_buffer(size.value); rtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        _check(rtc.nvrtcGetCUBINSize(prog, ct.byref(size)), "size")
        cubin = ct.create_string_buffer(size.value); _check(rtc.nvrtcGetCUBIN(prog, cubin), "cubin")
    finally:
        rtc.nvrtcDestroyProgram(ct.byref(prog))
    module, fn = ct.c_void_p(), ct.c_void_p()
    _check(driver.cuModuleLoadData(ct.byref(module), cubin), "load")
    _check(driver.cuModuleGetFunction(ct.byref(fn), module, b"cp_gemv"), "getfn")
    return driver, fn


class Gemv:
    """codes: int8 [N,K] symmetric (|q|<=7 for W4, <=127 for W8); scales: fp32 [N,K/group] (W4) or [N] (W8)."""

    def __init__(self, codes, scales, group):
        self.rows, self.k = codes.shape
        assert self.k in (1024, 2048, 3072), self.k
        self.device = codes.device
        self.group = group                                   # 0 = int8 per-row
        # Review guards: a W4 code outside [-8, 7] spills into the neighbouring nibble after the +8 offset
        # (silent wrong answer); the kernel reads int2 / uint32 / fp32 vectors, so storage must be aligned.
        if group:
            assert int(codes.min()) >= -8 and int(codes.max()) <= 7, "W4 codes must be in [-8, 7]"
        assert codes.data_ptr() % 8 == 0 and scales.data_ptr() % 4 == 0, "misaligned packed weights"
        if group:
            q = (codes + 8).to(torch.uint8)
            self.q = (q[:, ::2] | (q[:, 1::2] << 4)).contiguous()
        else:
            self.q = codes.contiguous()
        self.scale = scales.float().contiguous()
        with torch.cuda.device(self.device):
            self.driver, self.fn = _load(self.device, self.k, group)

    def __call__(self, x):
        assert x.dtype == torch.bfloat16 and x.numel() == self.k and x.is_contiguous() and x.data_ptr() % 16 == 0
        y = x.new_empty((self.rows,))
        args = [ct.c_void_p(t.data_ptr()) for t in (x, self.q, self.scale, y)] + [ct.c_int(self.rows)]
        params = (ct.c_void_p * len(args))(*(ct.addressof(a) for a in args))
        with torch.cuda.device(self.device):
            stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
            _check(self.driver.cuLaunchKernel(self.fn, (self.rows + 3) // 4, 1, 1, 128, 1, 1, 0, stream, params, None), "launch")
        return y
