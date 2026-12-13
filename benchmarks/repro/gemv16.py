"""post_install hook `gemv16:install_all` — BF16 weights through a custom batch-1 GEMV (gemv16.cu).

Attribution ablation for the quantization results: the quantized configs replace cuBLAS with a custom GEMV *and*
reduce the bytes per weight. Running the unquantized weights through a kernel of the same structure tells how much
of the speed-up comes from the kernel / launch path and how much from the bit width. Also routes the CP 2-token
prefill through two GEMVs, as `cp_prefill_gemv=True` does for the quantized configs.
Every weight already handled by the quant shim keeps its packed GEMV; only the remaining BF16 decode weights move.
"""
import ctypes as ct
import functools
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _check(status, op):
    if status:
        raise RuntimeError(f"{op} failed with status {status}")


def compile_cubin(k, arch):
    """NVRTC compile (no GPU needed); returns cubin bytes. Separate so tests can run it on a CPU machine."""
    import sys
    ver = torch.version.cuda.split(".")[0] if torch.version.cuda else "12"
    rtc = ct.CDLL(f"nvrtc64_{ver}0_0.dll" if sys.platform == "win32" else f"libnvrtc.so.{ver}")
    src = (HERE / "gemv16.cu").read_bytes()
    prog = ct.c_void_p()
    _check(rtc.nvrtcCreateProgram(ct.byref(prog), src, b"gemv16.cu", 0, None, None), "create")
    try:
        opts = (ct.c_char_p * 2)(f"-DK={k}".encode(), f"--gpu-architecture={arch}".encode())
        size = ct.c_size_t()
        if rtc.nvrtcCompileProgram(prog, 2, opts):
            rtc.nvrtcGetProgramLogSize(prog, ct.byref(size))
            log = ct.create_string_buffer(size.value)
            rtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        _check(rtc.nvrtcGetCUBINSize(prog, ct.byref(size)), "size")
        cubin = ct.create_string_buffer(size.value)
        _check(rtc.nvrtcGetCUBIN(prog, cubin), "cubin")
        return cubin.raw
    finally:
        rtc.nvrtcDestroyProgram(ct.byref(prog))


@functools.lru_cache(None)
def _load(device, k):
    import sys
    major, minor = torch.cuda.get_device_capability(device)
    cubin = compile_cubin(k, f"sm_{major}{minor}")
    driver = ct.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    module, fn = ct.c_void_p(), ct.c_void_p()
    buf = ct.create_string_buffer(cubin, len(cubin))
    _check(driver.cuModuleLoadData(ct.byref(module), buf), "load")
    _check(driver.cuModuleGetFunction(ct.byref(fn), module, b"gemv16"), "getfn")
    return driver, fn, buf


class Gemv16:
    def __init__(self, w):
        assert w.dtype == torch.bfloat16 and w.dim() == 2 and w.is_contiguous()
        self.rows, self.k = w.shape
        assert self.k % 256 == 0, self.k
        self.w = w                                  # no copy: same weight tensor the baseline reads
        self.device = w.device
        with torch.cuda.device(self.device):
            self.driver, self.fn, self._keep = _load(self.device, self.k)

    def __call__(self, x):
        assert x.dtype == torch.bfloat16 and x.numel() == self.k and x.is_contiguous() and x.data_ptr() % 16 == 0
        y = x.new_empty((self.rows,))
        args = [ct.c_void_p(t.data_ptr()) for t in (x, self.w, y)] + [ct.c_int(self.rows)]
        params = (ct.c_void_p * len(args))(*(ct.addressof(a) for a in args))
        with torch.cuda.device(self.device):
            stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
            _check(self.driver.cuLaunchKernel(self.fn, (self.rows + 3) // 4, 1, 1, 128, 1, 1, 0, stream, params, None),
                   "launch")
        return y


def install_all(tts, cp_prefill=True):
    import real
    from qwen_tts.core.models import fast_generate as FG
    g = tts.model.fast_generator
    shim = FG.F if isinstance(FG.F, real._Shim) else real._Shim({}, set())
    n = 0
    weights = []
    for tag, stack in (("t", g.talker_stack), ("c", g.cp_stack)):
        for L in stack.layers:
            for nm in ("qkv", "o", "gu", "down"):
                weights.append((tag, getattr(L, "w_" + nm)))
    weights.append(("h", g.codec_head))
    weights += [("h", h) for h in g.cp_heads]
    for tag, w in weights:
        if id(w) in shim.ops:
            continue
        shim.ops[id(w)] = Gemv16(w.contiguous() if not w.is_contiguous() else w)
        if tag == "c" and cp_prefill:
            shim.prefill.add(id(w))
        n += 1
    FG.F = shim
    return n
