"""Patch Triton's CPU interpreter so fp32->bf16 casts round-to-nearest-even (GPU semantics) instead of truncating."""
import numpy as np
import triton.language as tl
from triton.runtime import interpreter as I

_orig = I.InterpreterBuilder.cast_impl

def _f32_to_bf16_rne(a):
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = ((u >> 16) & 1) + 0x7FFF
    out = ((u + r) >> 16).astype(np.uint16)
    nan = np.isnan(np.asarray(a, dtype=np.float32))
    out[nan] = 0x7FC0
    return out

def cast_impl(self, src, dst_type):
    if src.dtype.scalar == tl.float32 and dst_type.scalar == tl.bfloat16:
        return I.TensorHandle(_f32_to_bf16_rne(src.data), dst_type.scalar)
    return _orig(self, src, dst_type)

I.InterpreterBuilder.cast_impl = cast_impl
