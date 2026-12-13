"""Layout-faithful CPU emulation of benchmarks/quant_lab/cp_gemv.cu and an fp64 reference.

The emulation walks the exact lane / iteration / nibble mapping of the CUDA kernel (one warp per row,
lane reads pack p = i + lane, nibble 2j/2j+1 <-> bf16 element 2j/2j+1 of the uint4 activation chunk),
but accumulates in fp64 so the comparison isolates *indexing / packing* bugs from rounding.
"""
from __future__ import annotations

import numpy as np
import torch


def pack_w4(codes: torch.Tensor) -> torch.Tensor:
    """Same packing as gemv.Gemv (offset-binary nibbles, even index in the low nibble)."""
    q = (codes + 8).to(torch.uint8)
    return (q[:, ::2] | (q[:, 1::2] << 4)).contiguous()


def ref_fp64(x_bf16: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, group: int) -> np.ndarray:
    n, k = codes.shape
    c = codes.double().numpy()
    s = scales.double().numpy()
    if group:
        w = (c.reshape(n, k // group, group) * s[:, :, None]).reshape(n, k)
    else:
        w = c * s.reshape(n, 1)
    return w @ x_bf16.double().numpy()


def emulate_cp_gemv(x_bf16: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor, group: int) -> np.ndarray:
    """Re-implements the kernel's addressing in numpy (fp64 math)."""
    k = x_bf16.numel()
    rows = packed.shape[0]
    xb = x_bf16.contiguous().view(torch.int16).numpy().astype(np.uint16).astype(np.uint32)   # raw bf16 bits
    x_u4 = xb.reshape(k // 8, 8)                    # uint4 chunk = 8 bf16; word j holds elements 2j (lo), 2j+1 (hi)
    words = (x_u4[:, 0::2] | (x_u4[:, 1::2] << 16)).astype(np.uint32)      # [k/8, 4]
    lo = (words << 16).view(np.float32).astype(np.float64)
    hi = (words & 0xFFFF0000).view(np.float32).astype(np.float64)
    if group:
        w_u32 = packed.contiguous().numpy().view(np.uint32).reshape(rows, k // 8)       # Pack = unsigned
    else:
        w_i2 = packed.contiguous().numpy().view(np.int32).reshape(rows, k // 8, 2)      # Pack = int2
    s = scales.double().numpy()
    out = np.zeros(rows)
    for row in range(rows):
        lane_acc = np.zeros(32)
        for i in range(0, k // 8, 32):
            for lane in range(32):
                p = i + lane
                if group:
                    q = int(w_u32[row, p])
                    partial = 0.0
                    sc = s[row, p // (group // 8)]
                    for j in range(4):
                        l = ((q >> (8 * j)) & 15) - 8
                        h = ((q >> (8 * j + 4)) & 15) - 8
                        partial += lo[p, j] * l + hi[p, j] * h
                    lane_acc[lane] += partial * sc
                else:
                    qx, qy = int(w_i2[row, p, 0]), int(w_i2[row, p, 1])
                    for j in range(4):
                        packed_word = qx if j < 2 else qy
                        shift = (j & 1) * 16
                        b0 = np.int8(np.uint8((packed_word >> shift) & 0xFF))
                        b1 = np.int8(np.uint8((packed_word >> (shift + 8)) & 0xFF))
                        lane_acc[lane] += lo[p, j] * float(b0) + hi[p, j] * float(b1)
        # __shfl_down_sync tree: lane 0 ends with the sum of all lanes
        acc = lane_acc.copy()
        for d in (16, 8, 4, 2, 1):
            acc[:32 - d] += acc[d:]
        out[row] = acc[0] if group else acc[0] * s[row]
    return out
