"""batch_lab host side that needs no GPU: weight packers for the batched Tensor Core kernels, a lane-level CPU emulator of
tcb_gemv / tc8b_gemv / kvb_gemv (same register / fragment / epilogue index math as bserve.cu), and fp64 references.

Why an emulator: the cloud machine that wrote this code has no GPU. The emulator re-implements, in numpy-free torch on CPU,
exactly how each lane of the CUDA kernels decodes its packed words into mma A-fragments, which B-fragment words it reads from
the padded activation tile, how the PTX m16n8k16 fragments map to (row, token), and how lane_part / tile_store place the
partials. If any of those index maps is wrong, the emulated result differs from W @ x by O(1); fp32 rounding differences
are ~1e-6. It does not prove the CUDA code compiles to that behaviour (GPU tests in test_bserve_gpu.py do).
"""
from __future__ import annotations

import torch

# ---------------------------------------------------------------------------------------------------------------------
# packing
# ---------------------------------------------------------------------------------------------------------------------

def frag_pack_nibbles(nib: torch.Tensor) -> torch.Tensor:
    """nib: int [R, K] with values 0..15 -> int32 [R/16, K/64, 32 lanes, 4 k-steps] in the kopt tc_gemv fragment layout
    (word kk of lane l: nibble at bits 4r / 16+4r = low / high bf16 of A register r for k-step 4*grp+kk)."""
    R, K = nib.shape
    assert R % 16 == 0 and K % 64 == 0
    T, NG = R // 16, K // 64
    X = nib.to(torch.int64).view(T, 16, NG, 4, 16).permute(0, 2, 3, 1, 4)          # [T, grp, kk, row16, k16]
    l = torch.arange(32, device=nib.device)
    g, c = l // 4, 2 * (l % 4)
    rr = torch.stack([g, g + 8, g, g + 8], 1)
    cc = torch.stack([c, c, c + 8, c + 8], 1)                                         # [32, 4]
    e0, e1 = X[..., rr, cc], X[..., rr, cc + 1]                                       # [T, grp, kk, 32, 4]
    sh = 4 * torch.arange(4, dtype=torch.int64, device=nib.device)
    word = ((e0 << sh) | (e1 << (sh + 16))).sum(-1) & 0xFFFFFFFF                     # [T, grp, kk, 32]
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    return word.permute(0, 1, 3, 2).contiguous()                                      # [T, grp, 32, 4]


def unpack_w4(q: torch.Tensor) -> torch.Tensor:
    """quant_lab W4 packing (uint8 [R, K/2], byte b = k 2b low nibble, 2b+1 high nibble, stored code + 8) -> nibbles [R, K]."""
    q = q.to(torch.int32)
    return torch.stack([q & 15, q >> 4], -1).view(q.shape[0], -1)


def tc4_pack(q: torch.Tensor) -> torch.Tensor:
    """W4 g64 -> tcb_gemv layout (identical to kopt_cp._tc_pack)."""
    return frag_pack_nibbles(unpack_w4(q))


def w8_split(codes: torch.Tensor):
    """int8 codes v -> (h, l) nibbles with v = 16 * (h - 8) + l exactly (u = v + 128 = v ^ 0x80)."""
    u = codes.to(torch.int32) + 128
    return u >> 4, u & 15


def tc8_pack(codes: torch.Tensor) -> torch.Tensor:
    """W8 per-row int8 codes [R, K] -> tc8b_gemv layout int32 [R/16, K/64, 2 planes (hi, lo), 32, 4]."""
    h, l = w8_split(codes)
    return torch.stack([frag_pack_nibbles(h), frag_pack_nibbles(l)], 2).contiguous()


def interleave(q: torch.Tensor, rows: int, k: int, group: int) -> torch.Tensor:
    """kopt P1 interleaved layout (kv_gemv / kvb_gemv); same as kopt_cp._interleave."""
    upc = 4 if group else 2
    its = k // 8 // 32 // upc
    v = q.view(torch.int32 if group else torch.int64).view(rows, its, upc, 32)
    return v.permute(0, 1, 3, 2).contiguous()


def smem_bytes(bm: int, k: int) -> int:
    """dynamic shared memory of tcb / tc8b / kvb (activation tile, padded rows; the partials alias it)."""
    return max(bm * (k // 8 + 1) * 16, 8 * bm * 16 * 4)


# ---------------------------------------------------------------------------------------------------------------------
# reference math
# ---------------------------------------------------------------------------------------------------------------------

def dequant_w4(q, scale, group=64):
    codes = unpack_w4(q).double() - 8
    R, K = codes.shape
    return (codes.view(R, K // group, group) * scale.double().view(R, K // group, 1)).view(R, K)


def dequant_w8(codes, scale):
    return codes.double() * scale.double().view(-1, 1)


def bf16(x):
    return x.to(torch.bfloat16)


def prologue_ref(pro: int, x, r=None, nw=None, eps=1e-6):
    """Activation the GEMV multiplies (bf16 [BM, K]) with the kernels' rounding points (fast_kernels / kopt rounding)."""
    if pro == 0:
        return bf16(x)
    if pro == 1:
        s = x.float() if r is None else bf16(x.float() + r.float()).float()
        rstd = torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps)
        return bf16(bf16(s * rstd).float() * nw.float())
    K = x.shape[-1] // 2
    g, u = x[..., :K].float(), x[..., K:].float()
    return bf16(bf16(g / (1 + torch.exp(-g))).float() * u)


# ---------------------------------------------------------------------------------------------------------------------
# lane-level emulation (mirrors bserve.cu index math)
# ---------------------------------------------------------------------------------------------------------------------

def _deq4(word: int, off: int):
    """deq4: 4 A registers (low, high) element pairs from one fragment word: nibble at 4r / 16 + 4r minus off."""
    w = word & 0xFFFFFFFF
    return [(((w >> (4 * r)) & 15) - off, ((w >> (16 + 4 * r)) & 15) - off) for r in range(4)]


def _a_matrix(regs_by_lane):
    """PTX m16n8k16 A fragment (bf16, row-major) -> 16x16 matrix. regs_by_lane[l][r] = (low, high)."""
    A = torch.zeros(16, 16, dtype=torch.float64)
    for l in range(32):
        g, q = l // 4, l % 4
        for r, (lo, hi) in enumerate(regs_by_lane[l]):
            row = g + (8 if r in (1, 3) else 0)
            col = 2 * q + (8 if r in (2, 3) else 0)
            A[row, col], A[row, col + 1] = lo, hi
    return A


def _b_matrix(h32, bm, hrow4, nt, ks):
    """B fragment as bfrag() reads it: lane l -> column n = l/4 (token nt*8+n, 0 past BM), words ks*8 + q and +4."""
    B = torch.zeros(16, 8, dtype=torch.float64)
    for l in range(32):
        n, q = l // 4, l % 4
        m = nt * 8 + n
        if m >= bm:
            continue
        base = m * hrow4 + ks * 8 + q
        for word, krow in ((h32[base], 2 * q), (h32[base + 4], 2 * q + 8)):
            B[krow, n], B[krow + 1, n] = word[0], word[1]
    return B


def _c_lanes(D):
    """PTX C fragment: lane l holds (D[g][2q], D[g][2q+1], D[g+8][2q], D[g+8][2q+1])."""
    out = []
    for l in range(32):
        g, q = l // 4, l % 4
        out.append((D[g, 2 * q], D[g, 2 * q + 1], D[g + 8, 2 * q], D[g + 8, 2 * q + 1]))
    return out


def _tile_h32(act):
    """bf16 activations [BM, K] -> padded shared tile as a list of 32-bit words, each (low elem, high elem) as float."""
    bm, K = act.shape
    hrow4 = (K // 8 + 1) * 4
    a = act.float().double()
    words = [(0.0, 0.0)] * (bm * hrow4)
    for m in range(bm):
        for wi in range(K // 2):
            words[m * hrow4 + wi] = (a[m, 2 * wi].item(), a[m, 2 * wi + 1].item())
    return words, hrow4


def emulate_tc(packed: torch.Tensor, scale: torch.Tensor, act: torch.Tensor, fmt: str) -> torch.Tensor:
    """Emulate tcb_gemv (fmt 'w4') / tc8b_gemv (fmt 'w8') on bf16 activations act [BM, K] (already through the prologue).
    Returns fp64 [BM, rows] before the final bf16 rounding."""
    bm, K = act.shape
    NG = K // 64
    GPW = NG // 8
    NT = (bm + 7) // 8
    T = packed.shape[0]
    rows = T * 16
    pk = packed.cpu().to(torch.int64) & 0xFFFFFFFF
    h32, hrow4 = _tile_h32(act)
    y = torch.zeros(bm, rows, dtype=torch.float64)
    for tile in range(T):
        part = {}
        for warp in range(8):
            acc = [[[0.0] * 4 for _ in range(NT)] for _ in range(32)]           # [lane][nt][4]
            if fmt == "w8":
                ch = [[[0.0] * 4 for _ in range(NT)] for _ in range(32)]
                cl = [[[0.0] * 4 for _ in range(NT)] for _ in range(32)]
            for i in range(GPW):
                grp = warp * GPW + i
                c = [[[0.0] * 4 for _ in range(NT)] for _ in range(32)]
                for kk in range(4):
                    ks = grp * 4 + kk
                    if fmt == "w4":
                        A = _a_matrix([_deq4(int(pk[tile, grp, l, kk]), 8) for l in range(32)])
                        for nt in range(NT):
                            D = A @ _b_matrix(h32, bm, hrow4, nt, ks)
                            for l, cv in enumerate(_c_lanes(D)):
                                for e in range(4):
                                    c[l][nt][e] += cv[e]
                    else:
                        Ah = _a_matrix([_deq4(int(pk[tile, grp, 0, l, kk]), 8) for l in range(32)])
                        Al = _a_matrix([_deq4(int(pk[tile, grp, 1, l, kk]), 0) for l in range(32)])
                        for nt in range(NT):
                            Bm = _b_matrix(h32, bm, hrow4, nt, ks)
                            for l, (vh, vl) in enumerate(zip(_c_lanes(Ah @ Bm), _c_lanes(Al @ Bm))):
                                for e in range(4):
                                    ch[l][nt][e] += vh[e]; cl[l][nt][e] += vl[e]
                if fmt == "w4":
                    for l in range(32):
                        g = l // 4
                        s0 = float(scale[tile * 16 + g, grp]); s1 = float(scale[tile * 16 + g + 8, grp])
                        for nt in range(NT):
                            acc[l][nt][0] += c[l][nt][0] * s0; acc[l][nt][2] += c[l][nt][2] * s1
                            acc[l][nt][1] += c[l][nt][1] * s0; acc[l][nt][3] += c[l][nt][3] * s1
            if fmt == "w8":
                for l in range(32):
                    for nt in range(NT):
                        for e in range(4):
                            acc[l][nt][e] = 16.0 * ch[l][nt][e] + cl[l][nt][e]
            # lane_part
            for l in range(32):
                g, q = l // 4, l % 4
                for nt in range(NT):
                    m0, m1 = nt * 8 + 2 * q, nt * 8 + 2 * q + 1
                    if m0 < bm:
                        part[(warp, m0, g)] = acc[l][nt][0]; part[(warp, m0, g + 8)] = acc[l][nt][2]
                    if m1 < bm:
                        part[(warp, m1, g)] = acc[l][nt][1]; part[(warp, m1, g + 8)] = acc[l][nt][3]
        # tile_store
        for i in range(bm * 16):
            m, rr = i >> 4, i & 15
            s = sum(part[(k, m, rr)] for k in range(8))
            if fmt == "w8":
                s *= float(scale[tile * 16 + rr])
            y[m, tile * 16 + rr] = s
    return y


def emulate_kvb(ql: torch.Tensor, scale: torch.Tensor, act: torch.Tensor, group: int) -> torch.Tensor:
    """Emulate kvb_gemv's per-lane unit decode on the interleaved layout (int32 [R, ITS, 32, UPC] for W4,
    int64 [R, ITS, 32, UPC] for W8). Returns fp64 [BM, rows]."""
    bm, K = act.shape
    rows, its, _, upc = ql.shape
    a = act.float().double()
    y = torch.zeros(bm, rows, dtype=torch.float64)
    for row in range(rows):
        for m in range(bm):
            tot = 0.0
            for lane in range(32):
                acc = 0.0
                for c in range(its):
                    for u in range(upc):
                        unit = 32 * (upc * c + u) + lane
                        x8 = a[m, unit * 8:(unit + 1) * 8]
                        if group:
                            q = int(ql[row, c, lane, u]) & 0xFFFFFFFF
                            w = [((q >> (4 * e)) & 15) - 8 for e in range(8)]     # k order: byte j -> (lo, hi)
                            s = float(scale[row, (unit * 8) // group])
                            acc += s * sum(float(x8[e]) * w[e] for e in range(8))
                        else:
                            q = int(ql[row, c, lane, u]) & 0xFFFFFFFFFFFFFFFF
                            w = []
                            for e in range(8):
                                b = (q >> (8 * e)) & 255
                                w.append(b - 256 if b >= 128 else b)
                            acc += sum(float(x8[e]) * w[e] for e in range(8))
                tot += acc
            if not group:
                tot *= float(scale[row])
            y[m, row] = tot
    return y
