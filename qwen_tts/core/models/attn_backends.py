# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""Attention-with-KV-cache backends for the fast path that do not need flash-attn.

flash-attn's ``flash_attn_with_kvcache`` has no confirmed build for consumer RDNA4 GPUs (gfx1201,
e.g. RX 9070), so on ROCm the fast path uses one of these instead. They share flash-attn's
semantics: append the S new keys/values at offset ``cache_seqlens[b]`` of each sequence's static
cache, then let query i (absolute position ``cache_seqlens[b] + i``) attend causally to keys
``0 .. cache_seqlens[b] + i``. ``cache_seqlens`` is NOT advanced here (the caller does it).

Cache layout for these backends is head-major, ``[B, n_kv_heads, max_len, head_dim]``, so each
(sequence, kv head) is one contiguous run of keys: SDPA can consume it without a copy and the Triton
kernel reads it with unit stride. (flash-attn uses ``[B, max_len, n_kv_heads, head_dim]``.)

Everything is free of host synchronization and data-dependent shapes, so it can be captured in a
CUDA/HIP graph.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F


def append_kv(k_cache, v_cache, k, v, cache_seqlens):
    """Write k, v ([B, S, nkv, hd]) into head-major caches at positions cache_seqlens[b] + 0..S-1."""
    B, S, nkv, _ = k.shape
    dev = k.device
    pos = (cache_seqlens.long().view(B, 1) + torch.arange(S, device=dev).view(1, S)).view(B, 1, S)
    bidx = torch.arange(B, device=dev).view(B, 1, 1)
    hidx = torch.arange(nkv, device=dev).view(1, nkv, 1)
    # index shape broadcasts to [B, nkv, S]; values are [B, nkv, S, hd]
    k_cache.index_put_((bidx, hidx, pos), k.transpose(1, 2))
    v_cache.index_put_((bidx, hidx, pos), v.transpose(1, 2))


def attn_with_kvcache_sdpa(q, k_cache, v_cache, k, v, cache_seqlens):
    """Reference / fallback backend on top of ``F.scaled_dot_product_attention``.

    q: [B, S, nh, hd]; k, v: [B, S, nkv, hd]; caches: [B, nkv, L, hd]; cache_seqlens: int32 [B].
    Returns [B, S, nh, hd] (contiguous).

    It attends over the whole static cache (length L) with a mask, so it reads all L cached keys
    every step regardless of how many are valid: fine at batch 1, wasteful at large batch.
    """
    append_kv(k_cache, v_cache, k, v, cache_seqlens)
    B, S, nh, hd = q.shape
    nkv, L = k_cache.shape[1], k_cache.shape[2]
    g = nh // nkv
    # GQA without repeating K/V: query head h uses kv head h // g, so fold the g query heads that
    # share a kv head into the query-length dimension (row index = gi * S + i).
    qf = q.view(B, S, nkv, g, hd).permute(0, 2, 3, 1, 4).reshape(B, nkv, g * S, hd)
    qpos = cache_seqlens.long().view(B, 1, 1) + torch.arange(S, device=q.device).view(1, 1, S)
    qpos = qpos.expand(B, g, S).reshape(B, 1, g * S, 1)
    mask = torch.arange(L, device=q.device).view(1, 1, 1, L) <= qpos  # [B, 1, g*S, L]
    o = F.scaled_dot_product_attention(qf, k_cache, v_cache, attn_mask=mask)
    return o.view(B, nkv, g, S, hd).permute(0, 3, 1, 2, 4).reshape(B, S, nh, hd)


def attn_with_kvcache_ref(q, k_cache, v_cache, cache_seqlens_after):
    """Plain fp32 reference over already-appended head-major caches (for tests).
    cache_seqlens_after[b] = number of valid keys including the S new ones."""
    B, S, nh, hd = q.shape
    nkv = k_cache.shape[1]
    g = nh // nkv
    out = torch.empty(B, S, nh, hd, device=q.device, dtype=torch.float32)
    for b in range(B):
        n = int(cache_seqlens_after[b])
        kk = k_cache[b, :, :n].float().repeat_interleave(g, dim=0)  # [nh, n, hd]
        vv = v_cache[b, :, :n].float().repeat_interleave(g, dim=0)
        qq = q[b].float().transpose(0, 1)  # [nh, S, hd]
        s = qq @ kk.transpose(1, 2) / hd**0.5  # [nh, S, n]
        qpos = (n - S) + torch.arange(S, device=q.device).view(S, 1)
        s = s.masked_fill(torch.arange(n, device=q.device).view(1, n) > qpos, float("-inf"))
        out[b] = (s.softmax(-1) @ vv).transpose(0, 1)
    return out


# ----------------------------------------------------------------------------------------------
# Triton split-K decode attention ("flash-decoding") over the head-major static cache
# ----------------------------------------------------------------------------------------------
try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False

# A query block holds the G query heads that share one kv head times the S new positions
# (G*S rows). Above this many rows (prefill: once per request) the SDPA path is used instead.
_MAX_DECODE_ROWS = 64

if HAS_TRITON:

    @triton.jit
    def _ld_norm_rope(ptr, rows_off, ok, d, w_ptr, cos_ptr, sin_ptr, pos, eps, NORM: tl.constexpr,
                      HD: tl.constexpr):
        """Rows of head vectors at ptr + rows_off[:, None] + d; with NORM, per-head RMSNorm (weight w) then
        RoPE at position pos, with the rounding points of fast_kernels._qk_norm_rope_kernel:
        n = bf16(bf16(x * rstd) * w); out = bf16(bf16(n * cos) + bf16(rotate_half(n) * sin))."""
        x = tl.load(ptr + rows_off[:, None] + d[None, :], mask=ok[:, None], other=0.0)
        if NORM:
            HALF: tl.constexpr = HD // 2
            dt = x.dtype
            dp = (d + HALF) % HD                                   # partner index for rotate_half
            xf = x.to(tl.float32)
            xp = tl.load(ptr + rows_off[:, None] + dp[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            rstd = 1.0 / tl.sqrt(tl.sum(xf * xf, axis=1) / HD + eps)
            n = ((xf * rstd[:, None]).to(dt).to(tl.float32) * tl.load(w_ptr + d).to(tl.float32)[None, :])
            n = n.to(dt).to(tl.float32)
            npart = ((xp * rstd[:, None]).to(dt).to(tl.float32) * tl.load(w_ptr + dp).to(tl.float32)[None, :])
            npart = npart.to(dt).to(tl.float32)
            c = tl.load(cos_ptr + pos[:, None] * HD + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            sn = tl.load(sin_ptr + pos[:, None] * HD + d[None, :], mask=ok[:, None], other=0.0).to(tl.float32)
            sign = tl.where(d < HALF, -1.0, 1.0)
            out = (n * c).to(dt).to(tl.float32) + (sign[None, :] * npart * sn).to(dt).to(tl.float32)
            x = out.to(dt)
        return x

    @triton.jit
    def _decode_attn_kernel(q_ptr, kc_ptr, vc_ptr, kn_ptr, vn_ptr, seqlens_ptr, o_ptr, mbuf, lbuf, obuf,
                            s_qb, s_qs, s_qh, s_cb, s_ch, s_cn, s_ob, s_os, s_oh,
                            s_kb, s_ks, s_kh, s_vb, s_vs, s_vh,
                            S, NKV, sm_scale_log2, qw_ptr, kw_ptr, cos_ptr, sin_ptr, eps,
                            G: tl.constexpr, HD: tl.constexpr, BLOCK_M: tl.constexpr,
                            BLOCK_N: tl.constexpr, NSPLIT: tl.constexpr, SB: tl.constexpr,
                            QKNORM: tl.constexpr):
        """One program = (sequence b, kv head h, key split sp). Online softmax over this split's
        keys for all G*S query rows that read kv head h. NSPLIT == 1 writes the output directly;
        otherwise it writes (max, sum, unnormalized acc) partials for _combine_kernel.

        KV append fused as a tail step: the main loop reads only cached keys (< seqlen), then the
        S new keys are scored straight from the k/v inputs in one extra block (padded to SB), and
        split 0 writes them into the cache. No program reads a cache row written in the same
        launch. (Folding the new keys into every block's loads instead was 1.8x slower.)"""
        bh = tl.program_id(0)
        sp = tl.program_id(1)
        b = bh // NKV
        h = bh % NKV
        seqlen = tl.load(seqlens_ptr + b)
        n_valid = seqlen + S  # keys after the append
        r = tl.arange(0, BLOCK_M)
        gi = r // S
        i = r % S
        row_ok = r < G * S
        d = tl.arange(0, HD)
        # QKNORM: q / new k arrive raw from the qkv GEMV; q/k RMSNorm + RoPE run here (position = seqlen + row),
        # replacing the separate qk_norm_rope kernel and the cos/sin gathers
        q = _ld_norm_rope(q_ptr, b * s_qb + i * s_qs + (h * G + gi) * s_qh, row_ok, d, qw_ptr, cos_ptr, sin_ptr,
                          seqlen + i, eps, QKNORM, HD)
        # this split's key range [start, end), BLOCK_N-aligned; trailing splits may be empty
        chunk = tl.cdiv(tl.cdiv(n_valid, NSPLIT), BLOCK_N) * BLOCK_N
        start = sp * chunk
        end = tl.minimum(start + chunk, n_valid)
        qpos = seqlen + i  # causal limit: row i sees keys 0..seqlen+i
        m_i = tl.full([BLOCK_M], -1e30, tl.float32)  # finite init: fully masked blocks give p = 0, not NaN
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, HD], tl.float32)
        base = b * s_cb + h * s_ch
        end_old = tl.minimum(end, seqlen)
        for n0 in range(start, end_old, BLOCK_N):
            n = n0 + tl.arange(0, BLOCK_N)
            kv_ok = n < end_old
            k = tl.load(kc_ptr + base + n[:, None] * s_cn + d[None, :], mask=kv_ok[:, None], other=0.0)
            s = tl.dot(q, tl.trans(k)) * sm_scale_log2  # log2 domain
            s = tl.where((n[None, :] <= qpos[:, None]) & kv_ok[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            v = tl.load(vc_ptr + base + n[:, None] * s_cn + d[None, :], mask=kv_ok[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m_i = m_new
        # tail: the S new keys (positions seqlen .. seqlen+S-1) that fall in [start, end)
        if (seqlen < end) & (seqlen + S > start):
            si = tl.arange(0, SB)
            pos = seqlen + si
            ok = (si < S) & (pos >= start) & (pos < end)
            kn = _ld_norm_rope(kn_ptr, b * s_kb + si * s_ks + h * s_kh, ok, d, kw_ptr, cos_ptr, sin_ptr, pos, eps,
                               QKNORM, HD)
            vn = tl.load(vn_ptr + b * s_vb + si[:, None] * s_vs + h * s_vh + d[None, :], mask=ok[:, None], other=0.0)
            s = tl.dot(q, tl.trans(kn)) * sm_scale_log2
            s = tl.where(ok[None, :] & (si[None, :] <= i[:, None]), s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(vn.dtype), vn)
            m_i = m_new
        if sp == 0:
            si = tl.arange(0, SB)
            ok = si < S
            kn = _ld_norm_rope(kn_ptr, b * s_kb + si * s_ks + h * s_kh, ok, d, kw_ptr, cos_ptr, sin_ptr, seqlen + si,
                               eps, QKNORM, HD)
            vn = tl.load(vn_ptr + b * s_vb + si[:, None] * s_vs + h * s_vh + d[None, :], mask=ok[:, None], other=0.0)
            dst = b * s_cb + h * s_ch + (seqlen + si)[:, None] * s_cn + d[None, :]
            tl.store(kc_ptr + dst, kn, mask=ok[:, None])
            tl.store(vc_ptr + dst, vn, mask=ok[:, None])
        if NSPLIT == 1:
            out = acc / l_i[:, None]
            tl.store(o_ptr + b * s_ob + i[:, None] * s_os + (h * G + gi)[:, None] * s_oh + d[None, :],
                     out.to(o_ptr.dtype.element_ty), mask=row_ok[:, None])
        else:
            pbase = (bh * NSPLIT + sp) * BLOCK_M
            tl.store(mbuf + pbase + r, m_i)
            tl.store(lbuf + pbase + r, l_i)
            tl.store(obuf + (pbase + r)[:, None] * HD + d[None, :], acc)

    @triton.jit
    def _combine_kernel(mbuf, lbuf, obuf, o_ptr, s_ob, s_os, s_oh, S, NKV,
                        G: tl.constexpr, HD: tl.constexpr, BLOCK_M: tl.constexpr, NSPLIT: tl.constexpr):
        """Merge the NSPLIT partial softmaxes of one (b, h). Grid (B*nkv,)."""
        bh = tl.program_id(0)
        b = bh // NKV
        h = bh % NKV
        r = tl.arange(0, BLOCK_M)
        d = tl.arange(0, HD)
        M = tl.full([BLOCK_M], -1e30, tl.float32)
        L = tl.zeros([BLOCK_M], tl.float32)
        O = tl.zeros([BLOCK_M, HD], tl.float32)
        for sp in range(NSPLIT):
            pbase = (bh * NSPLIT + sp) * BLOCK_M
            m = tl.load(mbuf + pbase + r)
            l = tl.load(lbuf + pbase + r)
            o = tl.load(obuf + (pbase + r)[:, None] * HD + d[None, :])
            m_new = tl.maximum(M, m)
            a = tl.exp2(M - m_new)
            c = tl.exp2(m - m_new)
            L = L * a + l * c
            O = O * a[:, None] + o * c[:, None]
            M = m_new
        gi = r // S
        i = r % S
        out = O / L[:, None]
        tl.store(o_ptr + b * s_ob + i[:, None] * s_os + (h * G + gi)[:, None] * s_oh + d[None, :],
                 out.to(o_ptr.dtype.element_ty), mask=(r < G * S)[:, None])

    def _num_splits(L):
        env = os.environ.get("QWEN_TTS_ATTN_SPLITS")
        if env:
            return max(1, int(env))
        # depends only on the static capacity L, so a captured graph stays valid as the cache fills
        if not TUNED:
            return 1 if L <= 128 else min(16, triton.cdiv(L, 256))
        return 1 if L <= 128 else min(16, triton.cdiv(L, 128))

    # Launch config by static cache capacity (graph-safe). Swept on the RX 9070 under graph replay
    # (benchmarks/sweep_attn_config.py): the code predictor's 17-slot cache runs best with small key blocks
    # and 8 warps (CP pass 16.0 -> 7.3 us, first pass 11.1 -> 7.1 us), the talker's 2304-slot cache with 32-key
    # blocks, 2 warps and 16 splits (23.5 -> 18.5 us at 300 keys, 32.3 -> 20.4 us at 1500). QWEN_TTS_ATTN_TUNED=0
    # restores the earlier single config (BLOCK_N 64, 4 warps, cdiv(L, 256) splits).
    TUNED = os.environ.get("QWEN_TTS_ATTN_TUNED", "1") != "0"

    def _launch_cfg(L):
        """(BLOCK_N, num_warps) for a cache of capacity L."""
        if not TUNED:
            return 64, 4
        return (16, 8) if L <= 128 else (32, 2)

    def decode_fusable(q, k):
        """attn_with_kvcache_triton runs its own kernel (not the sdpa fallback) for these shapes."""
        return (q.shape[2] // k.shape[2]) * q.shape[1] <= _MAX_DECODE_ROWS

    def attn_with_kvcache_triton(q, k_cache, v_cache, k, v, cache_seqlens, qk_norm=None):
        """Same contract as attn_with_kvcache_sdpa, but reads only the valid part of each cache.

        qk_norm = (q_norm_w, k_norm_w, cos_table, sin_table, eps): q and k are raw (un-normed, un-rotated) and the
        kernel applies per-head RMSNorm + RoPE at position cache_seqlens[b] + i itself (decode only: the caller
        guarantees positions == cache_seqlens + arange(S); requires decode_fusable)."""
        B, S, nh, hd = q.shape
        nkv, L = k_cache.shape[1], k_cache.shape[2]
        G = nh // nkv
        if G * S > _MAX_DECODE_ROWS:
            assert qk_norm is None, "fused q/k norm needs the decode kernel (decode_fusable)"
            return attn_with_kvcache_sdpa(q, k_cache, v_cache, k, v, cache_seqlens)
        assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
        assert k_cache.is_contiguous() and v_cache.is_contiguous()
        o = torch.empty(B, S, nh, hd, device=q.device, dtype=q.dtype)
        BLOCK_M = max(16, triton.next_power_of_2(G * S))
        nsplit = _num_splits(L)
        if nsplit > 1:
            mbuf = torch.empty(B * nkv * nsplit * BLOCK_M, device=q.device, dtype=torch.float32)
            lbuf = torch.empty_like(mbuf)
            obuf = torch.empty(B * nkv * nsplit * BLOCK_M * hd, device=q.device, dtype=torch.float32)
        else:
            mbuf = lbuf = obuf = o  # unused
        sm_scale_log2 = (1.0 / hd**0.5) * 1.4426950408889634
        qw, kw, cos_t, sin_t, eps = qk_norm if qk_norm is not None else (q, q, q, q, 0.0)
        block_n, warps = _launch_cfg(L)
        _decode_attn_kernel[(B * nkv, nsplit)](
            q, k_cache, v_cache, k, v, cache_seqlens, o, mbuf, lbuf, obuf,
            q.stride(0), q.stride(1), q.stride(2),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            o.stride(0), o.stride(1), o.stride(2),
            k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
            S, nkv, sm_scale_log2, qw, kw, cos_t, sin_t, eps,
            G=G, HD=hd, BLOCK_M=BLOCK_M, BLOCK_N=block_n, NSPLIT=nsplit, SB=max(16, triton.next_power_of_2(S)),
            QKNORM=qk_norm is not None, num_warps=warps,
        )
        if nsplit > 1:
            _combine_kernel[(B * nkv,)](
                mbuf, lbuf, obuf, o, o.stride(0), o.stride(1), o.stride(2), S, nkv,
                G=G, HD=hd, BLOCK_M=BLOCK_M, NSPLIT=nsplit, num_warps=4,
            )
        return o
else:  # pragma: no cover
    attn_with_kvcache_triton = None
    decode_fusable = None
