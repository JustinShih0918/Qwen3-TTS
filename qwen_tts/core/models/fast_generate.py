# coding=utf-8
# SPDX-License-Identifier: Apache-2.0
"""Fast autoregressive generation path for the Qwen3-TTS talker + code predictor.

Why this exists
---------------
The reference path (HF ``GenerationMixin.generate``) is CPU/launch bound at small batch sizes:
for every 80 ms audio frame it runs the 28-layer talker once and then calls a *full*
``code_predictor.generate()`` (15 autoregressive steps of a 5-layer transformer). Profiling the
0.6B model on an RTX 4090 showed ~7.7k kernel launches and ~140 host syncs per frame with the GPU
idle most of the time.

This module replaces that with:
  1. A hand-written decode loop (no HF generate / logits-processor / DynamicCache overhead).
  2. Static, pre-allocated KV caches stored *unpadded* per sequence and updated in place by
     ``flash_attn_with_kvcache`` (one kernel: KV append + attention).
  3. Fused projection weights: q/k/v -> one GEMM, gate/up -> one GEMM (original nn.Linear
     parameters are re-pointed to views of the fused tensors, so no extra memory).
  4. Device-side sampling (repetition penalty, min-new-tokens, suppress, temperature, top-k,
     top-p, exponential-race sampling) with no host synchronization.
  5. CUDA Graph capture of one full frame step (code predictor 15 steps + talker 1 step +
     sampling) so a frame is a single ``graph.replay()``.
  6. Optional Triton kernels for RMSNorm / fused add+RMSNorm / q,k-norm+RoPE / SiLU*mul
     (see ``fast_kernels.py``).

The sampling semantics follow HF's processor order: repetition_penalty -> min_new_tokens ->
suppress_tokens -> temperature -> top_k -> top_p -> sample.
"""
from __future__ import annotations

import math
import os
import warnings
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F

try:
    from flash_attn import flash_attn_with_kvcache
except Exception:  # pragma: no cover
    flash_attn_with_kvcache = None

from . import attn_backends as A
from . import fast_kernels as K
from . import gemv_kernels as GK

# QWEN_TTS_FUSE_QK=1 runs q/k norm + RoPE inside the Triton decode attention kernel. Off by default: on the RX 9070
# the fused kernel was slower (+14..19 us/call: the norm/RoPE load chains run serially in only B*nkv programs, and the
# kernel spills at 256 VGPRs) than the separate qk_norm_rope kernel it replaces (~3.4 us); e2e +0.7 ms/frame.
FUSE_QK = os.environ.get("QWEN_TTS_FUSE_QK", "0") == "1"

# Attention backend: "flash" (flash-attn, NVIDIA), "sdpa" (torch SDPA over the static cache) or
# "triton" (our split-K decode kernel). Default: flash if installed, else triton, else sdpa.
# Override with QWEN_TTS_ATTN=flash|sdpa|triton.
ATTN_BACKENDS = ("flash", "triton", "sdpa")


def _default_gemv_backend():
    """"torch" (F.linear) or "triton" (gemv_kernels: batch-1/skinny GEMM). Override: QWEN_TTS_GEMV."""
    import os

    want = os.environ.get("QWEN_TTS_GEMV")
    if want:
        if want not in ("torch", "triton"):
            raise ValueError(f"QWEN_TTS_GEMV must be torch or triton, got {want!r}")
        return want
    # ROCm's F.linear reaches only 160-460 GB/s on batch-1 decode shapes on an RX 9070 (Triton GEMV:
    # 440-570 GB/s). On CUDA, cuBLAS GEMV is already near peak, so keep it there.
    return "triton" if (getattr(torch.version, "hip", None) and GK.HAS_TRITON) else "torch"


def _default_attn_backend():
    import os

    want = os.environ.get("QWEN_TTS_ATTN")
    if want:
        if want not in ATTN_BACKENDS:
            raise ValueError(f"QWEN_TTS_ATTN must be one of {ATTN_BACKENDS}, got {want!r}")
        return want
    if flash_attn_with_kvcache is not None:
        return "flash"
    if K.HAS_TRITON and getattr(A, "attn_with_kvcache_triton", None) is not None:
        return "triton"
    return "sdpa"


# ----------------------------------------------------------------------------------------------
# Weight packing
# ----------------------------------------------------------------------------------------------
@dataclass
class _LayerW:
    w_qkv: torch.Tensor
    w_o: torch.Tensor
    w_gu: torch.Tensor
    w_down: torch.Tensor
    ln1: torch.Tensor
    ln2: torch.Tensor
    qn: torch.Tensor
    kn: torch.Tensor


def _fuse_linear_weights(linears: List[torch.nn.Linear]) -> torch.Tensor:
    """Concatenate Linear weights along the output dim and re-point each Linear to a view.

    After this, the HF modules still work (they see views) but there is a single contiguous weight
    that we can hit with one GEMM.
    """
    w = torch.cat([l.weight.data for l in linears], dim=0).contiguous()
    off = 0
    for l in linears:
        n = l.weight.shape[0]
        l.weight.data = w[off : off + n]
        off += n
    return w


def _pack_layers(layers) -> List[_LayerW]:
    out = []
    for layer in layers:
        a, m = layer.self_attn, layer.mlp
        assert a.q_proj.bias is None and a.k_proj.bias is None, "attention_bias not supported in fast path"
        out.append(
            _LayerW(
                w_qkv=_fuse_linear_weights([a.q_proj, a.k_proj, a.v_proj]),
                w_o=a.o_proj.weight.data,
                w_gu=_fuse_linear_weights([m.gate_proj, m.up_proj]),
                w_down=m.down_proj.weight.data,
                ln1=layer.input_layernorm.weight.data,
                ln2=layer.post_attention_layernorm.weight.data,
                qn=a.q_norm.weight.data,
                kn=a.k_norm.weight.data,
            )
        )
    return out


def _rope_table(inv_freq: torch.Tensor, max_pos: int, dtype, device):
    # Same arithmetic as the HF rotary modules: fp32 (inv_freq x pos), cat, cos/sin, cast.
    pos = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq.float().to(device)[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


# ----------------------------------------------------------------------------------------------
# Transformer stack (shared by talker and code predictor)
# ----------------------------------------------------------------------------------------------
class _Stack:
    def __init__(self, layers, final_norm, cfg, eps, inv_freq, max_pos, use_triton, num_splits=0, attn="flash",
                 linear=F.linear):
        self.layers = _pack_layers(layers)
        self.attn = attn
        self.linear = linear
        # flash-attn split-KV: 0 = heuristic. For the code predictor the cache holds <= 17 tokens, so
        # splitting only adds a combine kernel; force 1 there.
        self.num_splits = num_splits
        self.final_norm = final_norm.weight.data
        self.nh = cfg.num_attention_heads
        self.nkv = cfg.num_key_value_heads
        self.hd = cfg.head_dim
        self.eps = eps
        self.use_triton = use_triton
        dev = self.final_norm.device
        dt = self.final_norm.dtype
        self.cos, self.sin = _rope_table(inv_freq, max_pos, dt, dev)

    # ops (torch reference vs triton) ------------------------------------------------------------
    def _rmsnorm(self, x, w):
        if self.use_triton:
            return K.rmsnorm(x, w, self.eps)
        return K.rmsnorm_ref(x, w, self.eps)

    def _add_rmsnorm(self, x, r, w):
        """returns (x + r, rmsnorm(x + r))"""
        if self.use_triton:
            return K.add_rmsnorm(x, r, w, self.eps)
        return K.add_rmsnorm_ref(x, r, w, self.eps)

    def _qk_norm_rope(self, q, k, qn, kn, cos, sin):
        if self.use_triton:
            return K.qk_norm_rope(q, k, qn, kn, cos, sin, self.eps)
        return K.qk_norm_rope_ref(q, k, qn, kn, cos, sin, self.eps)

    def _gate_up_act(self, h, w_gu):
        """silu(gate) * up. Batch-1 rows with the Triton GEMV get the fused kernel (one graph node), and so
        do the code predictor's 2 prefill rows when gate_up is quantized (the packed kernel takes 2 rows)."""
        if self.linear is GK.linear and self.use_triton and (
                (h.numel() == h.shape[-1] and GK.MAX_ROWS >= 1) or GK.quant_applies(h, w_gu)):
            return GK.gemv_silu_mul(h, w_gu).view(*h.shape[:-1], w_gu.shape[0] // 2)
        return self._silu_mul(self.linear(h, w_gu))

    def _norm_linear(self, x, r, nw, w, silu=False):
        """(s, y): s = x + r (x when r is None), y = linear(rmsnorm(s) * nw, w) (silu(gate) * up when
        ``silu``). Where GK.norm_fusable picks it (packed weight, QWEN_TTS_FUSE_NORM policy) the add + RMSNorm
        runs in the GEMV's prologue (one kernel instead of two); otherwise it is the separate add_rmsnorm /
        rmsnorm kernel followed by the GEMV."""
        if self.linear is GK.linear and self.use_triton and GK.norm_fusable(x, w, silu):
            y, s = GK.qgemv_norm(x, r, nw, self.eps, GK.quant_of(w), silu=silu)
            return s, y.view(*x.shape[:-1], y.shape[-1])
        if r is None:
            s, h = x, self._rmsnorm(x, nw)
        else:
            s, h = self._add_rmsnorm(x, r, nw)
        return s, (self._gate_up_act(h, w) if silu else self.linear(h, w))

    def _silu_mul(self, gu):
        if self.use_triton:
            return K.silu_mul(gu)
        g, u = gu.chunk(2, dim=-1)
        return F.silu(g) * u

    # forward ---------------------------------------------------------------------------------
    def forward(self, x, k_caches, v_caches, cache_seqlens, positions, decode_pos=False, rope=None):
        """x: [B, S, H] (bf16). positions: [B, S] long. Appends S new tokens to the caches at
        offset cache_seqlens (int32 [B]) and attends causally over cache[:seqlen+S].
        Returns final-normed hidden [B, S, H]. Does NOT advance cache_seqlens.

        decode_pos: the caller guarantees positions == cache_seqlens + arange(S) (decode steps and the code
        predictor), so the Triton attention kernel may apply q/k norm + RoPE itself (QWEN_TTS_FUSE_QK).
        rope: optional precomputed (cos, sin) [B, S, hd] for these positions (skips the two gathers)."""
        B, S, _ = x.shape
        nh, nkv, hd = self.nh, self.nkv, self.hd
        cos = sin = None  # gathered only if some layer takes the unfused q/k norm path
        r = None  # output of the previous block, added to the residual stream x in the next norm
        for i, L in enumerate(self.layers):
            x, qkv = self._norm_linear(x, r, L.ln1, L.w_qkv)
            q, k, v = qkv.split([nh * hd, nkv * hd, nkv * hd], dim=-1)
            q = q.view(B, S, nh, hd)
            k = k.view(B, S, nkv, hd)
            v = v.view(B, S, nkv, hd)
            if decode_pos and self._fuse_qk(q, k):
                o = A.attn_with_kvcache_triton(q, k_caches[i], v_caches[i], k, v, cache_seqlens,
                                               qk_norm=(L.qn, L.kn, self.cos, self.sin, self.eps))
            else:
                if cos is None:
                    cos, sin = rope if rope is not None else (self.cos[positions], self.sin[positions])  # [B, S, hd]
                q, k = self._qk_norm_rope(q, k, L.qn, L.kn, cos, sin)
                o = self._attention(q, k_caches[i], v_caches[i], k, v, cache_seqlens)
            o = self.linear(o.view(B, S, nh * hd), L.w_o)
            x, a = self._norm_linear(x, o, L.ln2, L.w_gu, silu=True)
            r = self.linear(a, L.w_down)
        x, h = self._add_rmsnorm(x, r, self.final_norm)
        return h  # == final_norm(x)

    def _fuse_qk(self, q, k):
        return (FUSE_QK and self.attn == "triton" and self.use_triton and A.decode_fusable is not None
                and A.decode_fusable(q, k))

    def _attention(self, q, k_cache, v_cache, k, v, cache_seqlens):
        if self.attn == "flash":
            return flash_attn_with_kvcache(
                q, k_cache, v_cache, k=k, v=v, cache_seqlens=cache_seqlens, causal=True,
                num_splits=self.num_splits,
            )
        if self.attn == "triton":
            return A.attn_with_kvcache_triton(q, k_cache, v_cache, k, v, cache_seqlens)
        return A.attn_with_kvcache_sdpa(q, k_cache, v_cache, k, v, cache_seqlens)

    def alloc_cache(self, B, max_len):
        dev, dt = self.final_norm.device, self.final_norm.dtype
        # flash-attn wants [B, L, nkv, hd]; the sdpa/triton backends use head-major [B, nkv, L, hd]
        if self.attn == "flash":
            shape = (B, max_len, self.nkv, self.hd)
        else:
            shape = (B, self.nkv, max_len, self.hd)
        ks = [torch.zeros(shape, device=dev, dtype=dt) for _ in self.layers]
        vs = [torch.zeros(shape, device=dev, dtype=dt) for _ in self.layers]
        return ks, vs


# ----------------------------------------------------------------------------------------------
# Sampling (graph-safe: no host sync, no data-dependent shapes)
# ----------------------------------------------------------------------------------------------
def _top_k_top_p(logits, top_k: int, top_p: float):
    if top_k is not None and 0 < top_k < logits.shape[-1]:
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=False, dim=-1)
        cum = sorted_logits.softmax(dim=-1).cumsum(dim=-1)
        remove = cum <= (1 - top_p)
        remove[..., -1:] = False  # min_tokens_to_keep = 1
        remove = remove.scatter(-1, sorted_idx, remove)
        logits = logits.masked_fill(remove, float("-inf"))
    return logits


def _sample(logits, do_sample: bool, temperature: float, top_k: int, top_p: float):
    if not do_sample:
        return logits.argmax(dim=-1)
    if temperature is not None and temperature != 1.0:
        logits = logits / temperature
    logits = _top_k_top_p(logits, top_k, top_p)
    probs = logits.softmax(dim=-1)
    # exponential race == multinomial(probs, 1) in distribution, but graph-capturable & sync-free
    q = torch.empty_like(probs).exponential_()
    return (probs / q).argmax(dim=-1)


# ----------------------------------------------------------------------------------------------
# Generator
# ----------------------------------------------------------------------------------------------
@dataclass
class SamplingCfg:
    do_sample: bool = True
    top_k: int = 50
    top_p: float = 1.0
    temperature: float = 0.9
    sub_do_sample: bool = True
    sub_top_k: int = 50
    sub_top_p: float = 1.0
    sub_temperature: float = 0.9
    repetition_penalty: float = 1.05
    min_new_tokens: int = 2

    def key(self):
        return tuple(self.__dict__.values())


class FastTalkerGenerator:
    """Drop-in replacement for ``talker.generate(...)`` used by ``Qwen3TTSForConditionalGeneration``."""

    def __init__(self, talker, use_cuda_graph: bool = True, use_triton: bool = True, attn: Optional[str] = None,
                 gemv: Optional[str] = None):
        self.attn = attn or _default_attn_backend()
        self.gemv = gemv or _default_gemv_backend()
        if self.gemv == "triton" and not GK.HAS_TRITON:
            raise RuntimeError("gemv='triton' requires triton")
        self.linear = GK.linear if self.gemv == "triton" else F.linear
        if self.attn == "flash" and flash_attn_with_kvcache is None:
            raise RuntimeError("attn='flash' requires flash-attn (flash_attn_with_kvcache)")
        if self.attn == "triton" and not (K.HAS_TRITON and getattr(A, "attn_with_kvcache_triton", None)):
            raise RuntimeError("attn='triton' requires triton")
        self.talker = talker
        tcfg = talker.config
        ccfg = tcfg.code_predictor_config
        cp = talker.code_predictor
        self.use_cuda_graph = use_cuda_graph
        self.use_triton = use_triton and K.HAS_TRITON
        self.device = talker.codec_head.weight.device
        self.dtype = talker.codec_head.weight.dtype
        self.G = tcfg.num_code_groups  # 16
        self.H = tcfg.hidden_size
        self.V = tcfg.vocab_size

        self.talker_stack = _Stack(
            talker.model.layers, talker.model.norm, tcfg, tcfg.rms_norm_eps,
            talker.model.rotary_emb.inv_freq, tcfg.max_position_embeddings, self.use_triton,
            attn=self.attn, linear=self.linear,
        )
        self.cp_stack = _Stack(
            cp.model.layers, cp.model.norm, ccfg, ccfg.rms_norm_eps,
            cp.model.rotary_emb.inv_freq, self.G + 1, self.use_triton, num_splits=1, attn=self.attn,
            linear=self.linear,
        )
        self.codec_head = talker.codec_head.weight.data
        self.talker_embed = talker.model.codec_embedding.weight.data  # [V, H]
        self.cp_embeds = [e.weight.data for e in cp.model.codec_embedding]  # 15 x [2048, H]
        self.cp_heads = [h.weight.data for h in cp.lm_head]  # 15 x [2048, Hc]
        proj = cp.small_to_mtp_projection
        self.cp_proj = None if isinstance(proj, torch.nn.Identity) else (proj.weight.data, proj.bias.data)

        self._graph_state = None  # cached CUDA graph + static buffers
        self.quant_config = None  # set by quant.install (weight-only quantized GEMVs)
        self._warned_quant_batch = False
        # Teacher-forcing debug hooks (eager mode only): see benchmarks/check_teacher_forced.py
        self.debug_force = None  # dict(tok=[B, F+1] long, cp=[B, F, G-1] long)
        self.debug_log = None  # dict(talker=[], cp=[]) of fp32 logits
        self._dbg_tok = 0
        self._dbg_frame = 0

    # ------------------------------------------------------------------------------------------
    def _sample(self, logits, do_sample, temperature, top_k, top_p, call_id):
        if do_sample and self.use_triton and (top_p is None or top_p >= 1.0) and self.debug_force is None:
            return K.sample_topk(logits, temperature, top_k, self._seed, call_id)
        return _sample(logits.float(), do_sample, temperature, top_k, top_p)

    def _proj(self, x):
        return x if self.cp_proj is None else F.linear(x, *self.cp_proj)

    def _code_predictor(self, past_hidden, tok0, cp_k, cp_v, cfg: SamplingCfg):
        """past_hidden [B,1,H], tok0 [B] -> (codes [B, G-1], embed_sum [B,1,H])."""
        B = tok0.shape[0]
        st = self.cp_stack
        e0 = F.embedding(tok0, self.talker_embed).unsqueeze(1)  # [B,1,H]
        x = self._proj(torch.cat([past_hidden, e0], dim=1))  # [B,2,Hc]
        embeds = [e0]
        codes = []
        seqlens = self._cp_seqlens
        for j in range(self.G - 1):
            if j == 0:
                h = st.forward(x, cp_k, cp_v, seqlens[0], self._cp_pos_prefill, decode_pos=True,
                               rope=self._cp_rope_prefill)
            else:
                h = st.forward(x, cp_k, cp_v, seqlens[j + 1], self._cp_pos[j + 1], decode_pos=True,
                               rope=self._cp_rope[j + 1])
            logits = self.linear(h[:, -1], self.cp_heads[j])
            c = self._sample(logits, cfg.sub_do_sample, cfg.sub_temperature, cfg.sub_top_k, cfg.sub_top_p, j)
            if self.debug_force is not None:
                self.debug_log["cp"].append(logits.float())
                c = self.debug_force["cp"][:, self._dbg_frame, j].clone()
            codes.append(c)
            e = F.embedding(c, self.cp_embeds[j]).unsqueeze(1)
            embeds.append(e)
            if j + 1 < self.G - 1:
                x = self._proj(e)
        codes = torch.stack(codes, dim=1)
        if self.debug_force is not None:
            self._dbg_frame += 1
        emb_sum = torch.cat(embeds, dim=1).sum(1, keepdim=True)  # same reduction as reference
        return codes, emb_sum

    def _process_talker_logits(self, logits, st, cfg: SamplingCfg):
        """HF-equivalent logits processing for the talker (logits fp32 [B, V])."""
        if cfg.repetition_penalty != 1.0:
            p = cfg.repetition_penalty
            pen = torch.where(logits < 0, logits * p, logits / p)
            logits = torch.where(st["seen"], pen, logits)
        # min_new_tokens: forbid EOS while fewer than `min_new_tokens` tokens have been generated
        eos_block = (st["n_gen"] < cfg.min_new_tokens).view(1, 1) & st["eos_onehot"]
        logits = logits.masked_fill(eos_block | st["suppress"], float("-inf"))
        return logits

    def _talker_sample(self, logits, st, cfg):
        logits = self._process_talker_logits(logits, st, cfg)
        tok = self._sample(logits, cfg.do_sample, cfg.temperature, cfg.top_k, cfg.top_p, self.G - 1)
        if self.debug_force is not None:
            self.debug_log["talker"].append(logits.clone())
            tok = self.debug_force["tok"][:, self._dbg_tok].clone()
            self._dbg_tok += 1
        # finished sequences keep emitting pad (= eos), exactly like HF
        tok = torch.where(st["finished"], st["eos_t"], tok)
        st["finished"] |= tok == st["eos_t"]
        st["seen"].scatter_(1, tok.unsqueeze(1), True)
        st["n_gen"] += 1
        return tok

    def _step(self, st, cfg):
        """One audio frame: code predictor for the current token, then one talker step.
        All tensors in ``st`` are static buffers (CUDA-graph friendly)."""
        B = st["tok"].shape[0]
        self._seed += 1  # fresh randomness for the fused sampler on every (graph) replay
        codes, emb = self._code_predictor(st["past_hidden"], st["tok"], st["cp_k"], st["cp_v"], cfg)
        # record frame k = [tok_k, c1..c15] and hidden_k
        frame = torch.cat([st["tok"].unsqueeze(1), codes], dim=1)  # [B, G]
        st["codes"].index_copy_(1, st["step"], frame.unsqueeze(1))
        st["hiddens"].index_copy_(1, st["step"], st["past_hidden"])
        # talker input for next step: sum of codec embeddings + text (or pad) conditioning
        idx = torch.clamp(st["step"], max=st["trailing"].shape[1] - 1)
        x = emb + st["trailing"].index_select(1, idx)
        pos = st["seqlens"].long().unsqueeze(1)
        h = self.talker_stack.forward(x, st["t_k"], st["t_v"], st["seqlens"], pos, decode_pos=True)
        st["seqlens"] += 1
        st["step"] += 1
        logits = self.linear(h[:, -1], self.codec_head).float()
        tok = self._talker_sample(logits, st, cfg)
        st["tok"].copy_(tok)
        st["past_hidden"].copy_(h)

    # ------------------------------------------------------------------------------------------
    def _build_state(self, B, max_len, max_frames, trailing_len):
        dev, dt = self.device, self.dtype
        t_k, t_v = self.talker_stack.alloc_cache(B, max_len)
        cp_k, cp_v = self.cp_stack.alloc_cache(B, self.G + 1)
        st = dict(
            B=B, max_len=max_len, max_frames=max_frames, trailing_len=trailing_len,
            t_k=t_k, t_v=t_v, cp_k=cp_k, cp_v=cp_v,
            seqlens=torch.zeros(B, dtype=torch.int32, device=dev),
            step=torch.zeros(1, dtype=torch.long, device=dev),
            n_gen=torch.zeros(1, dtype=torch.long, device=dev),
            tok=torch.zeros(B, dtype=torch.long, device=dev),
            past_hidden=torch.zeros(B, 1, self.H, dtype=dt, device=dev),
            trailing=torch.zeros(B, trailing_len, self.H, dtype=dt, device=dev),
            codes=torch.zeros(B, max_frames, self.G, dtype=torch.long, device=dev),
            hiddens=torch.zeros(B, max_frames, self.H, dtype=dt, device=dev),
            seen=torch.zeros(B, self.V, dtype=torch.bool, device=dev),
            finished=torch.zeros(B, dtype=torch.bool, device=dev),
            suppress=torch.zeros(1, self.V, dtype=torch.bool, device=dev),
            eos_onehot=torch.zeros(1, self.V, dtype=torch.bool, device=dev),
            eos_t=torch.zeros((), dtype=torch.long, device=dev),
        )
        # code-predictor constant metadata (positions 0..G, seqlens per step)
        self._seed = torch.zeros(1, dtype=torch.long, device=dev)
        self._cp_seqlens = [torch.full((B,), j, dtype=torch.int32, device=dev) for j in range(self.G + 1)]
        self._cp_pos_prefill = torch.arange(2, device=dev).view(1, 2).expand(B, 2).contiguous()
        self._cp_pos = [torch.full((B, 1), j, dtype=torch.long, device=dev) for j in range(self.G + 1)]
        # the code predictor's RoPE rows are the same every frame: gather them once here, not twice per pass
        # (QWEN_TTS_CP_ROPE_CACHE=0: gather per pass, the ablation)
        cs = self.cp_stack
        if os.environ.get("QWEN_TTS_CP_ROPE_CACHE", "1") != "0":
            self._cp_rope_prefill = (cs.cos[self._cp_pos_prefill].contiguous(),
                                     cs.sin[self._cp_pos_prefill].contiguous())
            self._cp_rope = [(cs.cos[p].contiguous(), cs.sin[p].contiguous()) for p in self._cp_pos]
        else:
            self._cp_rope_prefill, self._cp_rope = None, [None] * len(self._cp_pos)
        return st

    @torch.inference_mode()
    def generate(
        self,
        inputs_embeds: torch.Tensor,  # [B, L, H] left-padded
        attention_mask: torch.Tensor,  # [B, L]
        trailing_text_hidden: torch.Tensor,  # [B, T, H]
        tts_pad_embed: torch.Tensor,  # [1, 1, H]
        max_new_tokens: int,
        eos_token_id: int,
        suppress_tokens: List[int],
        cfg: SamplingCfg,
    ):
        """Returns (codes [B, F, G] long, hiddens [B, F, H]) where F = number of generated frames,
        matching the reference ``talker_codes`` / ``talker_hidden_states`` tensors."""
        B, L, _ = inputs_embeds.shape
        if B > 1 and self.quant_config and not self._warned_quant_batch:
            # the packed GEMVs take 1 row (2 for the code predictor), as in cp-opt; larger batches read the
            # BF16 weights, so a batched run does not measure the quantized model
            warnings.warn(f"quantized GEMVs ({self.quant_config}) run at batch 1 only; batch {B} uses the BF16 "
                          "weights for the Talker and heads (and the code predictor when B > 2)", stacklevel=2)
            self._warned_quant_batch = True
        dev = self.device
        lengths = attention_mask.sum(-1).tolist()
        max_frames = max(max_new_tokens - 1, 1)
        need_len = max(lengths) + max_frames + 1
        trailing_len = trailing_text_hidden.shape[1] + 1

        st = self._get_state(B, need_len, max_frames, trailing_len, cfg)
        trailing_len = st["trailing_len"]

        # ---- reset dynamic state ----
        st["seqlens"].zero_(); st["step"].zero_(); st["n_gen"].zero_()
        st["seen"].zero_(); st["finished"].zero_()
        st["suppress"].zero_(); st["suppress"][0, suppress_tokens] = True
        st["eos_onehot"].zero_(); st["eos_onehot"][0, eos_token_id] = True
        st["eos_t"].fill_(eos_token_id)
        st["trailing"].copy_(tts_pad_embed.expand(B, trailing_len, -1))
        T = trailing_text_hidden.shape[1]
        st["trailing"][:, :T] = trailing_text_hidden

        # seed the fused sampler from torch's RNG so torch.manual_seed() keeps runs reproducible
        self._seed.fill_(int(torch.randint(0, 2**40, (1,)).item()))

        # ---- prefill (per sequence, unpadded so cache index == position) ----
        last_h = []
        for b in range(B):
            n = int(lengths[b])
            x = inputs_embeds[b : b + 1, L - n :]
            pos = torch.arange(n, device=dev).view(1, n)
            ks = [c[b : b + 1] for c in st["t_k"]]
            vs = [c[b : b + 1] for c in st["t_v"]]
            h = self.talker_stack.forward(x, ks, vs, st["seqlens"][b : b + 1], pos)
            last_h.append(h[:, -1:])
        st["seqlens"].copy_(torch.tensor(lengths, dtype=torch.int32, device=dev))
        h = torch.cat(last_h, dim=0)  # [B,1,H]
        logits = self.linear(h[:, -1], self.codec_head).float()
        st["tok"].copy_(self._talker_sample(logits, st, cfg))
        st["past_hidden"].copy_(h)

        # ---- decode loop ----
        graph = st.get("graph")
        n_frames = 0
        for k in range(max_frames):
            if st["finished"].all().item():
                break
            if graph is not None:
                graph.replay()
            else:
                self._step(st, cfg)
            n_frames += 1
        return st["codes"][:, :n_frames].clone(), st["hiddens"][:, :n_frames].clone()

    def _get_state(self, B, need_len, max_frames, trailing_len, cfg):
        st = self._graph_state
        if (
            st is not None
            and st["B"] == B
            and st["max_len"] >= need_len
            and st["max_frames"] >= max_frames
            and st["trailing_len"] >= trailing_len
            and st["cfg_key"] == cfg.key()
        ):
            return st
        # free the previous state first (GPU memory is precious)
        self._graph_state = None
        st = None
        torch.cuda.empty_cache()
        # round capacities up to reduce re-allocation / re-capture
        need_len = int(math.ceil(need_len / 256) * 256)
        max_frames = int(math.ceil(max_frames / 256) * 256)
        # every slot >= T holds tts_pad_embed, so a larger trailing buffer is equivalent
        trailing_len = int(math.ceil(trailing_len / 64) * 64)
        st = self._build_state(B, need_len, max_frames, trailing_len)
        st["cfg_key"] = cfg.key()
        if self.use_cuda_graph:
            st["graph"] = self._capture(st, cfg)
        self._graph_state = st
        return st

    def _capture(self, st, cfg):
        # The graph mutates the static buffers; snapshot & restore so capture has no side effects.
        saved = {k: v.clone() for k, v in st.items() if isinstance(v, torch.Tensor)}
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):  # warmup (triton autotune / cuBLAS heuristics) outside capture
                self._step(st, cfg)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._step(st, cfg)
        torch.cuda.synchronize()
        for k, v in saved.items():
            st[k].copy_(v)
        for c in st["t_k"] + st["t_v"] + st["cp_k"] + st["cp_v"]:
            c.zero_()
        return g
