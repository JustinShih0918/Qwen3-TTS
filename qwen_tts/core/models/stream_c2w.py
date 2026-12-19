# coding=utf-8
"""[Copied from cp-opt benchmarks/arch_lab, 2026-12-19; unchanged.]

Exact stateful streaming for the 12 Hz Code2Wav decoder (``Qwen3TTSTokenizerV2Decoder``).

Why
---
The repo only offers ``decoder.chunked_decode`` (re-decode a chunk together with up to 25 frames of left
context, 300-frame chunks). For streaming / time-to-first-audio this has two costs:

1. every call re-runs the whole conv stack + 8-layer transformer on ``left_context + N`` frames, and the
   eager module issues hundreds of small kernels from Python (measured: decoding 5 frames costs ~12 ms of
   the ~32 ms TTFA proxy on the RTX 5070 Ti, see ``benchmarks/quant_lab/results/e2e_lab_qad.json``);
2. the output is *not* identical to a single full-length decode (context truncated to 25 frames,
   positions restart per chunk).

But every op in the decoder is causal: ``CausalConvNet`` (left pad only, stride 1), ``CausalTransConvNet``
(right-trimmed by k - s => output block t depends on inputs <= t only), SnakeBeta /
LayerNorm / Linear (pointwise), and a sliding-window causal transformer (window 72 frames). So the decoder
can be run incrementally with small carried state and give the same samples as one full-length forward:

* stride-1 causal conv: carry the last ``k_eff - 1`` input samples;
* causal transposed conv (kernel k, stride s): carry the last ``ceil(k/s) - 1`` input frames (1 for the
  decoder blocks, 0 for the k = s upsamplers);
* transformer: carry a K/V window of the last ``W - 1`` frames + absolute RoPE positions.

``StreamingCode2Wav.step(codes[B, Q, N])`` returns the next ``N * 1920`` samples. The state lives in
pre-allocated tensors and the step only uses device-side position counters, so it can be captured in a
CUDA Graph per chunk size (``GraphedStep``).

This file does not modify the repo's decoder; it reads its weights.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from qwen_tts.core.tokenizer_12hz import modeling_qwen3_tts_tokenizer_v2 as M


def _rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _snake_eager(x, a, ib):
    # SnakeBeta: x + 1/(exp(beta)+eps) * sin(x * exp(alpha))^2, with the two per-channel constants precomputed
    return x + ib * torch.pow(torch.sin(x * a), 2)


class StreamingCode2Wav:
    """Stateful, exact, incremental runner for a ``Qwen3TTSTokenizerV2Decoder``.

    Parameters
    ----------
    decoder: the ``Qwen3TTSTokenizerV2Decoder`` module (``tokenizer.model.decoder``).
    batch: number of independent streams decoded together (all advance by the same N per step).
    max_chunk: largest N that will be passed to ``step``.
    max_frames: longest stream (frames) between ``reset()`` calls (RoPE table size).
    snake: "module" (call SnakeBeta as is: ~10 kernels each, recomputes exp(alpha), exp(beta) every call),
           "precompute" (same arithmetic, constants hoisted: 5 kernels), or "compile" (precompute + torch.compile of
           the 5-op chain into one kernel; GPU only, warmed up before graph capture by GraphedStep).
    """

    def __init__(self, decoder: "M.Qwen3TTSTokenizerV2Decoder", batch: int = 1, max_chunk: int = 64,
                 max_frames: int = 1 << 15, snake: str = "precompute"):
        self.dec = decoder
        self.cfg = decoder.config
        self.B = batch
        self.max_chunk = max_chunk
        p = next(decoder.parameters())
        self.device, self.dtype = p.device, p.dtype
        self.upsample = int(decoder.total_upsample)
        tr = decoder.pre_transformer
        self.W = int(self.cfg.sliding_window)
        self.nh = self.cfg.num_attention_heads
        self.nkv = self.cfg.num_key_value_heads
        self.hd = getattr(self.cfg, "head_dim", self.cfg.hidden_size // self.nh)
        self.inv_freq = tr.rotary_emb.inv_freq.float().to(self.device)
        self.rope_scale = float(tr.rotary_emb.attention_scaling)
        self._conv_state: Dict[int, torch.Tensor] = {}
        self.snake_mode = snake
        self._snake_c: Dict[int, tuple] = {}
        self._snake_fn = _snake_eager
        if snake == "compile":
            # one static-shape kernel per (channels, length) site: ~29 sites x chunk sizes -> raise dynamo's limit
            import torch._dynamo.config as dc
            for k in ("recompile_limit", "cache_size_limit"):
                if hasattr(dc, k):
                    setattr(dc, k, max(getattr(dc, k), 256))
            self._snake_fn = torch.compile(_snake_eager, dynamic=False, fullgraph=True)
        if snake != "module":
            for mod in decoder.modules():
                if isinstance(mod, M.SnakeBeta):
                    a = torch.exp(mod.alpha.detach()).view(1, -1, 1)
                    ib = 1.0 / (torch.exp(mod.beta.detach()).view(1, -1, 1) + mod.no_div_by_zero)
                    self._snake_c[id(mod)] = (a, ib)
        self._kv: List[List[torch.Tensor]] = []
        self.pos = torch.zeros((), dtype=torch.long, device=self.device)  # frames decoded so far (device)
        # softmax in fp32 like the HF eager path; fp64 only when the whole module is fp64 (CPU tests), where an fp32
        # softmax would make the result depend on the chunk schedule at the 1e-8 level
        self._sm_dtype = torch.float64 if self.dtype == torch.float64 else torch.float32
        self.max_frames = max_frames  # RoPE table size: 2^15 frames = 43 min of audio per stream (reset() restarts)
        self._build_rope(max_frames + max_chunk)
        self._alloc()

    # ------------------------------------------------------------------ state
    def _alloc(self):
        B, dev, dt = self.B, self.device, self.dtype
        for mod in self.dec.modules():
            if isinstance(mod, M.Qwen3TTSTokenizerV2CausalConvNet):
                assert mod.stride == 1, "streaming runner assumes stride-1 causal convs (true for this decoder)"
                if mod.padding > 0:
                    cin = mod.conv.in_channels
                    self._conv_state[id(mod)] = torch.zeros(B, cin, mod.padding, device=dev, dtype=dt)
            elif isinstance(mod, M.Qwen3TTSTokenizerV2CausalTransConvNet):
                k, s = mod.conv.kernel_size[0], mod.conv.stride[0]
                assert mod.right_pad == k - s and mod.conv.padding[0] == 0 and mod.conv.dilation[0] == 1, (k, s)
                P = -(-k // s) - 1  # previous input frames that still overlap new output
                if P > 0:
                    self._conv_state[id(mod)] = torch.zeros(B, mod.conv.in_channels, P, device=dev, dtype=dt)
        L = self.W - 1 + self.max_chunk
        for _ in self.dec.pre_transformer.layers:
            k = torch.zeros(B, self.nkv, L, self.hd, device=dev, dtype=dt)
            v = torch.zeros_like(k)
            self._kv.append([k, v])

    def reset(self):
        for t in self._conv_state.values():
            t.zero_()
        for k, v in self._kv:
            k.zero_()
            v.zero_()
        self.pos.zero_()

    # ------------------------------------------------------------------ ops
    def _conv(self, mod, x):
        if mod.padding == 0:
            return mod.conv(x)
        st = self._conv_state[id(mod)]
        xx = torch.cat([st, x], dim=-1)
        y = mod.conv(xx)
        st.copy_(xx[..., -mod.padding :])
        return y

    def _tconv(self, mod, x):
        # output frame t*s..(t+1)*s-1 gets input i where i*s <= t*s+r < i*s + k, i.e. the last P = ceil(k/s)-1
        # earlier inputs overlap it; the right trim of k-s in the module makes the full-length op causal.
        s = mod.conv.stride[0]
        n = x.shape[-1]
        st = self._conv_state.get(id(mod))
        if st is None:
            return mod.conv(x)[..., : n * s]
        P = st.shape[-1]
        xx = torch.cat([st, x], dim=-1)
        y = mod.conv(xx)  # length (n + P - 1) * s + k
        st.copy_(xx[..., -P:])
        return y[..., P * s : (P + n) * s]

    def _convnext(self, mod, x):
        h = self._conv(mod.dwconv, x)
        h = h.permute(0, 2, 1)
        h = mod.norm(h)
        h = mod.pwconv1(h)
        h = mod.act(h)
        h = mod.pwconv2(h)
        h = mod.gamma * h
        return x + h.permute(0, 2, 1)

    def _resunit(self, mod, x):
        h = self._run(mod.act1, x)
        h = self._conv(mod.conv1, h)
        h = self._run(mod.act2, h)
        h = self._conv(mod.conv2, h)
        return h + x

    def _run(self, mod, x):
        if isinstance(mod, M.Qwen3TTSTokenizerV2CausalConvNet):
            return self._conv(mod, x)
        if isinstance(mod, M.Qwen3TTSTokenizerV2CausalTransConvNet):
            return self._tconv(mod, x)
        if isinstance(mod, M.Qwen3TTSTokenizerV2ConvNeXtBlock):
            return self._convnext(mod, x)
        if isinstance(mod, M.Qwen3TTSTokenizerV2DecoderDecoderResidualUnit):
            return self._resunit(mod, x)
        if isinstance(mod, M.Qwen3TTSTokenizerV2DecoderDecoderBlock):
            for b in mod.block:
                x = self._run(b, x)
            return x
        if isinstance(mod, M.SnakeBeta):
            c = self._snake_c.get(id(mod))
            return mod(x) if c is None else self._snake_fn(x, *c)
        raise TypeError(f"unexpected module in decoder: {type(mod)}")

    # ------------------------------------------------------------------ transformer
    def _build_rope(self, max_pos):
        # One table for all positions, computed like the HF module (fp32 inv_freq x pos, cat, cos/sin, scale, cast).
        # Gathering from a fixed table makes the output independent of the chunk schedule (a per-call computation
        # can differ by 1 fp32 ulp depending on the call length, because CPU/GPU cos/sin are vectorised).
        pos = torch.arange(max_pos, device=self.device).float()
        freqs = pos[:, None] * self.inv_freq[None, :]
        emb = torch.cat([freqs, freqs], dim=-1)
        self._cos = (emb.cos() * self.rope_scale).to(self.dtype)
        self._sin = (emb.sin() * self.rope_scale).to(self.dtype)

    def _rope(self, n):
        idx = self.pos + torch.arange(n, device=self.device)
        return self._cos[idx][None, None], self._sin[idx][None, None]  # [1,1,n,hd]

    def _mask(self, n):
        W = self.W
        L = W - 1 + n
        slot = self.pos - (W - 1) + torch.arange(L, device=self.device)  # global frame index per KV slot
        q = self.pos + torch.arange(n, device=self.device)
        ok = (slot[None, :] >= 0) & (slot[None, :] <= q[:, None]) & (slot[None, :] > q[:, None] - W)
        m = torch.zeros(n, L, device=self.device, dtype=self.dtype)
        return m.masked_fill(~ok, torch.finfo(self.dtype).min)[None, None]  # [1,1,n,L]

    def _transformer(self, h):
        tr = self.dec.pre_transformer
        B, n, _ = h.shape
        W = self.W
        L = W - 1 + n
        x = tr.input_proj(h)
        cos, sin = self._rope(n)
        mask = self._mask(n)
        for li, layer in enumerate(tr.layers):
            a = layer.self_attn
            res = x
            hn = layer.input_layernorm(x)
            q = a.q_norm(a.q_proj(hn).view(B, n, -1, self.hd)).transpose(1, 2)
            k = a.k_norm(a.k_proj(hn).view(B, n, -1, self.hd)).transpose(1, 2)
            v = a.v_proj(hn).view(B, n, -1, self.hd).transpose(1, 2)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
            kc, vc = self._kv[li]
            kc[:, :, W - 1 : L].copy_(k)
            vc[:, :, W - 1 : L].copy_(v)
            kk, vv = kc[:, :, :L], vc[:, :, :L]
            if a.num_key_value_groups > 1:
                kk = M.repeat_kv(kk, a.num_key_value_groups)
                vv = M.repeat_kv(vv, a.num_key_value_groups)
            att = torch.matmul(q, kk.transpose(2, 3)) * a.scaling + mask
            att = F.softmax(att, dim=-1, dtype=self._sm_dtype).to(q.dtype)
            o = torch.matmul(att, vv).transpose(1, 2).reshape(B, n, -1)
            o = a.o_proj(o)
            # slide the window: keep the newest W-1 frames at the front
            kc[:, :, : W - 1].copy_(kc[:, :, n : n + W - 1].clone())
            vc[:, :, : W - 1].copy_(vc[:, :, n : n + W - 1].clone())
            x = res + layer.self_attn_layer_scale(o)
            res = x
            x = res + layer.mlp_layer_scale(layer.mlp(layer.post_attention_layernorm(x)))
        x = tr.norm(x)
        return tr.output_proj(x)

    # ------------------------------------------------------------------ public
    @torch.inference_mode()
    def step(self, codes: torch.Tensor) -> torch.Tensor:
        """codes: [B, Q, N] long (Q = 16 quantizers). Returns wav [B, 1, N * upsample]."""
        n = codes.shape[-1]
        assert n <= self.max_chunk, (n, self.max_chunk)
        h = self.front(codes)
        self.pos.add_(n)
        return self.back(h)

    def front(self, codes):
        """quantizer -> pre_conv -> sliding-window transformer: [B, Q, N] -> latent [B, C, N] (12.5 Hz)."""
        d = self.dec
        h = d.quantizer.decode(codes)
        h = self._conv(d.pre_conv, h).transpose(1, 2)
        return self._transformer(h).permute(0, 2, 1)

    def back(self, h):
        """upsample ConvNeXt + vocoder conv stack: latent [B, C, N] -> wav [B, 1, N * upsample]."""
        d = self.dec
        for blocks in d.upsample:
            for b in blocks:
                h = self._run(b, h)
        for b in d.decoder:
            h = self._run(b, h)
        return h.clamp(min=-1, max=1)


class GraphedStep:
    """CUDA-Graph wrapper of ``StreamingCode2Wav.step`` for one fixed chunk size N.

    Usage: ``g = GraphedStep(sc, N); wav = g(codes)`` (``wav`` is a static buffer: copy it if you keep it).
    Several ``GraphedStep`` objects (different N) can share the same ``StreamingCode2Wav`` state.
    Capture mutates the state, so it is snapshotted and restored around capture.
    """

    def __init__(self, sc: StreamingCode2Wav, n: int, stream: Optional[torch.cuda.Stream] = None):
        self.sc, self.n = sc, n
        self.codes = torch.zeros(sc.B, sc.cfg.num_quantizers, n, dtype=torch.long, device=sc.device)
        # Capture inside inference mode: once any graph was captured under inference mode (e.g. the Talker/CP graph
        # in FastTalkerGenerator.generate), the CUDA generator's graph-safe state is an inference tensor and a
        # capture outside inference mode fails in capture_begin ("Inplace update to inference tensor ...").
        with torch.inference_mode():
            saved = self._snapshot()
            s = stream or torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    sc.step(self.codes)
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=s):
                self.out = sc.step(self.codes)
            torch.cuda.synchronize()
            self._restore(saved)

    def _snapshot(self):
        sc = self.sc
        return dict(conv={k: v.clone() for k, v in sc._conv_state.items()},
                    kv=[[k.clone(), v.clone()] for k, v in sc._kv], pos=sc.pos.clone())

    def _restore(self, s):
        sc = self.sc
        for k, v in s["conv"].items():
            sc._conv_state[k].copy_(v)
        for (k, v), (k0, v0) in zip(sc._kv, s["kv"]):
            k.copy_(k0)
            v.copy_(v0)
        sc.pos.copy_(s["pos"])

    @torch.inference_mode()
    def __call__(self, codes: Optional[torch.Tensor] = None) -> torch.Tensor:
        if codes is not None:
            self.codes.copy_(codes)
        self.graph.replay()
        return self.out


def stream_decode(sc: StreamingCode2Wav, codes: torch.Tensor, chunks: List[int]) -> torch.Tensor:
    """Decode ``codes [B, Q, T]`` by feeding consecutive chunks (sizes cycle through ``chunks``)."""
    out, t, i = [], 0, 0
    T = codes.shape[-1]
    while t < T:
        n = min(chunks[i % len(chunks)], T - t)
        out.append(sc.step(codes[..., t : t + n]))
        t += n
        i += 1
    return torch.cat(out, dim=-1)
