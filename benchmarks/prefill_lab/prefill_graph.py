# coding=utf-8
"""Talker prefill as a CUDA Graph (per exact length or per length bucket), with optional prefix-KV reuse.

Why: arch_lab r2 measured the batch-1 Talker prefill at 4.86-5.31 ms for prompts of roughly 45 and 85 tokens on the RTX
5070 Ti (kopt path). It barely grows with length because it is not compute: ``FastTalkerGenerator.generate`` runs the 28-layer
stack eagerly (about 9 kernels per layer, 4 of them Triton launches with ~20 us of Python each), plus ~15 small state-reset
ops, a ``.tolist()`` sync on the attention mask and a 1023-element index_put. The BF16 weights (~0.88 GB) need ~1 ms at
896 GB/s, so most of the 5 ms is launch overhead that a graph removes.

What ``PrefillEngine.prefill`` replaces is exactly the block of ``FastTalkerGenerator.generate`` between ``_get_state`` and
the decode loop (state reset, prefill forward, first Talker sample). Modes (``mode``):

  eager    the original code (A/B baseline inside one process)
  graph    one CUDA Graph per (rows, prefix rows) key, captured on first use and kept with the generator state.
           ``bucket=0``: rows = exact prompt length -> same kernels, same shapes as eager, so bit-identical results.
           ``bucket=N``: rows rounded up to a multiple of N (and to powers of two above 256): far fewer graphs; the padding
           rows sit *after* the real ones, the Talker is causal and every op is row-wise, so the real rows see exactly the
           same math; only GEMM algorithm choice can change with M (bf16 rounding). The junk K/V written at positions
           >= L is never read: decode overwrites position L first and attention reads [0, seqlen + 1).
  prefix   (both modes) keep the K/V of the first P prompt rows in the cache between requests with the same prefix key
           (role ids + instruct + language + speaker; see fast_prompt.PromptBuilder). Only rows P..L-1 are computed.
           Valid because positions < L are never written after prefill and the cache is only zeroed when the state is
           rebuilt (then the key is gone with it). Not bit-identical (the cached rows came from a forward with a different
           M), so it is reported separately.

The cheap host parts are trimmed too: the attention-mask ``.tolist()`` is skipped for batch 1, the suppress / EOS one-hots
are rewritten only when the token list changes, and the trailing buffer copy is skipped when it is all ``tts_pad`` (non-
streaming text mode). Everything else (seed draw from torch's CPU RNG, sampling inside the graph) is the same as the
reference, so for the same ``torch.manual_seed`` the exact mode produces the same codes.
"""
from __future__ import annotations

import time
from typing import Optional

import torch
import torch.nn.functional as F


def bucket_rows(n: int, step: int) -> int:
    if step <= 0:
        return n
    if n <= 256:
        return -(-n // step) * step
    p = 512
    while p < n:
        p *= 2
    return p


class PrefillEngine:
    def __init__(self, g, mode: str = "graph", bucket: int = 0, prefix: bool = False):
        assert mode in ("eager", "graph")
        self.g, self.mode, self.bucket, self.prefix = g, mode, bucket, prefix
        self.meta: Optional[dict] = None
        self.stats = dict(calls=0, captures=0, capture_ms=0.0, prefix_hits=0, eager_fallback=0, graphs=0)

    def set_meta(self, meta: dict):
        self.meta = meta

    # ------------------------------------------------------------------ helpers
    def _reset(self, st, B, trailing_text_hidden, tts_pad_embed, eos_token_id, suppress_tokens, meta, in_graph: bool):
        """Dynamic-state reset. ``in_graph``: the zeroing ops are captured in the prefill graph instead."""
        if not in_graph:
            st["seqlens"].zero_(); st["step"].zero_(); st["n_gen"].zero_()
            st["seen"].zero_(); st["finished"].zero_()
        skey = (tuple(suppress_tokens), int(eos_token_id))
        if st.get("_pf_skey") != skey:
            st["suppress"].zero_(); st["suppress"][0, suppress_tokens] = True
            st["eos_onehot"].zero_(); st["eos_onehot"][0, eos_token_id] = True
            st["eos_t"].fill_(eos_token_id)
            st["_pf_skey"] = skey
        T = trailing_text_hidden.shape[1]
        pad_only = bool(meta and meta.get("trailing_is_pad")) and T == 1
        if not (pad_only and st.get("_pf_trailing_pad") is tts_pad_embed):
            trailing_len = st["trailing_len"]
            st["trailing"].copy_(tts_pad_embed.expand(B, trailing_len, -1))
            st["trailing"][:, :T] = trailing_text_hidden
            # remember the pad tensor only when the whole buffer is pad (the builder returns the same cached object)
            st["_pf_trailing_pad"] = tts_pad_embed if pad_only else None

    def _eager(self, st, inputs_embeds, attention_mask, cfg):
        """Original prefill (FastTalkerGenerator.generate, any B)."""
        g = self.g
        B, L, _ = inputs_embeds.shape
        dev = g.device
        lengths = attention_mask.sum(-1).tolist() if B > 1 else [L]
        last_h = []
        for b in range(B):
            n = int(lengths[b])
            x = inputs_embeds[b : b + 1, L - n :]
            pos = torch.arange(n, device=dev).view(1, n)
            ks = [c[b : b + 1] for c in st["t_k"]]
            vs = [c[b : b + 1] for c in st["t_v"]]
            h = g.talker_stack.forward(x, ks, vs, st["seqlens"][b : b + 1], pos)
            last_h.append(h[:, -1:])
        st["seqlens"].copy_(torch.tensor(lengths, dtype=torch.int32, device=dev))
        h = torch.cat(last_h, dim=0)
        logits = F.linear(h[:, -1], g.codec_head).float()
        st["tok"].copy_(g._talker_sample(logits, st, cfg))
        st["past_hidden"].copy_(h)

    def _bufs(self, st):
        b = st.get("_pf")
        if b is None:
            dev, dt, cap = self.g.device, self.g.dtype, st["max_len"]
            b = st["_pf"] = dict(
                x=torch.zeros(1, cap, self.g.H, dtype=dt, device=dev),
                pos=torch.arange(cap, device=dev, dtype=torch.long).view(1, cap),
                seq0={},
                last=torch.zeros(1, dtype=torch.long, device=dev),
                n=torch.zeros(1, dtype=torch.int32, device=dev),
                graphs={},
                pool=None,
                prefix_key=None,
            )
        return b

    def _body(self, st, buf, rows, P, cfg):
        g = self.g
        st["seqlens"].zero_(); st["step"].zero_(); st["n_gen"].zero_()
        st["seen"].zero_(); st["finished"].zero_()
        seq0 = buf["seq0"].get(P)
        if seq0 is None:
            raise RuntimeError("seq0 must exist before capture")
        h = g.talker_stack.forward(buf["x"][:, :rows], st["t_k"], st["t_v"], seq0, buf["pos"][:, P : P + rows])
        h_last = h.index_select(1, buf["last"])                       # [1, 1, H]
        logits = F.linear(h_last[:, -1], g.codec_head).float()
        tok = g._talker_sample(logits, st, cfg)
        st["tok"].copy_(tok)
        st["past_hidden"].copy_(h_last)
        st["seqlens"].copy_(buf["n"])

    def _capture(self, st, buf, rows, P, cfg):
        t0 = time.perf_counter()
        if P not in buf["seq0"]:
            buf["seq0"][P] = torch.full((1,), P, dtype=torch.int32, device=self.g.device)
        graph = self.graph_factory(lambda: self._body(st, buf, rows, P, cfg), buf)
        self.stats["captures"] += 1
        self.stats["capture_ms"] += (time.perf_counter() - t0) * 1000
        return graph

    @staticmethod
    def graph_factory(fn, buf):
        """Warm-up once (Triton JIT, cuBLAS heuristics) on a side stream, then capture ``fn`` into a CUDA Graph that shares
        one memory pool with the state's other prefill graphs (they never run concurrently). CPU tests replace this."""
        if buf["pool"] is None:
            buf["pool"] = torch.cuda.graph_pool_handle()
        cur = torch.cuda.current_stream()
        s = torch.cuda.Stream()
        s.wait_stream(cur)
        # inference mode: once a graph was captured under it, the CUDA generator state is an inference tensor (arch_lab
        # note in stream_c2w.GraphedStep), so capture must be inside it too
        with torch.inference_mode():
            with torch.cuda.stream(s):
                fn()
            cur.wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=buf["pool"]):
                fn()
        torch.cuda.synchronize()
        return graph

    # ------------------------------------------------------------------ main entry
    def prefill(self, st, inputs_embeds, attention_mask, trailing_text_hidden, tts_pad_embed, eos_token_id,
                suppress_tokens, cfg):
        """Everything FastTalkerGenerator.generate does between _get_state and the decode loop, except the seed draw
        (the caller keeps it at its original place so torch's RNG stream is consumed identically)."""
        g = self.g
        self.stats["calls"] += 1
        meta, self.meta = self.meta, None
        B, L, _ = inputs_embeds.shape
        if meta is not None and meta.get("L") != L:
            meta = None
        key_now = meta.get("prefix_key") if (B == 1 and meta is not None) else None
        use_graph = self.mode == "graph" and B == 1
        P = 0
        if self.prefix and key_now is not None:
            buf = self._bufs(st)
            if buf["prefix_key"] == key_now and meta["prefix_len"] < L:
                P = meta["prefix_len"]
                self.stats["prefix_hits"] += 1
        rows = L - P
        rows_b = None
        if use_graph:
            rows_b = bucket_rows(rows, self.bucket)
            if P + rows_b > st["max_len"]:
                rows_b = rows if P + rows <= st["max_len"] else None
        if rows_b is None:
            if use_graph:
                self.stats["eager_fallback"] += 1
            self._reset(st, B, trailing_text_hidden, tts_pad_embed, eos_token_id, suppress_tokens, meta, in_graph=False)
            if P == 0:
                self._eager(st, inputs_embeds, attention_mask, cfg)
            else:                                            # eager prefix reuse: rows P..L-1 appended at offset P
                buf = self._bufs(st)
                seq0 = buf["seq0"].get(P)
                if seq0 is None:
                    seq0 = buf["seq0"][P] = torch.full((1,), P, dtype=torch.int32, device=g.device)
                st["seqlens"].copy_(seq0)
                h = g.talker_stack.forward(inputs_embeds[:, P:].contiguous(), st["t_k"], st["t_v"], st["seqlens"],
                                           buf["pos"][:, P:L])
                st["seqlens"].fill_(L)
                h = h[:, -1:]
                logits = F.linear(h[:, -1], g.codec_head).float()
                st["tok"].copy_(g._talker_sample(logits, st, cfg))
                st["past_hidden"].copy_(h)
        else:
            buf = self._bufs(st)
            self._reset(st, B, trailing_text_hidden, tts_pad_embed, eos_token_id, suppress_tokens, meta, in_graph=True)
            buf["x"][:, :rows].copy_(inputs_embeds[:, P:])
            buf["last"].fill_(rows - 1)
            buf["n"].fill_(L)
            key = (rows_b, P)
            graph = buf["graphs"].get(key)
            if graph is None:
                graph = buf["graphs"][key] = self._capture(st, buf, rows_b, P, cfg)
                self.stats["graphs"] = len(buf["graphs"])
            graph.replay()
        # positions 0..L-1 now hold this prompt's K/V: its prefix is reusable, any other one is not
        if "_pf" in st or key_now is not None:
            self._bufs(st)["prefix_key"] = key_now


def invalidate(st, drop_graphs: bool = False):
    """Forget everything the engine assumes about a state's buffers (call when other code may have written them).
    drop_graphs: also free the captured prefill graphs (a cold start for the next measurement)."""
    if st is None:
        return
    if drop_graphs:
        st.pop("_pf", None)
    elif "_pf" in st:
        st["_pf"]["prefix_key"] = None
    st.pop("_pf_skey", None)
    st.pop("_pf_trailing_pad", None)


# ----------------------------------------------------------------------------------------------------------------------
class PrefillGenerator:
    """Stands in for ``tts.model.fast_generator``: ``generate`` = FastTalkerGenerator.generate with the prefill block
    replaced by ``PrefillEngine.prefill``; every other attribute is forwarded to the wrapped generator (so arch_lab's
    StreamingRunner and the kopt / fused installs keep working on top of it)."""

    def __init__(self, g, engine: PrefillEngine):
        object.__setattr__(self, "_g", g)
        object.__setattr__(self, "engine", engine)
        object.__setattr__(self, "last", {})

    def __getattr__(self, name):
        return getattr(self._g, name)

    def __setattr__(self, name, value):
        setattr(self._g, name, value)

    def set_meta(self, meta):
        self.engine.set_meta(meta)

    @torch.inference_mode()
    def generate(self, inputs_embeds, attention_mask, trailing_text_hidden, tts_pad_embed, max_new_tokens, eos_token_id,
                 suppress_tokens, cfg):
        g = self._g
        B, L, _ = inputs_embeds.shape
        max_frames = max(max_new_tokens - 1, 1)
        need_len = L + max_frames + 1               # B = 1: max(lengths) == L; B > 1 below
        if B > 1:
            need_len = int(attention_mask.sum(-1).max()) + max_frames + 1
        st = g._get_state(B, need_len, max_frames, trailing_text_hidden.shape[1] + 1, cfg)
        g._seed.fill_(int(torch.randint(0, 2**40, (1,)).item()))
        self.engine.prefill(st, inputs_embeds, attention_mask, trailing_text_hidden, tts_pad_embed, eos_token_id,
                            suppress_tokens, cfg)
        graph = st.get("graph")
        n_frames = 0
        for _ in range(max_frames):
            if st["finished"].all().item():
                break
            if graph is not None:
                graph.replay()
            else:
                g._step(st, cfg)
            n_frames += 1
        return st["codes"][:, :n_frames].clone(), st["hiddens"][:, :n_frames].clone()


def install(tts, mode="graph", bucket=0, prefix=False, fresh=True) -> PrefillGenerator:
    """Wrap tts.model.fast_generator (call after every path install: real / fused / kopt). fresh: drop prefill graphs
    captured by an earlier install on the same generator state (so capture cost shows up in the first requests)."""
    m = tts.model
    g = m.fast_generator
    if isinstance(g, PrefillGenerator):
        g = g._g
    invalidate(g._graph_state, drop_graphs=fresh)
    eng = PrefillEngine(g, mode=mode, bucket=bucket, prefix=prefix)
    m.fast_generator = PrefillGenerator(g, eng)
    return m.fast_generator


def uninstall(tts):
    m = tts.model
    if isinstance(m.fast_generator, PrefillGenerator):
        m.fast_generator = m.fast_generator._g
    invalidate(m.fast_generator._graph_state)
