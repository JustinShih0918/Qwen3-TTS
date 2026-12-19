# coding=utf-8
"""[Ported from cp-opt benchmarks/arch_lab, 2026-12-19: AMD fast path, quant-aware head, on_chunk callback.]

Streaming decode loop on top of ``FastTalkerGenerator`` (any installed path: base / fused / kopt).

Adds three things the repo's ``FastTalkerGenerator.generate`` does not have, without changing it:

1. **Streaming Code2Wav** — every ``chunk`` frames (``first_chunk`` for the first packet) the new codes go to
   the exact stateful decoder in ``stream_c2w.py`` (CUDA Graph per chunk size), so audio comes out while the
   Talker/CP keep generating. TTFA no longer pays "generate N frames, then decode them from scratch".
2. **Side-stream overlap** — Code2Wav runs on its own CUDA stream, ordered after the frame that produced its
   codes by an event. The Talker/CP chain is latency-bound (few blocks per kernel), Code2Wav is conv/GEMM work,
   so they can share the GPU. Whether the overlap slows the latency-critical chain is measured, not assumed.
3. **Lagged EOS check** — the reference loop calls ``finished.all().item()`` before every frame, so the host
   blocks on the GPU and the next graph launch starts only after the previous frame is fully done. Here the
   flag is copied to pinned memory asynchronously and read ``lag`` frames later, so the host keeps the GPU
   queue ``lag`` frames deep. The cost: up to ``lag`` extra frames are computed after EOS (they are trimmed:
   frame count and codes are identical to the reference loop for the same seed).

Usage (see ``bench_stream_e2e.py``)::

    runner = StreamingRunner(tts, first_chunk=1, chunk=4, lag=2, overlap=True)
    runner.install()                      # wraps tts.model.fast_generator (call after any path install)
    codes, _ = tts.model.generate(...)    # unchanged API; runner.last holds timings and the streamed wav
    runner.uninstall()
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from .stream_c2w import GraphedStep, StreamingCode2Wav


class _Proxy:
    """Stands in for ``tts.model.fast_generator``: ``generate`` is ours, everything else is forwarded."""

    def __init__(self, runner, g):
        object.__setattr__(self, "_runner", runner)
        object.__setattr__(self, "_g", g)

    def generate(self, *a, **k):
        return self._runner._generate(*a, **k)

    def __getattr__(self, name):
        return getattr(self._g, name)

    def __setattr__(self, name, value):
        setattr(self._g, name, value)


class StreamingRunner:
    def __init__(self, tts, first_chunk: int = 1, chunk: int = 4, lag: int = 2, overlap: bool = True,
                 decode: bool = True, c2w_graph: bool = True, sync: str = "lag", snake: str = "precompute",
                 priority: bool = False, first_serial: bool = False):
        """sync: 'lag' (async EOS flag, read ``lag`` frames later) | 'item' (reference: blocking check per frame).
        decode=False runs only the generation loop (to isolate the sync policy).
        priority: run the whole generation on a highest-priority stream (Code2Wav's side stream keeps the default,
        lowest priority) so the block scheduler prefers the latency-critical Talker/CP kernels.
        first_serial: decode the first packet on the generation stream (nothing competes with it), later chunks on
        the side stream."""
        assert sync in ("lag", "item")
        self.tts = tts
        self.m = tts.model
        self.first_chunk, self.chunk, self.lag = first_chunk, chunk, max(lag, 1)
        self.overlap, self.decode, self.c2w_graph, self.sync, self.snake = overlap, decode, c2w_graph, sync, snake
        self.priority, self.first_serial = priority, first_serial
        self._hi = None
        self.g = None
        self.sc: Optional[StreamingCode2Wav] = None
        self.graphs: Dict[int, GraphedStep] = {}
        self.side = None
        self.last: dict = {}
        self.on_chunk = None  # optional callback(wav [1, 1, n*upsample] GPU tensor, done event, real frames)
        self.on_done = None  # optional callback(info) after the last chunk is queued
        # Decoder state to start from instead of zeros (snapshot_state() after stepping the voice-clone reference codes):
        # the reference decode path runs Code2Wav on cat(ref_code, codes) and cuts the reference part, so a primed
        # stream gives the same samples for the generated frames.
        self.init_state = None

    # ------------------------------------------------------------------ install
    def install(self):
        g = self.m.fast_generator
        assert g is not None, "enable_fast_generate() (and any path install) first"
        if isinstance(g, _Proxy):
            g = g._g
        self.g = g
        self.m.fast_generator = _Proxy(self, g)
        if self.decode and self.sc is None:
            dec = self.m.speech_tokenizer.model.decoder
            # cp-opt's c2w_lab fused vocoder (snake="fused") is CUDA-only and not ported: eager / compiled SnakeBeta
            assert self.snake in ("module", "precompute", "compile"), self.snake
            self.sc = StreamingCode2Wav(dec, batch=1, max_chunk=max(self.first_chunk, self.chunk), snake=self.snake)
            self.side = torch.cuda.Stream() if self.overlap else None  # None = the generation stream
            if self.c2w_graph:
                for n in sorted({self.first_chunk, self.chunk}):
                    self.graphs[n] = GraphedStep(self.sc, n, stream=torch.cuda.Stream())
        return self

    def uninstall(self):
        if isinstance(self.m.fast_generator, _Proxy):
            self.m.fast_generator = self.g

    # ------------------------------------------------------------------ helpers
    def _c2w(self, codes_bqn: torch.Tensor, n_pad: int) -> torch.Tensor:
        """Run one chunk on the current stream. codes [1, Q, n]; padded to n_pad (causal => padding only adds
        samples after the real ones, which are trimmed)."""
        n = codes_bqn.shape[-1]
        if n < n_pad:
            codes_bqn = F.pad(codes_bqn, (0, n_pad - n))
        if self.c2w_graph:
            wav = self.graphs[n_pad](codes_bqn).clone()
        else:
            wav = self.sc.step(codes_bqn)
        return wav[..., : n * self.sc.upsample]

    # ------------------------------------------------------------------ main loop
    def _generate(self, *a, **k):
        if not self.priority:
            return self._generate_impl(*a, **k)
        if self._hi is None:
            self._hi = torch.cuda.Stream(priority=-100)  # clamped to the device's highest priority
        prev = torch.cuda.current_stream()
        self._hi.wait_stream(prev)
        with torch.cuda.stream(self._hi):
            out = self._generate_impl(*a, **k)
        prev.wait_stream(self._hi)
        return out

    @torch.inference_mode()
    def _generate_impl(self, inputs_embeds, attention_mask, trailing_text_hidden, tts_pad_embed, max_new_tokens,
                  eos_token_id, suppress_tokens, cfg):
        g = self.g
        torch.cuda.synchronize()
        t_entry = time.perf_counter()
        main = torch.cuda.current_stream()
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_start.record(main)

        # ---- identical to FastTalkerGenerator.generate up to the decode loop ----
        B, L, _ = inputs_embeds.shape
        assert B == 1, "streaming runner: batch 1"
        dev = g.device
        engine = getattr(g, "engine", None)          # prefill_lab.PrefillGenerator: graph / prefix-KV prefill
        lengths = [L] if engine is not None else attention_mask.sum(-1).tolist()   # B = 1: no padding, skip the sync
        max_frames = max(max_new_tokens - 1, 1)
        need_len = max(lengths) + max_frames + 1
        trailing_len = trailing_text_hidden.shape[1] + 1
        st = g._get_state(B, need_len, max_frames, trailing_len, cfg)
        if engine is not None:
            g._seed.fill_(int(torch.randint(0, 2**40, (1,)).item()))
            engine.prefill(st, inputs_embeds, attention_mask, trailing_text_hidden, tts_pad_embed, eos_token_id,
                           suppress_tokens, cfg)
        else:
            trailing_len = st["trailing_len"]
            st["seqlens"].zero_(); st["step"].zero_(); st["n_gen"].zero_()
            st["seen"].zero_(); st["finished"].zero_()
            st["suppress"].zero_(); st["suppress"][0, suppress_tokens] = True
            st["eos_onehot"].zero_(); st["eos_onehot"][0, eos_token_id] = True
            st["eos_t"].fill_(eos_token_id)
            st["trailing"].copy_(tts_pad_embed.expand(B, trailing_len, -1))
            T = trailing_text_hidden.shape[1]
            st["trailing"][:, :T] = trailing_text_hidden
            g._seed.fill_(int(torch.randint(0, 2**40, (1,)).item()))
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
            logits = g.linear(h[:, -1], g.codec_head).float()  # AMD: quant-aware GEMV (W8 codec head)
            st["tok"].copy_(g._talker_sample(logits, st, cfg))
            st["past_hidden"].copy_(h)
        ev_prefill = torch.cuda.Event(enable_timing=True)
        ev_prefill.record(main)

        # ---- streaming decode loop ----
        graph = st.get("graph")
        if self.decode:
            if self.init_state is None:
                self.sc.reset()
            else:
                restore_state(self.sc, self.init_state)
        Q = st["codes"].shape[2]
        cb = self.m.speech_tokenizer.model.config.decoder_config.codebook_size
        R = self.lag + 1
        fin_host = torch.zeros(R, dtype=torch.bool, pin_memory=torch.cuda.is_available())
        fin_ev = [torch.cuda.Event() for _ in range(R)]
        frame_ev: List[torch.cuda.Event] = []
        wavs, chunk_ev, chunk_frames = [], [], []
        emitted, n_frames, k = 0, None, 0

        def emit(n_real, n_pad):
            nonlocal emitted
            ev = torch.cuda.Event()
            ev.record(main)
            side = self.side
            if side is None or (self.first_serial and emitted == 0):
                side = main
            with torch.cuda.stream(side):
                side.wait_event(ev)
                c = st["codes"][:, emitted : emitted + n_real, :].transpose(1, 2)  # [1, Q, n]
                c = torch.where(c >= cb, torch.zeros_like(c), c)  # frames past EOS carry the EOS id
                w = self._c2w(c, n_pad)
                done = torch.cuda.Event(enable_timing=True)
                done.record(side)
            if self.on_chunk is not None:  # AMD demo: hand the chunk to a consumer (it waits on ``done``)
                self.on_chunk(w, done, n_real)
            wavs.append(w)
            chunk_ev.append(done)
            chunk_frames.append(n_real)
            emitted += n_real

        while k < max_frames:
            if self.sync == "item" and st["finished"].all().item():
                n_frames = k
                break
            if graph is not None:
                graph.replay()
            else:
                g._step(st, cfg)
            e = torch.cuda.Event(enable_timing=True)
            e.record(main)
            frame_ev.append(e)
            k += 1
            if self.sync == "lag":
                s = (k - 1) % R
                fin_host[s].copy_(st["finished"].all(), non_blocking=True)
                fin_ev[s].record(main)
                j = k - 1 - self.lag  # frame whose flag we read now (lag frames behind)
                if j >= 0:
                    fin_ev[j % R].synchronize()
                    if bool(fin_host[j % R]):
                        break
            if self.decode:
                want = self.first_chunk if emitted == 0 else self.chunk
                if k - emitted >= want:
                    emit(want, want)
        if n_frames is None:
            # frames recorded after EOS carry tok == eos in codebook 0; reference n_frames = first such index
            c0 = st["codes"][0, :k, 0]
            hit = (c0 == eos_token_id).nonzero()
            n_frames = int(hit[0, 0]) if hit.numel() else k
        if self.decode and n_frames > emitted:
            rest = n_frames - emitted
            while rest > 0:
                n = min(rest, self.chunk)
                emit(n, self.chunk)
                rest -= n
        torch.cuda.synchronize()
        t_end = time.perf_counter()

        # ---- bookkeeping ----
        info = dict(frames=n_frames, frames_computed=k, t_entry=t_entry, t_end=t_end,
                    prefill_ms=ev_start.elapsed_time(ev_prefill))
        if n_frames > 0:
            last = frame_ev[n_frames - 1]
            info["gen_ms"] = ev_prefill.elapsed_time(last)
            info["gen_ms_per_frame"] = info["gen_ms"] / n_frames
        if self.decode:
            wav = torch.cat(wavs, dim=-1)[..., : n_frames * self.sc.upsample] if wavs else None
            info["wav"] = wav
            info["chunk_ready_ms"] = [ev_start.elapsed_time(e) for e in chunk_ev]  # GPU timeline, from loop entry
            info["chunk_frames"] = chunk_frames
            info["first_audio_ms"] = info["chunk_ready_ms"][0] if chunk_ev else None
            # last audio that belongs to a real frame
            acc, last_ms = 0, None
            for f, ms in zip(chunk_frames, info["chunk_ready_ms"]):
                if acc < n_frames:
                    last_ms = ms
                acc += f
            info["last_audio_ms"] = last_ms
        self.last = info
        if self.on_done is not None:
            self.on_done(info)
        return st["codes"][:, :n_frames].clone(), st["hiddens"][:, :n_frames].clone()


def snapshot_state(sc: StreamingCode2Wav) -> dict:
    """Copy of the streaming decoder state (conv history, transformer K/V window, position)."""
    return dict(conv={k: v.clone() for k, v in sc._conv_state.items()},
                kv=[[k.clone(), v.clone()] for k, v in sc._kv], pos=sc.pos.clone())


def restore_state(sc: StreamingCode2Wav, s: dict) -> None:
    for k, v in s["conv"].items():
        sc._conv_state[k].copy_(v)
    for (k, v), (k0, v0) in zip(sc._kv, s["kv"]):
        k.copy_(k0)
        v.copy_(v0)
    sc.pos.copy_(s["pos"])


@torch.inference_mode()
def prime_state(sc: StreamingCode2Wav, ref_codes: torch.Tensor) -> dict:
    """Step the decoder through the reference codes [T, Q] (voice-clone ICL prompt) and return the state."""
    sc.reset()
    c = ref_codes.t().unsqueeze(0).to(sc.device)  # [1, Q, T]
    t = 0
    while t < c.shape[-1]:
        n = min(sc.max_chunk, c.shape[-1] - t)
        sc.step(c[..., t : t + n])
        t += n
    return snapshot_state(sc)


def generate_timed(tts, gen_kwargs: dict, runner: Optional[StreamingRunner], seed: int):
    """Calls tts.model.generate; returns (codes, info) with host_pre_ms = Python/text work before the loop."""
    torch.manual_seed(seed)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    codes, _ = tts.model.generate(**gen_kwargs)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    info = dict(runner.last) if runner is not None else {}
    info["wall_ms"] = (t1 - t0) * 1000
    if "t_entry" in info:
        info["host_pre_ms"] = (info["t_entry"] - t0) * 1000
        if info.get("first_audio_ms") is not None:
            info["ttfa_ms"] = info["host_pre_ms"] + info["first_audio_ms"]
    return codes[0], info
