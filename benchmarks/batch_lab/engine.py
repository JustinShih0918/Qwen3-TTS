"""Continuous-batching serving engine on top of FastTalkerGenerator + bserve (B <= 8 concurrent requests).

FastTalkerGenerator.generate is a *static* batch: all rows start together, share one step counter and one min_new_tokens
counter, and the batch runs until the slowest row ends (finished rows keep computing). For serving we need requests that
arrive and leave independently. This engine keeps ``bmax`` slots of per-request state and:

* per-row step / n_gen / seqlen / seen / finished / trailing-text index (FG keeps step and n_gen as one shared scalar);
* admits a request into the first free slot with an eager BF16 prefill of that row only (same code path FG uses per row);
* decodes all active rows with one CUDA Graph per bucket size (default 1, 2, 4, 8) captured on prefix views [0:B] of the
  slot tensors, so every bucket shares the same state and KV storage;
* keeps active requests in slots [0, n) by moving the last active slot into a retired slot (copies only the used part of
  the Talker KV cache: 112 KiB per cached token, about 0.1 ms for 300 tokens); the CP cache is per-frame scratch;
* reads EOS / frames back with a lag of ``lag`` steps (non-blocking D2H into pinned buffers + events) instead of a blocking
  ``.item()`` every step; rows past EOS keep running for at most ``lag`` steps and their frames are dropped.

Output per request: codes [F, 16] (same layout as FG), per-frame host timestamps, admission / first-frame / finish times.
Sampling note: with do_sample the random numbers of a row depend on its slot index (Triton / kb_sample offsets use the row),
so a request's sampled codes differ from a solo run (same distribution). With greedy decoding a request's codes are
identical to running it alone, which tests/test_engine_cpu.py checks.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn.functional as TF

from qwen_tts.core.models import fast_generate as FG


MAXROWS = 16
_CONSTS = {}


def _consts(dev, G):
    """Process-wide constant CP tensors (never freed, never re-allocated): kopt_cp keeps raw pointers to g._cp_seqlens[step]."""
    key = (str(dev), G)
    if key not in _CONSTS:
        _CONSTS[key] = dict(seqlens=[torch.full((MAXROWS,), j, dtype=torch.int32, device=dev) for j in range(G + 1)],
                            pos_prefill=torch.arange(2, device=dev).view(1, 2).expand(MAXROWS, 2).contiguous(),
                            pos=[torch.full((MAXROWS, 1), j, dtype=torch.long, device=dev) for j in range(G + 1)])
    return _CONSTS[key]


@dataclass
class Request:
    rid: int
    inputs_embeds: torch.Tensor           # [1, n, H] unpadded prompt embeddings (talker input)
    trailing: torch.Tensor                # [1, T, H] trailing text hidden
    max_frames: int
    arrival: float = 0.0                  # seconds, relative to the engine start
    codes: List[torch.Tensor] = field(default_factory=list)
    frame_times: List[float] = field(default_factory=list)
    t_admit: Optional[float] = None
    t_first: Optional[float] = None
    t_done: Optional[float] = None
    slot: int = -1
    done: bool = False
    eos: bool = False


class BatchEngine:
    def __init__(self, g, tts_pad_embed, eos_token_id, suppress_tokens, cfg: FG.SamplingCfg, bmax=8, buckets=(1, 2, 4, 8),
                 max_len=2048, max_trailing=256, use_graph=True, lag=2, clock=time.perf_counter):
        self.g, self.cfg, self.bmax = g, cfg, bmax
        self.buckets = sorted(b for b in buckets if b <= bmax)
        assert self.buckets[-1] == bmax and bmax <= MAXROWS
        self.use_graph, self.lag, self.clock = use_graph, max(0, lag), clock
        dev, dt, H, V, G = g.device, g.dtype, g.H, g.V, g.G
        self.dev, self.H, self.V, self.G = dev, H, V, G
        t_k, t_v = g.talker_stack.alloc_cache(bmax, max_len)
        cp_k, cp_v = g.cp_stack.alloc_cache(bmax, G + 1)
        z = lambda *s, d=torch.long: torch.zeros(*s, dtype=d, device=dev)
        self.S = dict(t_k=t_k, t_v=t_v, cp_k=cp_k, cp_v=cp_v, seqlens=z(bmax, d=torch.int32), step=z(bmax), n_gen=z(bmax), tok=z(bmax),
                      past_hidden=z(bmax, 1, H, d=dt), trailing=z(bmax, max_trailing, H, d=dt), seen=z(bmax, V, d=torch.bool),
                      finished=z(bmax, d=torch.bool), frame=z(bmax, G))
        self.max_len, self.max_trailing = max_len, max_trailing
        self.suppress = z(1, V, d=torch.bool); self.suppress[0, suppress_tokens] = True
        self.eos_onehot = z(1, V, d=torch.bool); self.eos_onehot[0, eos_token_id] = True
        self.eos = eos_token_id
        self.eos_t = torch.tensor(eos_token_id, dtype=torch.long, device=dev)
        self.pad = tts_pad_embed.to(dev, dt).view(1, 1, H)
        g._seed = torch.zeros(1, dtype=torch.long, device=dev)
        # FastTalkerGenerator's CP path reads these (built per state in FG; here once). kopt_cp caches the RAW POINTER of
        # g._cp_seqlens[step] in its first Launch (the dangling-pointer problem of the correctness review, F1), so the tensors
        # must outlive every engine: one process-wide set with MAXROWS rows, each engine uses prefix views (same base pointer).
        c = _consts(dev, G)
        g._cp_seqlens = [t[:bmax] for t in c["seqlens"]]
        g._cp_pos_prefill = c["pos_prefill"][:bmax]
        g._cp_pos = [t[:bmax] for t in c["pos"]]
        self.graphs, self.pool = {}, None
        self.slots: List[Optional[Request]] = [None] * bmax
        self.n = 0
        pin = dev.type == "cuda"
        self.h_frame = [torch.zeros(bmax, G, dtype=torch.long, pin_memory=pin) for _ in range(self.lag + 1)]
        self.h_fin = [torch.zeros(bmax, dtype=torch.bool, pin_memory=pin) for _ in range(self.lag + 1)]
        self.events = [None] * (self.lag + 1)
        self.inflight = []                    # (ring index, [request or None per row], step time)
        self.stats = dict(steps=0, rows=0, bucket_rows=0, prefills=0, prefill_s=0.0, moves=0, by_bucket={})

    # ------------------------------------------------------------------------------------------------------------------
    def _view(self, B):
        S = self.S
        v = {k: (x[:B] if isinstance(x, torch.Tensor) else [c[:B] for c in x]) for k, x in S.items()}
        v["cp_seqlens"] = [t[:B] for t in self.g._cp_seqlens]
        return v

    def _sample_rows(self, logits, seen, n_gen, finished):
        cfg = self.cfg
        if cfg.repetition_penalty != 1.0:
            p = cfg.repetition_penalty
            logits = torch.where(seen, torch.where(logits < 0, logits * p, logits / p), logits)
        eos_block = (n_gen < cfg.min_new_tokens).view(-1, 1) & self.eos_onehot
        logits = logits.masked_fill(eos_block | self.suppress, float("-inf"))
        tok = self.g._sample(logits, cfg.do_sample, cfg.temperature, cfg.top_k, cfg.top_p, self.G - 1)
        tok = torch.where(finished, self.eos_t, tok)
        finished |= tok == self.eos_t
        seen.scatter_(1, tok.unsqueeze(1), True)
        n_gen += 1
        return tok

    def _step(self, B):
        """one frame for rows [0, B): CP for the current token, then one Talker step (all buffers static)."""
        g, v = self.g, self._view(B)
        g._seed += 1
        full = (g._cp_seqlens, g._cp_pos_prefill, g._cp_pos)
        g._cp_seqlens, g._cp_pos_prefill, g._cp_pos = v["cp_seqlens"], full[1][:B], [t[:B] for t in full[2]]
        try:
            codes, emb = g._code_predictor(v["past_hidden"], v["tok"], v["cp_k"], v["cp_v"], self.cfg)
        finally:
            g._cp_seqlens, g._cp_pos_prefill, g._cp_pos = full
        v["frame"].copy_(torch.cat([v["tok"].unsqueeze(1), codes], dim=1))
        idx = torch.clamp(v["step"], max=self.max_trailing - 1).view(B, 1, 1).expand(B, 1, self.H)
        x = emb + v["trailing"].gather(1, idx)
        h = g.talker_stack.forward(x, v["t_k"], v["t_v"], v["seqlens"], v["seqlens"].long().unsqueeze(1))
        v["seqlens"] += 1
        v["step"] += 1
        logits = FG.F.linear(h[:, -1], g.codec_head).float()
        tok = self._sample_rows(logits, v["seen"], v["n_gen"], v["finished"])
        v["tok"].copy_(tok)
        v["past_hidden"].copy_(h)

    def _graph(self, B):
        if not self.use_graph:
            return None
        if B in self.graphs:
            return self.graphs[B]
        S = self.S
        saved = {k: (x.clone() if isinstance(x, torch.Tensor) else None) for k, x in S.items()}
        seed = self.g._seed.clone()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                self._step(B)
        torch.cuda.current_stream().wait_stream(s)
        gr = torch.cuda.CUDAGraph()
        if self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(gr, pool=self.pool):
            self._step(B)
        torch.cuda.synchronize()
        for k, x in saved.items():
            if x is not None:
                S[k].copy_(x)
        self.g._seed.copy_(seed)
        self.graphs[B] = gr
        return gr

    def warmup(self):
        """capture every bucket before serving (captures run garbage steps on the current state; KV rows are rewritten by
        the next prefill, positions >= seqlen are never read)."""
        for B in self.buckets:
            self._graph(B)

    # ------------------------------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def admit(self, r: Request, now: float):
        g, S = self.g, self.S
        s = self.n
        assert s < self.bmax
        n = r.inputs_embeds.shape[1]
        T = r.trailing.shape[1]
        assert n + r.max_frames + self.lag + 2 <= self.max_len and T < self.max_trailing
        t0 = self.clock()
        S["seqlens"][s] = 0
        ks = [c[s:s + 1] for c in S["t_k"]]; vs = [c[s:s + 1] for c in S["t_v"]]
        pos = torch.arange(n, device=self.dev).view(1, n)
        h = g.talker_stack.forward(r.inputs_embeds.to(self.dev), ks, vs, S["seqlens"][s:s + 1], pos)
        S["seqlens"][s] = n
        S["step"][s] = 0; S["n_gen"][s] = 0; S["seen"][s] = False; S["finished"][s] = False
        S["trailing"][s] = self.pad[0]
        S["trailing"][s, :T] = r.trailing[0].to(self.dev)
        logits = FG.F.linear(h[:, -1], g.codec_head).float()
        tok = self._sample_rows(logits, S["seen"][s:s + 1], S["n_gen"][s:s + 1], S["finished"][s:s + 1])
        S["tok"][s] = tok[0]
        S["past_hidden"][s] = h[0, -1:]
        r.slot, r.t_admit = s, now
        self.slots[s] = r
        self.n += 1
        self.stats["prefills"] += 1
        self.stats["prefill_s"] += self.clock() - t0

    def _move(self, src, dst):
        """slot src -> dst (dst is free). Only the used prefix of the Talker KV cache is copied."""
        S = self.S
        L = int(S["seqlens"][src])
        for c in S["t_k"] + S["t_v"]:
            c[dst, :L].copy_(c[src, :L])
        for k in ("seqlens", "step", "n_gen", "tok", "past_hidden", "trailing", "seen", "finished"):
            S[k][dst].copy_(S[k][src])
        r = self.slots[src]
        self.slots[dst], self.slots[src] = r, None
        if r is not None:
            r.slot = dst
        self.stats["moves"] += 1

    def _retire(self, r: Request, now: float):
        s = r.slot
        r.done, r.t_done, r.slot = True, now, -1
        self.slots[s] = None
        last = self.n - 1
        if s != last:
            self._move(last, s)
        self.n -= 1

    def _collect(self, entry, now):
        ring, rows, _ = entry
        frame, fin = self.h_frame[ring], self.h_fin[ring]
        for b, r in enumerate(rows):
            if r is None or r.done:
                continue
            r.codes.append(frame[b].clone())
            r.frame_times.append(now)
            if r.t_first is None:
                r.t_first = now
            if bool(fin[b]) or len(r.codes) >= r.max_frames:
                r.eos = bool(fin[b])
                if r.eos and int(frame[b, 0]) == self.eos:          # defensive: never keep an EOS frame
                    r.codes.pop(); r.frame_times.pop()
                self._retire(r, now)

    def step(self, now_fn=None):
        """run one decode step for the active rows and process results that are `lag` steps old."""
        B = next(b for b in self.buckets if b >= self.n)
        gr = self._graph(B)
        if gr is not None:
            gr.replay()
        else:
            self._step(B)
        k = self.stats["steps"] % (self.lag + 1)
        S = self.S
        self.h_frame[k][:B].copy_(S["frame"][:B], non_blocking=True)
        self.h_fin[k][:B].copy_(S["finished"][:B], non_blocking=True)
        if self.dev.type == "cuda":
            ev = torch.cuda.Event(); ev.record(); self.events[k] = ev
        self.inflight.append((k, list(self.slots[:B]), None))
        self.stats["steps"] += 1; self.stats["rows"] += self.n; self.stats["bucket_rows"] += B
        self.stats["by_bucket"][B] = self.stats["by_bucket"].get(B, 0) + 1
        # rows that are already known finished must not be collected twice: _collect skips done requests
        while len(self.inflight) > self.lag:
            self._drain_one(now_fn)

    def _drain_one(self, now_fn=None):
        k, rows, _ = self.inflight.pop(0)
        if self.events[k] is not None:
            self.events[k].synchronize()
        self._collect((k, rows, None), (now_fn or self.clock)())

    def flush(self, now_fn=None):
        while self.inflight:
            self._drain_one(now_fn)

    # ------------------------------------------------------------------------------------------------------------------
    @torch.inference_mode()
    def serve(self, requests: List[Request], realtime=True, max_wall=600.0):
        """Serve requests with arrival times (seconds from start). realtime=False ignores arrival times (all queued at 0).
        Returns the requests with codes and timing filled in."""
        pending = sorted(requests, key=lambda r: r.arrival)
        t0 = self.clock()
        now = lambda: self.clock() - t0
        while pending or self.n or self.inflight:
            t = now()
            if t > max_wall:
                raise RuntimeError("serve timeout")
            # retirements are discovered in _collect; a slot freed there can be refilled right away
            while pending and self.n < self.bmax and (not realtime or pending[0].arrival <= t):
                # the inflight rows lists hold Request objects, so slot moves after admission do not confuse collection
                self.admit(pending.pop(0), t)
            if self.n == 0:
                if self.inflight:
                    self._drain_one(now)
                    continue
                if pending and realtime:
                    time.sleep(max(0.0, min(pending[0].arrival - now(), 0.002)))
                continue
            self.step(now)
        return requests
