# coding=utf-8
"""Continuous batching WITH audio: batch_lab's BatchEngine (codes) + an aligned, batched, exact streaming Code2Wav stage.

Design (HANDOFF §6 #2; batch_lab/09-batch-serving: "Code2Wav not connected to the engine")
-------------------------------------------------------------------------------------------
* ``AudioStage`` owns one ``RowStreamingCode2Wav`` (batch_lab, per-row exact streaming state) with ``rows`` slots and one
  CUDA Graph for chunk K (all rows advance K frames per replay). impl ``fused`` = the c2w_lab fused vocoder on top of it,
  ``compile`` = the existing graphed path with torch.compile'd SnakeBeta (reference).
* Every K engine steps (a "boundary") the stage decodes K frames for every request that has K undecoded frames
  (requests advance one frame per engine step, so after the first boundary a started request always has exactly K
  new ones). Requests that have not started yet ride along with zero codes and are reset to the zero state afterwards
  (exact: they had never been advanced). Finished requests are flushed: remainder zero-padded to K (causal, the padded
  samples are cut), then the slot is reset and the last slot is moved into it (``move_row``) to keep slots compact.
* Requests get a c2w slot at the boundary after admission. ``rows`` = bmax + 2 spare slots so that requests finishing
  in the K steps before a boundary do not block new ones.
* overlap (``fused_ov`` / ``compile_ov``): the replay runs on a side stream, concurrent with the generation steps;
  ``SA_PRIO=1`` additionally runs the engine on a high-priority stream (the block scheduler prefers its kernels).
* Timing: the Code2Wav replay runs on the generation stream between engine steps; its completion is detected by polling a
  CUDA event once per engine step (no pipeline stall), which stamps per request the time to first AUDIO (arrival ->
  first decoded chunk ready on the GPU, observed by the host) and the time its last chunk is ready. c2w_ms_per_boundary
  is the GPU time of the replay (CUDA events).

usage: python serve_audio.py <out.json>   env: SA_BMAX=8 SA_RATES=5,20,40 SA_N=48 SA_K=4 SA_MAXF=400 SA_MODE=bsk
             SA_IMPLS=none,compile,fused (+ fused_ov / compile_ov: side-stream overlap)  SA_PRIO=1 (engine on hi-prio stream)
"""
import json, os, random, statistics, sys, time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "batch_lab"))
sys.path.insert(0, os.path.join(HERE, "..", "arch_lab"))

import bcommon as BC  # noqa: E402
import engine as E  # noqa: E402
from c2w_batch import RowStreamingCode2Wav  # noqa: E402
from stream_c2w import GraphedStep  # noqa: E402
from fast_c2w import fused_class  # noqa: E402


class AudioStage:
    def __init__(self, dec, rows: int, K: int, impl: str = "fused", overlap: bool = False):
        self.K, self.rows, self.impl = K, rows, impl
        # overlap: replay on a side stream (the codes come from the host, so there is no dependency on the generation
        # stream); the generation keeps its stream, the Code2Wav kernels fill the gaps between its small kernels
        self.side = torch.cuda.Stream() if overlap else None
        if impl in ("fused", "fused_cf"):
            self.sc = fused_class(RowStreamingCode2Wav)(dec, batch=rows, max_chunk=K, compile_front=impl == "fused_cf")
        else:
            self.sc = RowStreamingCode2Wav(dec, batch=rows, max_chunk=K, snake=impl)
        self.g = GraphedStep(self.sc, K)
        self.up = int(dec.total_upsample)
        self.Q = dec.config.num_quantizers
        self.slots = [None] * rows
        self.waiting = []
        self.codes_h = torch.zeros(rows, self.Q, K, dtype=torch.long, pin_memory=True)
        self.codes_d = torch.zeros(rows, self.Q, K, dtype=torch.long, device=self.sc.device)
        self.pending, self.h2d_done = [], None
        self.stats = dict(boundaries=0, c2w_ms=0.0, flushes=0, max_backlog=0, slot_waits=0)
        self.sc.reset_rows(list(range(rows)))

    def admit(self, r):
        r.dec, r.audio_chunks, r.t_audio_first, r.t_audio_last = 0, 0, None, None
        self.waiting.append(r)

    def _assign(self):
        while self.waiting:
            try:
                s = self.slots.index(None)
            except ValueError:
                self.stats["slot_waits"] += 1
                return
            r = self.waiting.pop(0)
            self.slots[s], r.c2w = r, s

    def busy(self):
        return bool(self.waiting) or any(r is not None for r in self.slots) or bool(self.pending)

    def boundary(self, clock, t0):
        self._assign()
        K, ch = self.K, self.codes_h
        if self.h2d_done is not None:
            self.h2d_done.synchronize()  # previous boundary's replay (and its H2D read of codes_h) is done
            self.h2d_done = None
        ch.zero_()
        take = {}
        fresh = []
        for s, r in enumerate(self.slots):
            if r is None:
                continue
            avail = len(r.codes) - r.dec
            self.stats["max_backlog"] = max(self.stats["max_backlog"], avail)
            if avail >= K or (r.done and avail > 0):
                n = min(K, avail)
                ch[s, :, :n] = torch.stack(r.codes[r.dec:r.dec + n], 1).clamp(min=0)
                take[s] = n
            elif r.dec == 0:
                fresh.append(s)  # not started: rides along, reset afterwards (exact)
            elif not r.done:
                raise RuntimeError("started request without K new frames at a boundary (engine/stage out of step)")
        # every Code2Wav state op (replay, reset_rows, move_row) goes on one stream: with overlap the side stream
        with torch.cuda.stream(self.side or torch.cuda.current_stream()):
            if not take:
                self._finish(fresh)
                return
            ea, eb = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ea.record()
            self.g(self.codes_d.copy_(ch, non_blocking=True))
            eb.record()
            self.stats["boundaries"] += 1
            reqs = []
            for s, n in take.items():
                r = self.slots[s]
                r.dec += n
                r.audio_chunks += 1
                reqs.append(r)
            self.pending.append((ea, eb, reqs))
            self._finish(fresh)
        # the pinned codes buffer is reused by the next boundary: make sure this H2D copy has been consumed
        self.h2d_done = eb

    def poll(self, clock, t0, block=False):
        """stamp audio-ready times of finished Code2Wav replays (event query each engine step; no pipeline stall)."""
        while self.pending:
            ea, eb, reqs = self.pending[0]
            if block:
                eb.synchronize()
            elif not eb.query():
                return
            now = clock() - t0
            self.stats["c2w_ms"] += ea.elapsed_time(eb)
            for r in reqs:
                if r.t_audio_first is None:
                    r.t_audio_first = now
                r.t_audio_last = now
            self.pending.pop(0)

    def _finish(self, fresh):
        free = [s for s, r in enumerate(self.slots) if r is not None and r.done and r.dec >= len(r.codes)]
        if fresh or free:
            self.sc.reset_rows(fresh + free)
        for s in sorted(free, reverse=True):
            self.slots[s] = None
            self.stats["flushes"] += 1
            last = max((i for i, r in enumerate(self.slots) if r is not None), default=-1)
            if last > s:  # compact: keep occupied slots in a prefix
                self.sc.move_row(last, s)
                self.sc.reset_rows([last])
                self.slots[s], self.slots[last] = self.slots[last], None
                self.slots[s].c2w = s


class AudioEngine(E.BatchEngine):
    def __init__(self, *a, stage: AudioStage = None, **k):
        super().__init__(*a, **k)
        self.stage = stage

    def admit(self, r, now):
        super().admit(r, now)
        if self.stage is not None:
            self.stage.admit(r)

    def step(self, now_fn=None):
        nv = torch.cuda.nvtx
        nv.range_push("engine_step")
        super().step(now_fn)
        nv.range_pop()
        if self.stage is not None:
            self.stage.poll(self.clock, self._t0)
            if self.stats["steps"] % self.stage.K == 0:
                nv.range_push("c2w_boundary")
                self.stage.boundary(self.clock, self._t0)
                nv.range_pop()

    def serve(self, requests, realtime=True, max_wall=600.0):
        self._t0 = self.clock()
        out = super().serve(requests, realtime=realtime, max_wall=max_wall)
        if self.stage is not None:
            with torch.inference_mode():
                while self.stage.busy():
                    self.stage.boundary(self.clock, self._t0)
                    self.stage.poll(self.clock, self._t0, block=True)
        return out


def capture_inputs(tts, texts, maxf):
    g = tts.model.fast_generator
    got, real = [], g.generate

    def stub(**kw):
        got.append(kw)
        B = kw["inputs_embeds"].shape[0]
        return (torch.zeros(B, 1, 16, dtype=torch.long, device="cuda"), torch.zeros(B, 1, g.H, dtype=g.dtype, device="cuda"))
    g.generate = stub
    try:
        for t, l, s in texts:
            tts.model.generate(**BC.gen_args(tts, maxf, 1, texts=[(t, l, s)]) | dict(min_new_tokens=2))
    finally:
        g.generate = real
    reqs = []
    for kw in got:
        m = kw["attention_mask"][0].bool()
        reqs.append(dict(emb=kw["inputs_embeds"][:, m].contiguous(), trailing=kw["trailing_text_hidden"].contiguous(),
                         pad=kw["tts_pad_embed"], eos=kw["eos_token_id"], suppress=kw["suppress_tokens"], cfg=kw["cfg"]))
    return reqs


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/serve_audio.json"
    mode = os.environ.get("SA_MODE", "bsk")
    bmax = int(os.environ.get("SA_BMAX", 8))
    rates = [float(x) for x in os.environ.get("SA_RATES", "5,20,40").split(",")]
    N = int(os.environ.get("SA_N", 48))
    K = int(os.environ.get("SA_K", 4))
    impls = os.environ.get("SA_IMPLS", "none,compile,fused").split(",")
    maxf = int(os.environ.get("SA_MAXF", 400))
    from qlab import EVAL
    from labbase import TEXTS
    tts = BC.load(os.environ["MODEL_DIR"])
    dec = tts.model.speech_tokenizer.model.decoder
    res = dict(mode=mode, bmax=bmax, K=K, n=N, device=torch.cuda.get_device_name(), runs={})
    prio = os.environ.get("SA_PRIO", "0") == "1"
    hi = torch.cuda.Stream(priority=torch.cuda.Stream.priority_range()[1]) if prio else None
    res["prio"] = prio
    import contextlib
    with torch.inference_mode(), (torch.cuda.stream(hi) if hi is not None else contextlib.nullcontext()):
        g = BC.install_mode(tts, mode)
        tmpl = capture_inputs(tts, list(EVAL) + [TEXTS["short"], TEXTS["medium"]], maxf)
        cfg = tmpl[0]["cfg"]
        buckets = tuple(b for b in (1, 2, 4, 8) if b <= bmax)
        eng = AudioEngine(g, tmpl[0]["pad"], tmpl[0]["eos"], tmpl[0]["suppress"], cfg, bmax=bmax, buckets=buckets,
                          max_len=1024, max_trailing=256, use_graph=True, lag=2)
        eng.warmup()
        stages = {impl: (None if impl == "none" else
                         AudioStage(dec, bmax + 2, K, impl.replace("_ov", ""), overlap=impl.endswith("_ov")))
                  for impl in impls}

        def mk(rate, n):
            rnd = random.Random(int(rate * 100) + bmax)
            t, reqs = 0.0, []
            for i in range(n):
                t += rnd.expovariate(rate)
                p = tmpl[i % len(tmpl)]
                reqs.append(E.Request(rid=i, inputs_embeds=p["emb"], trailing=p["trailing"], max_frames=maxf, arrival=t))
            return reqs
        for impl in impls:  # warm-up: cuBLAS / allocator / prefill paths, every impl once (not measured)
            eng.stage = stages[impl]
            eng.serve(mk(100.0, 2 * bmax), realtime=False)
        for rate in rates:
            for impl in impls:  # same arrivals for every impl
                eng.stage = stages[impl]
                reqs = mk(rate, N)
                for k in eng.stats:
                    eng.stats[k] = {} if k == "by_bucket" else 0
                if eng.stage is not None:
                    for k in eng.stage.stats:
                        eng.stage.stats[k] = 0.0 if k == "c2w_ms" else 0
                torch.manual_seed(int(rate))
                nsys = os.environ.get("SA_NSYS", "0") == "1"  # nsys --capture-range=cudaProfilerApi: measured serves only
                if nsys:
                    torch.cuda.synchronize()
                    torch.cuda.profiler.start()
                eng.serve(reqs, realtime=True)
                if nsys:
                    torch.cuda.synchronize()
                    torch.cuda.profiler.stop()
                frames = sum(len(r.codes) for r in reqs)
                q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]
                if eng.stage is None:
                    end = max(r.t_done for r in reqs)
                    ttfa = [(r.t_first - r.arrival) * 1000 for r in reqs]
                else:
                    assert all(r.dec == len(r.codes) for r in reqs), "audio stage did not decode every frame"
                    end = max(r.t_audio_last for r in reqs)
                    ttfa = [(r.t_audio_first - r.arrival) * 1000 for r in reqs]
                span = end - min(r.arrival for r in reqs)
                row = dict(impl=impl, rate=rate, frames=frames, frames_per_s=frames / span, audio_x=frames * 0.08 / span,
                           ttfa_p50=q(ttfa, 0.5), ttfa_p95=q(ttfa, 0.95), steps=eng.stats["steps"],
                           prefill_ms_mean=eng.stats["prefill_s"] * 1000 / max(1, eng.stats["prefills"]))
                if eng.stage is not None:
                    st = eng.stage.stats
                    row.update(c2w_boundaries=st["boundaries"], c2w_ms_per_boundary=st["c2w_ms"] / max(1, st["boundaries"]),
                               c2w_share=st["c2w_ms"] / 1000 / span, max_backlog=st["max_backlog"], slot_waits=st["slot_waits"])
                res["runs"][f"{impl}|{rate}"] = row
                print(json.dumps(row), flush=True)
    print("| impl | req/s | frames/s ↑ | audio x ↑ | first audio p50 ms ↓ | p95 ms ↓ | c2w ms/boundary ↓ | c2w share |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in res["runs"].values():
        print(f"| {r['impl']} | {r['rate']:g} | {r['frames_per_s']:.0f} | {r['audio_x']:.0f} | {r['ttfa_p50']:.0f} | "
              f"{r['ttfa_p95']:.0f} | {r.get('c2w_ms_per_boundary', 0):.2f} | {r.get('c2w_share', 0):.0%} |")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
