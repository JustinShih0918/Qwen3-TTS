"""Batched streaming Code2Wav for continuous batching: one decoder state per *row*, rows at different positions.

arch_lab's StreamingCode2Wav decodes B streams that start together (one shared position counter). In a serving engine the
B rows are independent requests that join and leave at different times, so the sliding-window transformer needs a RoPE
position and a window mask per row, and rows must be resettable / movable (slot compaction) without touching the others.

RowStreamingCode2Wav (subclass, same exact-streaming math per row):
  * pos: int64 [B] frames decoded so far per row; RoPE gathered per row; window mask [B, 1, n, L] per row;
  * reset_rows(mask or indices): zero conv state, K/V window and position of those rows only;
  * move_row(src, dst): copy one row's whole state (engine compaction);
  * step(codes [B, Q, N]) advances every row by N (rows that are idle can be fed any code; reset them before reuse).
Exactness: for each row, the output equals a solo StreamingCode2Wav run of that row (tests/test_c2w_batch_cpu.py, fp64).
"""
from __future__ import annotations

import torch

from stream_c2w import StreamingCode2Wav


class RowStreamingCode2Wav(StreamingCode2Wav):
    def __init__(self, decoder, batch=8, max_chunk=16, max_frames=1 << 15, snake="precompute"):
        super().__init__(decoder, batch=batch, max_chunk=max_chunk, max_frames=max_frames, snake=snake)
        self.pos = torch.zeros(batch, dtype=torch.long, device=self.device)

    def _rope(self, n):
        idx = self.pos[:, None] + torch.arange(n, device=self.device)[None]           # [B, n]
        return self._cos[idx][:, None], self._sin[idx][:, None]                         # [B, 1, n, hd]

    def _mask(self, n):
        W = self.W
        L = W - 1 + n
        ar_l = torch.arange(L, device=self.device)[None]
        slot = self.pos[:, None] - (W - 1) + ar_l                                        # [B, L] global frame per KV slot
        q = self.pos[:, None] + torch.arange(n, device=self.device)[None]                # [B, n]
        ok = (slot[:, None, :] >= 0) & (slot[:, None, :] <= q[:, :, None]) & (slot[:, None, :] > q[:, :, None] - W)
        m = torch.zeros(self.B, n, L, device=self.device, dtype=self.dtype)
        return m.masked_fill(~ok, torch.finfo(self.dtype).min)[:, None]                 # [B, 1, n, L]

    def _rows(self, rows):
        if isinstance(rows, torch.Tensor) and rows.dtype == torch.bool:
            return rows.to(self.device)
        m = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        # pinned + non_blocking: a pageable H2D copy would cudaStreamSynchronize the current stream, i.e. wait for the
        # Code2Wav replay queued on it (c2w_lab/serve_audio.py side stream: 3-4 ms host stall per reset)
        idx = torch.as_tensor(rows, dtype=torch.long)
        if self.device.type == "cuda":
            idx = idx.pin_memory()
        idx = idx.to(self.device, non_blocking=True)
        m.index_fill_(0, idx, True)  # (m[idx] = True would copy the scalar from pageable memory: another sync)
        return m

    @torch.inference_mode()
    def reset_rows(self, rows):
        m = self._rows(rows)
        for t in self._conv_state.values():
            t.masked_fill_(m.view(-1, 1, 1), 0)
        for k, v in self._kv:
            k.masked_fill_(m.view(-1, 1, 1, 1), 0)
            v.masked_fill_(m.view(-1, 1, 1, 1), 0)
        self.pos.masked_fill_(m, 0)

    @torch.inference_mode()
    def move_row(self, src, dst):
        for t in self._conv_state.values():
            t[dst].copy_(t[src])
        for k, v in self._kv:
            k[dst].copy_(k[src]); v[dst].copy_(v[src])
        self.pos[dst] = self.pos[src]
