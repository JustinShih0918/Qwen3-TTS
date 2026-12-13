"""CPU test (fp64, random small decoder from arch_lab tests): rows of RowStreamingCode2Wav that start at different times,
are reset mid-run and moved between slots produce exactly what a solo stream of the same row produces."""
import os
import sys

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "arch_lab"))
sys.path.insert(0, os.path.join(HERE, "..", "arch_lab", "tests"))

from c2w_batch import RowStreamingCode2Wav  # noqa: E402
from stream_c2w import StreamingCode2Wav  # noqa: E402
from test_stream_c2w import make_decoder  # noqa: E402


def solo(dec, codes, chunk):
    sc = StreamingCode2Wav(dec, batch=1, max_chunk=chunk)
    out = [sc.step(codes[None, :, t:t + chunk]) for t in range(0, codes.shape[-1], chunk)]
    return torch.cat(out, -1)[0]


def test_rows_with_offsets_reset_and_move():
    torch.manual_seed(0)
    dec = make_decoder(small=True, window=8)
    Q, cb, chunk, B = 16, dec.config.codebook_size, 2, 3
    up = int(dec.total_upsample)
    T = 14
    streams = {i: torch.randint(0, cb, (Q, T)) for i in range(4)}
    rs = RowStreamingCode2Wav(dec, batch=B, max_chunk=chunk)
    # schedule (steps of `chunk` frames): stream 0 in row 0 from step 0 (ends after step 6); stream 1 in row 1 from step 2;
    # stream 2 in row 2 from step 1, cut after step 3; row 2 is reset and takes stream 3 from step 5; at step 8 stream 3 is
    # moved from row 2 to the freed row 0 (engine compaction) and row 2 is reset. Idle rows are fed random codes.
    plan = {0: (0, 0), 1: (1, 2), 2: (2, 1)}            # stream -> (row, start step)
    out = {i: [] for i in streams}
    row_of = {0: 0, 1: 1, 2: 2}
    started = set()
    end = {0: 7, 2: 4}
    for step in range(12):
        if step == 5:
            rs.reset_rows([2]); row_of[3] = 2; plan[3] = (2, 5)
        if step == 8:
            rs.move_row(2, 0); rs.reset_rows([2]); row_of[3] = 0
        codes = torch.randint(0, cb, (B, Q, chunk))      # idle rows get junk
        active = {}
        for s, (row, st) in plan.items():
            if s in end and step >= end[s]:
                continue
            if step < st:
                continue
            k = step - st
            if k * chunk >= T:
                continue
            if s not in started:
                if s != 3:
                    rs.reset_rows([row_of[s]])
                started.add(s)
            codes[row_of[s]] = streams[s][:, k * chunk:(k + 1) * chunk]
            active[s] = row_of[s]
        wav = rs.step(codes)
        for s, row in active.items():
            out[s].append(wav[row, 0])
    for s, chunks in out.items():
        got = torch.cat(chunks)
        ref = solo(dec, streams[s][:, :got.numel() // up], chunk)[0]
        rel = ((got - ref).abs().max() / ref.abs().max()).item()
        assert got.numel() == ref.numel() and rel < 1e-6, (s, rel)
