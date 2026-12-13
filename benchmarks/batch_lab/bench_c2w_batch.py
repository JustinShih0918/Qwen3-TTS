"""Code2Wav cost vs batch size (GPU): how much batching B streams amortizes the decoder.

usage: python bench_c2w_batch.py <out.json>        env: C2W_B=1,2,4,8  C2W_N=1,2,4,8  C2W_SNAKES=precompute,compile  C2W_REP=30

For each snake mode, B and chunk N: RowStreamingCode2Wav (per-row exact streaming state) captured as one CUDA Graph per
(B, N) (arch_lab GraphedStep), GPU time per replay -> ms per step and ms per audio frame (= step / (B * N)).
Also the non-streaming batched decode (decoder(codes [B, 16, T]), eager, T = 150) for the per-frame compute floor, and
the arch_lab single-stream number for reference. Codes are real (one greedy medium utterance, tiled over rows).
"""
import json
import os
import statistics
import sys
import time

import torch

from c2w_batch import RowStreamingCode2Wav
from labbase import TEXTS, load
from stream_c2w import GraphedStep

OUT = sys.argv[1] if len(sys.argv) > 1 else "results/bench_c2w_batch.json"
Bs = [int(x) for x in os.environ.get("C2W_B", "1,2,4,8").split(",")]
Ns = [int(x) for x in os.environ.get("C2W_N", "1,2,4,8").split(",")]
SNAKES = os.environ.get("C2W_SNAKES", "precompute,compile").split(",")
REP = int(os.environ.get("C2W_REP", 30))


def gpu_ms(fn, rep=REP, warm=3):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(rep):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def main():
    tts = load(os.environ["MODEL_DIR"])
    dec = tts.model.speech_tokenizer.model.decoder
    text, lang, spk = TEXTS["medium"]
    ids = tts._tokenize_texts([tts._build_assistant_text(text)])
    kw = tts._merge_generate_kwargs(max_new_tokens=200)
    kw.update(do_sample=False, subtalker_dosample=False)
    codes, _ = tts.model.generate(input_ids=ids, instruct_ids=[None], languages=[lang], speakers=[spk], non_streaming_mode=True, **kw)
    c = codes[0].T.contiguous()                                   # [16, T]
    T = c.shape[1]
    res = dict(gpu=torch.cuda.get_device_name(), frames=T, stream={}, full={})
    with torch.inference_mode():
        for snake in SNAKES:
            for B in Bs:
                rs = RowStreamingCode2Wav(dec, batch=B, max_chunk=max(Ns), snake=snake)
                for N in Ns:
                    g = GraphedStep(rs, N)
                    inp = c[:, :N].unsqueeze(0).expand(B, -1, -1).contiguous()
                    ms = gpu_ms(lambda: g(inp))
                    res["stream"][f"{snake}|B{B}|N{N}"] = dict(ms_step=round(ms, 4), ms_per_frame=round(ms / (B * N), 4))
                    print(f"{snake:10s} B={B} N={N}: {ms:.3f} ms/step  {ms / (B * N):.4f} ms/frame", flush=True)
                del rs
                torch.cuda.empty_cache()
        for B in Bs:
            x = c.unsqueeze(0).expand(B, -1, -1).contiguous()
            ms = gpu_ms(lambda: dec(x), rep=10, warm=2)
            res["full"][f"B{B}"] = dict(ms=round(ms, 3), ms_per_frame=round(ms / (B * T), 4))
            print(f"full decode B={B} T={T}: {ms:.2f} ms  {ms / (B * T):.4f} ms/frame", flush=True)
    json.dump(res, open(OUT, "w"), indent=1)


if __name__ == "__main__":
    main()
