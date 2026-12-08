# coding=utf-8
"""End-to-end latency / throughput benchmark for Qwen3-TTS inference.

Measures, per request:
  * talker stage  (text -> codec tokens, autoregressive; includes code predictor)
  * decode stage  (codec tokens -> waveform, speech tokenizer decoder)
and reports frames/s and RTF (real-time factor = wall time / audio seconds; lower is better).

Usage:
  python benchmarks/bench_e2e.py --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --iters 3
  python benchmarks/bench_e2e.py --batch 4
  python benchmarks/bench_e2e.py --greedy --dump-codes /tmp/ref.pt   # for correctness checks
"""
import argparse
import json
import statistics
import time

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from common import DEFAULT_MODEL, configure, load, peak_mem_gb  # noqa: E402

TEXTS = {
    "short": ("She said she would be here by noon.", "English", "Ryan"),
    "medium": (
        "其实我真的有发现，我是一个特别善于观察别人情绪的人。每次和朋友聊天的时候，我总能注意到他们细微的表情变化。",
        "Chinese",
        "Vivian",
    ),
    "long": (
        "Parallel programming is the art of splitting a problem into pieces that can run at the same time. "
        "On a modern GPU, thousands of threads execute together, but only if the work is large enough "
        "to keep them busy. When each step is tiny, the cost of launching kernels and running Python "
        "dominates, and the expensive hardware sits idle waiting for instructions.",
        "English",
        "Ryan",
    ),
}


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_once(tts, text, lang, spk, batch, gen_kwargs):
    texts = [text] * batch
    m = tts.model

    input_ids = tts._tokenize_texts([tts._build_assistant_text(t) for t in texts])
    sync()
    t0 = time.perf_counter()
    codes_list, _ = m.generate(
        input_ids=input_ids,
        instruct_ids=[None] * batch,
        languages=[lang] * batch,
        speakers=[spk] * batch,
        non_streaming_mode=True,
        **gen_kwargs,
    )
    sync()
    t1 = time.perf_counter()
    wavs, sr = m.speech_tokenizer.decode([{"audio_codes": c} for c in codes_list])
    sync()
    t2 = time.perf_counter()
    frames = [int(c.shape[0]) for c in codes_list]
    audio_sec = sum(len(w) for w in wavs) / sr
    return dict(talker=t1 - t0, decode=t2 - t1, total=t2 - t0, frames=frames, audio_sec=audio_sec), codes_list, wavs, sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--mode", default="hf", help="hf | fast-eager | fast-eager-triton | fast-graph | fast")
    ap.add_argument("--attn", default="flash_attention_2")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--cases", default="short,medium,long")
    ap.add_argument("--greedy", action="store_true", help="deterministic decoding (for correctness diffing)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--dump-codes", default=None, help="save generated codes to this .pt path")
    ap.add_argument("--save-wav", default=None, help="directory to save wavs")
    ap.add_argument("--json", default=None, help="write summary json here")
    args = ap.parse_args()

    tts = configure(load(args.model, args.attn), args.mode)

    gen_kwargs = tts._merge_generate_kwargs(max_new_tokens=args.max_new_tokens)
    if args.greedy:
        gen_kwargs.update(do_sample=False, subtalker_dosample=False)

    # warmup (includes CUDA-graph capture / triton JIT for the fast path)
    torch.manual_seed(args.seed)
    sync()
    t0 = time.perf_counter()
    run_once(tts, *TEXTS["short"], args.batch, gen_kwargs)
    sync()
    print(f"[{args.mode}] warmup (incl. capture/JIT): {time.perf_counter() - t0:.2f}s")

    summary = {}
    dumped = {}
    for case in args.cases.split(","):
        text, lang, spk = TEXTS[case]
        rows = []
        for it in range(args.iters):
            torch.manual_seed(args.seed + it)
            r, codes, wavs, sr = run_once(tts, text, lang, spk, args.batch, gen_kwargs)
            rows.append(r)
            if it == 0:
                dumped[case] = [c.cpu() for c in codes]
                if args.save_wav:
                    import os
                    import soundfile as sf

                    os.makedirs(args.save_wav, exist_ok=True)
                    sf.write(f"{args.save_wav}/{case}.wav", wavs[0], sr)
        tot_frames = [sum(r["frames"]) for r in rows]
        talker_fps = [f / r["talker"] for f, r in zip(tot_frames, rows)]
        s = dict(
            batch=args.batch,
            frames=statistics.mean(tot_frames),
            audio_sec=statistics.mean(r["audio_sec"] for r in rows),
            talker_s=statistics.median(r["talker"] for r in rows),
            decode_s=statistics.median(r["decode"] for r in rows),
            total_s=statistics.median(r["total"] for r in rows),
            talker_ms_per_step=statistics.median(r["talker"] / max(r["frames"]) * 1000 for r in rows),
            talker_frames_per_s=statistics.median(talker_fps),
            rtf=statistics.median(r["total"] / r["audio_sec"] for r in rows),
        )
        summary[case] = s
        print(
            f"[{args.mode}][{case:6s}] bs={args.batch} frames={s['frames']:.0f} audio={s['audio_sec']:.2f}s | "
            f"talker={s['talker_s']:.3f}s ({s['talker_ms_per_step']:.2f} ms/step, {s['talker_frames_per_s']:.1f} frames/s) "
            f"decode={s['decode_s']:.3f}s total={s['total_s']:.3f}s RTF={s['rtf']:.3f}"
        )

    print(f"[{args.mode}] peak GPU memory allocated: {peak_mem_gb():.2f} GiB")
    summary["_meta"] = dict(mode=args.mode, peak_mem_gib=peak_mem_gb())
    if args.dump_codes:
        torch.save(dumped, args.dump_codes)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
