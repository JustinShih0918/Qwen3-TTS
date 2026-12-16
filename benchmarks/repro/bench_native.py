# coding=utf-8
"""Native (HF `generate`) vs team fast path vs our configs, measured with the SAME end-to-end method.

Uses benchmarks/bench_e2e.py's run_once (the team's measurement of the native baseline: tokenize -> m.generate ->
speech_tokenizer.decode, wall time with cuda syncs), so the native number and ours come from one procedure in one
session. The repro harness cannot time mode 'hf' (FrameControl needs FastTalkerGenerator), hence this script.

  python benchmarks/repro/bench_native.py hf            # native Qwen3-TTS (HF generate)
  python benchmarks/repro/bench_native.py fast          # team BF16 fast path
  python benchmarks/repro/bench_native.py kopt+c2w      # any config of --suite; "+c2w" appends fast_c2w:install
Run each config in its own process (run_native_ct.sh does). Sampled decoding, so frame counts differ per run: compare
talker ms/step (per frame) and RTF (wall / audio seconds), not totals.
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
B = HERE.parent
for p in (B, B / "quant_lab", B / "cp_reuse_lab", B / "kopt_lab", B / "speed_lab", B / "c2w_lab", B / "arch_lab", HERE):
    sys.path.insert(0, str(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--suite", default=str(B / "speed_lab" / "suite_speed.json"))
    ap.add_argument("--cache", default=str(HERE / "cache"))
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--cases", default="short,medium,long")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    import torch
    import bench_e2e as E

    name = args.config
    if name in ("hf", "fast"):
        from common import DEFAULT_MODEL, configure, load
        tts = configure(load(os.environ.get("MODEL_DIR", DEFAULT_MODEL), "flash_attention_2"), name)
        info = dict(kind="team", mode=name)
    else:
        import harness_common as H
        c2w = name.endswith("+c2w")
        base = name[: -len("+c2w")] if c2w else name
        suite = H.load_suite(args.suite)
        config = dict(next(c for c in suite["configs"] if c["name"] == base))
        if c2w:
            config["post_install"] = list(config["post_install"]) + ["fast_c2w:install"]
        for k, v in config["env"].items():
            os.environ[k] = str(v)
        index = json.load(open(Path(args.cache) / "index.json"))
        qpath = index.get(base, {}).get("qstore")
        if config.get("lab", "bf16") != "bf16":
            assert qpath, f"no quantization cache for {base}: run run_suite.py prepare first"
        tts = H.load_model()
        installed = H.install_config(tts, config, torch.load(qpath) if qpath else {})
        info = dict(kind="ours", base=base, c2w=c2w, installed=installed, env=config["env"])

    gen_kwargs = tts._merge_generate_kwargs(max_new_tokens=2048)
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    for _ in range(2):  # warmup: graph capture, Triton JIT / autotune
        E.run_once(tts, *E.TEXTS["short"], 1, gen_kwargs)
    dec = tts.model.speech_tokenizer.model.decoder
    gd = getattr(dec, "_bucket_graphs", None)
    if gd is not None:  # fused Code2Wav: capture every length bucket (+ Triton autotune) once, as a server would at start
        nq = dec.config.num_quantizers
        with torch.inference_mode():
            for T in tuple(gd.BUCKETS) + (gd.BUCKETS[-1] + 64,):  # the last one: > 336 frames -> eager FastVocoder
                dec(torch.zeros(1, nq, T, dtype=torch.long, device="cuda"))
        torch.cuda.synchronize()
    print(f"[{name}] warmup {time.perf_counter() - t0:.1f}s", flush=True)

    out = dict(config=name, info=info, gpu=torch.cuda.get_device_name(), cases={})
    for case in args.cases.split(","):
        text, lang, spk = E.TEXTS[case]
        rows = []
        for it in range(args.iters):
            torch.manual_seed(args.seed + it)
            rows.append(E.run_once(tts, text, lang, spk, 1, gen_kwargs)[0])
        s = dict(
            frames=statistics.mean(r["frames"][0] for r in rows),
            audio_sec=statistics.mean(r["audio_sec"] for r in rows),
            talker_ms_per_frame=statistics.median(r["talker"] / r["frames"][0] * 1000 for r in rows),
            decode_ms=statistics.median(r["decode"] * 1000 for r in rows),
            total_s=statistics.median(r["total"] for r in rows),
            rtf=statistics.median(r["total"] / r["audio_sec"] for r in rows),
            rows=rows,
        )
        out["cases"][case] = s
        print(f"[{name}][{case:6s}] frames={s['frames']:.0f} audio={s['audio_sec']:.2f}s  "
              f"talker {s['talker_ms_per_frame']:.2f} ms/frame  decode {s['decode_ms']:.1f} ms  RTF {s['rtf']:.4f}",
              flush=True)
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
