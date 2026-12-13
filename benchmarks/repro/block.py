"""One timing block = one config in one fresh process (spawned by run_suite.py; one process per (round, config)).

Measured per block (batch 1, sampling on, CUDA Graph unless the config's mode says otherwise):
  * fixed-length runs at F_short and F_long frames (EOS blocked by FrameControl, frame count asserted),
    alternated pairwise with the same seed so both lengths see the same conditions;
      - amortized ms/frame  = t(F_long) / F_long            (comparable with the old real_bench.py metric)
      - marginal  ms/frame  = (t(F_long) - t(F_short)) / (F_long - F_short)   (steady-state decode; prefill,
        prompt embedding and per-call overheads cancel)
      - fixed overhead ms   = t(F_short) - F_short * marginal                  (prefill + per-call cost)
  * GPU telemetry over the whole measured window.
  * optional e2e (natural EOS, RTF, TTFA proxy) on the suite's texts.

Wall time = perf_counter around generate() with torch.cuda.synchronize() on both sides: it includes host overhead,
which is part of the implementation (the decode loop syncs once per frame on `finished.all().item()`).
"""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness_common as H  # noqa: E402
from telemetry import Telemetry  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--qstore", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    suite = H.load_suite(args.suite)
    config = next(c for c in suite["configs"] if c["name"] == args.config)
    T = suite["timing"]
    if config["mode"] == "hf":
        sys.exit("mode 'hf' is not supported for timing: FrameControl needs FastTalkerGenerator")
    env = H.environment(os.environ.get("REPO_DIR"))
    if env.get("other_gpu_processes"):
        print(f"WARNING other GPU processes: {env['other_gpu_processes']}", flush=True)

    t_load = time.perf_counter()
    tts = H.load_model()
    qstore = torch.load(args.qstore) if args.qstore else {}
    installed = H.install_config(tts, config, qstore)
    load_s = time.perf_counter() - t_load
    fc = H.FrameControl()

    text, lang, spk = H.DEFAULT_TEXTS[T.get("text", "medium")]
    ids = H.prompt_ids(tts, text)
    f_short, f_long = T["frames_short"], T["frames_long"]
    seed0 = T.get("seed0", 100)

    def timed(frames, seed):
        fc.force = frames
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        H.generate(tts, ids, lang, spk, frames + 1, seed)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        if fc.last_frames != frames:
            raise RuntimeError(f"expected {frames} frames, decode loop ran {fc.last_frames}")
        return dt

    # warmup: the long length first, so the CUDA graph / static buffers are sized for both lengths (one capture)
    t0 = time.perf_counter()
    for i in range(T.get("warmup", 3)):
        timed(f_long if i % 2 == 0 else f_short, seed0 - 1 - i)
    warm_s = time.perf_counter() - t0
    torch.cuda.reset_peak_memory_stats()

    g = tts.model.fast_generator
    state0 = id(g._graph_state)          # the measured region must not rebuild buffers / re-capture the graph
    tel = Telemetry(T.get("telemetry_interval_s", 0.2)).start()
    rows = []
    for i in range(T["trials"]):
        seed = seed0 + i
        order = (f_short, f_long) if i % 2 == 0 else (f_long, f_short)
        r = {"seed": seed}
        for fr in order:
            r[f"t{fr}"] = timed(fr, seed)
        rows.append(r)
        if T.get("gap_s"):
            time.sleep(T["gap_s"])
    tele = tel.stop()
    if id(g._graph_state) != state0:
        raise RuntimeError("static state / CUDA graph was rebuilt inside the measured region")

    shorts = [r[f"t{f_short}"] for r in rows]
    longs = [r[f"t{f_long}"] for r in rows]
    marg = [(b - a) / (f_long - f_short) * 1000 for a, b in zip(shorts, longs)]
    amort = [b / f_long * 1000 for b in longs]
    fixed = [a * 1000 - f_short * m for a, m in zip(shorts, marg)]
    res = dict(
        config=config, round=args.round, env=env, installed=installed, load_s=load_s, warmup_s=warm_s,
        qstore=args.qstore, qstore_sha256=H.sha256_file(args.qstore) if args.qstore else None,
        frames_short=f_short, frames_long=f_long, text=T.get("text", "medium"), trials=rows,
        amortized_ms_per_frame=amort, marginal_ms_per_frame=marg, fixed_overhead_ms=fixed,
        median=dict(amortized=statistics.median(amort), marginal=statistics.median(marg), fixed=statistics.median(fixed)),
        peak_GiB=torch.cuda.max_memory_allocated() / 2**30, telemetry=tele,
    )
    print(f"[r{args.round}] {config['name']:28s} amortized {res['median']['amortized']:.3f}  marginal "
          f"{res['median']['marginal']:.3f} ms/frame  fixed {res['median']['fixed']:.1f} ms  "
          f"SM {tele.get('sm', {}).get('mean', float('nan')):.0f} MHz  throttle {tele.get('throttle_frac', 0):.0%}",
          flush=True)

    if suite.get("e2e", {}).get("enabled"):
        res["e2e"] = run_e2e(tts, fc, suite["e2e"])
    fc.restore()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)


def run_e2e(tts, fc, E):
    """Natural EOS (lengths differ between configs: RTF is per audio second, also report frames).
    TTFA here is a *proxy*: prefill + first `chunk` frames + speech-decoder on those frames, measured as a separate
    short generation (natural EOS too, so it shares the CUDA graph with the full run: no re-capture inside the timed
    region; an EOS inside the first `chunk` frames is recorded in ttfa_frames); the streaming API is not exercised."""
    import torch
    m = tts.model
    chunk = E.get("chunk_frames", 4)
    out = {}
    fc.force = None
    for case in E.get("texts", ["short", "medium", "long"]):
        text, lang, spk = H.DEFAULT_TEXTS[case]
        ids = H.prompt_ids(tts, text)
        H.generate(tts, ids, lang, spk, 2048, 0)          # warm: graph (re)capture for the natural-EOS cfg
        H.generate(tts, ids, lang, spk, chunk + 1, 0)
        rows = []
        for i in range(E.get("trials", 5)):
            seed = E.get("seed0", 100) + i
            torch.cuda.synchronize(); t0 = time.perf_counter()
            codes, _ = H.generate(tts, ids, lang, spk, 2048, seed)
            torch.cuda.synchronize(); tg = time.perf_counter() - t0
            wavs, sr = m.speech_tokenizer.decode([{"audio_codes": codes[0]}])
            torch.cuda.synchronize(); td = time.perf_counter() - t0 - tg
            torch.cuda.synchronize(); t1 = time.perf_counter()
            first, _ = H.generate(tts, ids, lang, spk, chunk + 1, seed)
            m.speech_tokenizer.decode([{"audio_codes": first[0]}])
            torch.cuda.synchronize(); ttfa = time.perf_counter() - t1
            audio = len(wavs[0]) / sr
            rows.append(dict(seed=seed, frames=int(codes[0].shape[0]), audio_s=audio, talker_ms=tg * 1000,
                             decode_ms=td * 1000, rtf=(tg + td) / audio, ttfa_proxy_ms=ttfa * 1000,
                             ttfa_frames=int(first[0].shape[0])))
        med = lambda k: statistics.median(r[k] for r in rows)
        out[case] = dict(trials=rows, **{k: med(k) for k in ("frames", "talker_ms", "decode_ms", "rtf", "ttfa_proxy_ms")})
    return out


if __name__ == "__main__":
    main()
