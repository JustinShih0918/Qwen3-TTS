"""GPU smoke test for every speed_lab config before the long runs (~1 min per config).

Per config (fresh install each, same path as the timing blocks):
  1. CUDA-graph generation, 40 forced frames, twice with the same seed -> codes identical (determinism), in range,
     tail codes == the prior argmax for prior/zero tails, wav finite after decode (patched decoder);
  2. a state rebuild (different max_new_tokens bucket -> _get_state() re-captures; catches stale pre-bound pointers);
  3. eager teacher forcing on one short prompt -> 15 CP logits rows per frame (speed_tv.py precondition).
usage: python benchmarks/speed_lab/smoke.py --suite benchmarks/speed_lab/suite_speed.json --cache benchmarks/repro/cache --out x.json
"""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "repro"))
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    import numpy as np
    import torch
    import harness_common as H
    import speed_knobs as SK
    from labbase import run_fast_forced

    suite = H.load_suite(args.suite)
    index = json.load(open(Path(args.cache) / "index.json"))
    tts = H.load_model()
    fc = H.FrameControl()
    ids = H.prompt_ids(tts, H.DEFAULT_TEXTS["short"][0])
    res = {}
    names = [n for n in args.only.split(",") if n] or [c["name"] for c in suite["configs"]]
    for name in names:
        c = next(x for x in suite["configs"] if x["name"] == name)
        for k in list(os.environ):
            if k.startswith(("KOPT_", "SPEED_", "FUSED_")):
                del os.environ[k]
        os.environ.update({k: str(v) for k, v in c["env"].items()})
        r = dict(ok=False)
        try:
            q = index.get(name, {}).get("qstore")
            qs = torch.load(q) if q else {}
            H.install_config(tts, c, qs)
            s = SK.settings()
            outs = []
            for _ in range(2):
                fc.force = 40
                codes, _ = H.generate(tts, ids, "English", "Ryan", 41, 1234)
                fc.force = None
                outs.append(codes[0].cpu())
            a, b = outs
            r["frames"] = int(fc.last_frames)
            r["codes_rows"] = int(a.shape[0])
            r["deterministic"] = bool(torch.equal(a, b))
            r["in_range"] = bool((a >= 0).all() and (a[:, 1:] < 2048).all())
            if SK.active(s) and s["K"] < 15 and s["tail"] != "heads":
                p = SK.usage_prior(SK.find_split_rvq(tts))
                want = p.argmax(-1)[s["K"]:]
                r["tail_is_prior_argmax"] = bool((a[:, 1 + s["K"]:] == want.view(1, -1)).all())
            wavs, sr = tts.model.speech_tokenizer.decode([{"audio_codes": a.cuda()}])
            r["wav_finite"] = bool(np.isfinite(wavs[0]).all())
            r["wav_rms"] = float(np.sqrt(np.mean(wavs[0] ** 2)))
            # state rebuild: a larger bucket re-allocates graph state + _cp_seqlens
            fc.force = 300
            codes2, _ = H.generate(tts, ids, "English", "Ryan", 301, 99)
            fc.force = None
            r["rebuild_frames"] = int(fc.last_frames)
            # eager teacher forcing
            H.install_config(tts, c, qs, mode="fast-eager-triton")
            Fn = 12
            force = dict(tok=torch.cat([a[:Fn, 0], torch.tensor([tts.model.config.talker_config.codec_eos_token_id])]).view(1, -1).cuda(),
                         cp=a[:Fn, 1:].view(1, Fn, 15).cuda())
            log = run_fast_forced(tts, ([H.DEFAULT_TEXTS["short"][0]], ["English"], ["Ryan"]), force)
            r["forced_cp_rows"] = len(log["cp"])
            r["forced_cp_rows_ok"] = len(log["cp"]) >= 15 * Fn
            r["ok"] = r["deterministic"] and r["in_range"] and r["wav_finite"] and r["forced_cp_rows_ok"] \
                and r.get("tail_is_prior_argmax", True) and r["frames"] == 40
        except Exception as e:  # keep going: one broken config must not hide the others
            r["error"] = repr(e)
            r["trace"] = traceback.format_exc()[-3000:]
        finally:
            fc.force = None
        res[name] = r
        print(f"{name:24s} {'OK ' if r['ok'] else 'FAIL'} {json.dumps({k: v for k, v in r.items() if k != 'trace'})}", flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(env=H.environment(), results=res), open(args.out, "w"), indent=1)
    bad = [n for n, r in res.items() if not r["ok"]]
    print("ALL OK" if not bad else f"FAILED: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
