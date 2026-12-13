"""Generate the 48-item bilingual test set (quant_lab/labbase_eval.py: 24 sentences x 2 speakers) for one config and
the requested seed sets, through the same install path as the timing blocks, into an eval_score.py-compatible tree.

Unlike quant_lab/qual_gen.py, nothing is copied from an external Codex output directory: the BF16 reference is
generated here too (config `bf16`, every seed set), so every comparison is same-pipeline and same-seed.
Directory names follow the existing convention: <config> (seed set A), <config>-seedB, <config>-seedC.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness_common as H  # noqa: E402


def impl_dir(name, s):
    return name.replace("+", "_") + ("" if s == "A" else f"-seed{s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seedsets", default="A,B,C")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    args = ap.parse_args()

    import numpy as np
    import soundfile as sf
    import torch
    from labbase_eval import SEEDS, test_set

    suite = H.load_suite(args.suite)
    config = next(c for c in suite["configs"] if c["name"] == args.config)
    index = json.load(open(Path(args.cache) / "index.json"))
    qpath = index.get(config["name"], {}).get("qstore")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = test_set(None)
    ts = out / "testset.json"
    if ts.exists():
        assert json.load(open(ts, encoding="utf-8")) == items, "testset changed"
    else:
        json.dump(items, open(ts, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    man_path = out / "generation.json"
    man = json.load(open(man_path)) if man_path.exists() else dict(schema_version=1, implementations={})

    tts = H.load_model()
    H.install_config(tts, config, torch.load(qpath) if qpath else {})
    rev = Path(os.environ["MODEL_DIR"]).name
    for s in args.seedsets.split(","):
        name = impl_dir(config["name"], s)
        d = out / name
        d.mkdir(exist_ok=True)
        rec = dict(mode=f"harness:{config['mode']}", harness_config=config, qstore=qpath,
                   qstore_sha256=H.sha256_file(qpath) if qpath else None, seeds=SEEDS[s], batch=1,
                   max_new_tokens=args.max_new_tokens, natural_eos=True, model=os.environ["MODEL_DIR"],
                   model_revision=rev, complete=False, files=[], env=H.environment(os.environ.get("REPO_DIR")))
        t0 = time.time()
        for si, seed in enumerate(SEEDS[s]):
            for b0, x in enumerate(items):
                torch.manual_seed(seed * 1000 + b0)          # same rule as eval_quality.py / qual_gen.py
                wavs, sr = tts.generate_custom_voice(text=[x["text"]], language=[x["lang"]], speaker=[x["spk"]],
                                                     max_new_tokens=args.max_new_tokens)
                w = wavs[0]
                assert np.isfinite(w).all() and len(w) > 0
                fn = f"{x['id']}_s{si}.wav"
                sf.write(d / fn, w, sr)
                rec["files"].append(dict(name=fn, sample_rate=int(sr), samples=len(w)))
        rec["complete"] = True
        man = json.load(open(man_path)) if man_path.exists() else man      # re-read: other processes append too
        man["implementations"][name] = rec
        json.dump(man, open(man_path, "w"), indent=1, ensure_ascii=False)
        print(f"{name}: {len(rec['files'])} wavs, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
