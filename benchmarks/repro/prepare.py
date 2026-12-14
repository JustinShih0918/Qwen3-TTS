"""Build the cached integer codes (qstore) of every quantized config once, so all rounds / steps install identical
weights and no block pays for Gram collection or GPTQ again.

Calibration = quant_lab qlab.CALIB (8 prompts, BF16 greedy, all tokens), the same data as every earlier result.
QAD configs take their codes from the qfiles produced by quant_lab/qad_repro.sh (not in git, ~1 GB).
Output: <cache>/qstore_<spechash>.pt and <cache>/index.json {config: {qstore, sha256, spec, calib_sha}}.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness_common as H  # noqa: E402

GRAM_METHODS = {"gptq", "clip", "clip-gptq"}


def spec_key(spec, qfile_shas):
    blob = json.dumps(dict(cfg={k: list(v) for k, v in sorted(spec["cfg"].items())}, skip=sorted(spec.get("skip", ())),
                           qfiles=qfile_shas), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    import torch
    import qlab
    suite = H.load_suite(args.suite)
    cfgs = H.enabled_configs(suite, [n for n in args.only.split(",") if n] or None)
    cache = Path(args.cache)
    index_path = cache / "index.json"
    index = json.load(open(index_path)) if index_path.exists() else {}
    calib_sha = hashlib.sha256(json.dumps(qlab.CALIB, ensure_ascii=False).encode()).hexdigest()[:16]

    todo = []
    for c in cfgs:
        if c["mode"] == "hf":
            continue
        spec = H.lab_spec(c)
        if not any(b < 16 for b, _, _ in spec["cfg"].values()):
            index[c["name"]] = dict(qstore=None, spec={k: list(v) for k, v in spec["cfg"].items()})
            continue
        shas = {}
        for f in spec.get("qfiles", []):
            if not Path(f).exists():
                sys.exit(f"{c['name']}: missing {f} (QAD weights are not in git; run quant_lab/qad_repro.sh)")
            shas[f] = H.sha256_file(f)
        key = spec_key(spec, shas)
        path = cache / f"qstore_{key}.pt"
        index[c["name"]] = dict(qstore=str(path), spec={k: list(v) for k, v in spec["cfg"].items()},
                                cp_prefill_gemv=spec.get("cp_prefill_gemv", False), qfiles=shas, calib_sha=calib_sha)
        if args.force or not path.exists():
            todo.append((c, spec, path))

    if todo:
        lab = qlab.Lab()
        if any(m in GRAM_METHODS for _, s, _ in todo for _, _, m in s["cfg"].values()):
            t0 = time.time()
            lab.collect_grams()
            print(f"calibration Grams: {len(lab.grams)} matrices, {time.time() - t0:.0f}s", flush=True)
        done = {}
        for c, spec, path in todo:
            if path in done:
                continue
            t0 = time.time()
            store = H.build_qstore(lab, spec)
            torch.save(store, path)
            done[path] = True
            print(f"{c['name']}: {len(store)} matrices -> {path.name} ({time.time() - t0:.0f}s)", flush=True)
    for name, rec in index.items():
        if rec.get("qstore") and Path(rec["qstore"]).exists():
            rec["sha256"] = H.sha256_file(rec["qstore"])
    json.dump(index, open(index_path, "w"), indent=1)
    print(f"index: {index_path}", flush=True)


if __name__ == "__main__":
    main()
