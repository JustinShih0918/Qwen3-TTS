"""Orchestrator: one command re-runs every configuration of a suite and writes a table with ↓/↑ arrows.

  python run_suite.py all       --suite suite.json [--out DIR] [--only a,b] [--rounds N]
  python run_suite.py prepare   --suite suite.json             # calibration Grams -> cached integer codes per config
  python run_suite.py timing    --suite suite.json --out DIR   # rounds x configs, one fresh process per block
  python run_suite.py summarize --out DIR                      # tables from DIR/blocks/*.json
  python run_suite.py tv        --suite suite.json --out DIR   # teacher-forced TV with CIs (real kernels)

Run inside the bench image (see run_all.sh, which mounts the repos and takes the shared GPU lock).
Design notes (why, not just what) are in README.md and ../BENCHMARK_METHODOLOGY_REVIEW_zh-TW.md.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_common as H  # noqa: E402


def expand(s):
    return os.path.expandvars(os.path.expanduser(s))


def block_env(suite, config):
    repo = expand(suite["repos"][config["repo"]])
    paths = [repo] + [expand(p) for p in suite.get("pythonpath", [])] + [expand(p) for p in config["extra_pythonpath"]]
    env = dict(os.environ)
    # drop switches inherited from the caller so a config only sees its own
    for k in list(env):
        if k.startswith(("FUSED_", "KOPT_", "ALIAS_FUSED")):
            del env[k]
    env.update({k: str(v) for k, v in config["env"].items()})
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["REPO_DIR"] = repo
    env.setdefault("PYTHONUTF8", "1")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def run(cmd, env, log):
    print("$", " ".join(cmd), flush=True)
    with open(log, "a", encoding="utf-8") as f:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
        return p.wait()


# ------------------------------------------------------------------------------------------------
def cmd_prepare(args, suite, cfgs):
    cache = Path(expand(suite.get("cache_dir", str(HERE / "cache"))))
    cache.mkdir(parents=True, exist_ok=True)
    # one process for all configs (Gram collection is the slow part); repo = base
    env = block_env(suite, dict(repo="base", env={}, extra_pythonpath=[]))
    code = run([sys.executable, str(HERE / "prepare.py"), "--suite", args.suite, "--cache", str(cache),
                "--only", ",".join(c["name"] for c in cfgs)] + (["--force"] if args.force else []),
               env, cache / "prepare.log")
    if code:
        sys.exit(f"prepare failed ({code})")


def cmd_timing(args, suite, cfgs):
    out = Path(args.out)
    (out / "blocks").mkdir(parents=True, exist_ok=True)
    cache = Path(expand(suite.get("cache_dir", str(HERE / "cache"))))
    index = json.load(open(cache / "index.json")) if (cache / "index.json").exists() else {}
    T = suite["timing"]
    rounds = args.rounds or T["rounds"]
    json.dump(dict(suite=suite, configs=[c["name"] for c in cfgs], rounds=rounds, started=time.strftime("%F %T"),
                   env=H.environment()), open(out / "run_meta.json", "w"), indent=1, ensure_ascii=False)
    for r in range(rounds):
        order = list(cfgs)
        random.Random(T.get("order_seed", 0) * 1000 + r).shuffle(order)   # randomized, logged, reproducible
        print(f"=== round {r}: {[c['name'] for c in order]}", flush=True)
        for c in order:
            dst = out / "blocks" / f"r{r}_{c['name'].replace('+', '_')}.json"
            if dst.exists() and not args.force:
                print(f"skip existing {dst.name}")
                continue
            q = index.get(c["name"], {}).get("qstore")
            if lab_quantized(c) and not q:
                sys.exit(f"{c['name']}: no cached qstore, run `run_suite.py prepare` first")
            cmd = [sys.executable, str(HERE / "block.py"), "--suite", args.suite, "--config", c["name"],
                   "--round", str(r), "--out", str(dst)] + (["--qstore", q] if q else [])
            code = run(cmd, block_env(suite, c), out / "timing.log")
            if code:
                print(f"!! block {c['name']} round {r} failed with {code}", flush=True)
                if not args.keep_going:
                    sys.exit(code)
            if T.get("cooldown_s"):
                time.sleep(T["cooldown_s"])


def lab_quantized(c):
    if c["mode"] == "hf":
        return False
    if "cfg" in c:
        return any(v[0] < 16 for v in c["cfg"].values())
    return c.get("lab", "bf16") != "bf16"


def cmd_summarize(args, suite):
    import summarize
    out = Path(args.out)
    suite = suite or json.load(open(out / "run_meta.json"))["suite"]
    md = summarize.write(out, suite)
    print(md)


def cmd_tv(args, suite, cfgs):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(expand(suite.get("cache_dir", str(HERE / "cache"))))
    for c in cfgs:
        if c["name"] == suite["baseline"]:
            continue
        cmd = [sys.executable, str(HERE / "tv_eval.py"), "--suite", args.suite, "--config", c["name"],
               "--cache", str(cache), "--out", str(out / "tv" / f"{c['name'].replace('+', '_')}.json")]
        code = run(cmd, block_env(suite, c), out / "tv.log")
        if code and not args.keep_going:
            sys.exit(code)
    import summarize
    print(summarize.tv_table(out, suite))


def cmd_quality(args, suite, cfgs):
    """Generate (one process per config) -> eval_score (Whisper + WavLM, SIM centroid 'loto', ref = bf16)
    -> quality_stats (same-seed paired, robust) -> optional UTMOS."""
    Q = suite.get("quality", {})
    out = Path(args.out) / "quality"
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(expand(suite.get("cache_dir", str(HERE / "cache"))))
    sets = Q.get("seedsets", ["A", "B", "C"])
    ref = suite["baseline"]
    impls = []
    for c in cfgs:
        cmd = [sys.executable, str(HERE / "quality_gen.py"), "--suite", args.suite, "--config", c["name"],
               "--cache", str(cache), "--out", str(out), "--seedsets", ",".join(sets)]
        done = all((out / (c["name"].replace("+", "_") + ("" if s == "A" else f"-seed{s}"))).exists() for s in sets)
        if not done or args.force:
            if run(cmd, block_env(suite, c), out / "quality_gen.log") and not args.keep_going:
                sys.exit("quality_gen failed")
        impls += [c["name"].replace("+", "_") + ("" if s == "A" else f"-seed{s}") for s in sets]
    base_env = block_env(suite, dict(repo="base", env={}, extra_pythonpath=[]))
    score = [sys.executable, str(HERE.parent / "quant_lab" / "eval_score.py"), "score", "--out", str(out),
             "--impls", ",".join(impls), "--ref", ref.replace("+", "_"), "--sim-centroid", "loto",
             "--asr-batch-size", "1"] + [expand(a) for a in Q.get("score_args", [])]
    if run(score, base_env, out / "score.log"):
        sys.exit("scoring failed")
    refs = ",".join(f"{s}={ref.replace('+', '_')}" + ("" if s == "A" else f"-seed{s}") for s in sets)
    run([sys.executable, str(HERE / "quality_stats.py"), str(out), "--refs", refs, "--out", str(out / "quality_stats.md")],
        base_env, out / "score.log")
    if Q.get("utmos"):
        run([sys.executable, str(HERE / "utmos_score.py"), str(out), "--refs", refs, "--impls", ",".join(impls)],
            base_env, out / "utmos.log")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["all", "prepare", "timing", "summarize", "tv", "quality"])
    ap.add_argument("--suite", default=str(HERE / "suite.json"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="comma-separated config names (baseline is always added)")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--keep-going", action="store_true")
    ap.add_argument("--with-tv", action="store_true")
    ap.add_argument("--with-quality", action="store_true", help="96 clips x seed sets per config (hours)")
    args = ap.parse_args()
    suite = H.load_suite(args.suite)
    args.out = args.out or str(HERE / "results" / time.strftime("run_%Y%m%d_%H%M%S"))
    cfgs = H.enabled_configs(suite, args.only.split(",") if args.only else None) if suite else None
    if args.step in ("prepare", "all"):
        cmd_prepare(args, suite, cfgs)
    if args.step in ("timing", "all"):
        cmd_timing(args, suite, cfgs)
    if args.step in ("summarize", "all"):
        cmd_summarize(args, suite)
    if args.step == "tv" or (args.step == "all" and args.with_tv):
        cmd_tv(args, suite, cfgs)
    if args.step == "quality" or (args.step == "all" and args.with_quality):
        cmd_quality(args, suite, cfgs)


if __name__ == "__main__":
    main()
