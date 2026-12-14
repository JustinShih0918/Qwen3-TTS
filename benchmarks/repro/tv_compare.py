"""Condensed TV comparison table from tv_eval.py outputs (no GPU). Pooled TV with the prompt-cluster CI, plus a paired
per-prompt difference vs a chosen reference config (cluster bootstrap over prompts).
usage: python tv_compare.py <dir with *.json from tv_eval.py> [more dirs] [--ref cp4+h8+T8]
Configs found in several dirs: the later dir wins (list the post-fix run last)."""
import argparse
import glob
import json
import random
import statistics
from pathlib import Path

SETS = ["dev6/greedy", "dev6/sampled", "test12/greedy", "test12/sampled"]


def boot_diff(a, b, n=4000, seed=0):
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    k = len(d)
    ms = sorted(statistics.fmean(d[rng.randrange(k)] for _ in range(k)) for _ in range(n))
    return statistics.fmean(d), ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--ref", default="cp4+h8+T8")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    data = {}
    for d in args.dirs:
        for f in sorted(glob.glob(str(Path(d) / "*.json"))):
            j = json.load(open(f, encoding="utf-8"))
            data[j["config"]] = j["results"]
    lines = ["> ↓ 越低越好、↑ 越高越好。TV = 與 BF16 的 teacher-forced total variation（真實 kernel、eager、top-k 50、T 0.9）；CI 為以 prompt 為 cluster 的 bootstrap；"
             "dev6 = 曾用於選 QAD 超參數的 6 句，test12 = 從未用於任何決策的 12 句。", "",
             "| 配置 | Talker TV ↓ test12/sampled | CP TV ↓ dev6/greedy | CP TV ↓ test12/greedy | CP TV ↓ test12/sampled | CP argmax ↑ test12/sampled |",
             "|---|---|---|---|---|---:|"]
    f = lambda r: f"{r['mean']:.4f} [{r['ci'][0]:.4f}, {r['ci'][1]:.4f}]"
    for name, res in data.items():
        lines.append(f"| {name} | {f(res['test12/sampled']['talker_tv'])} | {f(res['dev6/greedy']['cp_tv'])} | "
                     f"{f(res['test12/greedy']['cp_tv'])} | {f(res['test12/sampled']['cp_tv'])} | "
                     f"{res['test12/sampled']['cp_argmax']:.3f} |")
    if args.ref in data:
        lines += ["", f"### 與 `{args.ref}` 的配對差異（同 prompt、同軌跡；Δ = 配置 − 參考，CP TV）", "",
                  "| 配置 | " + " | ".join(SETS) + " |", "|---|" + "---|" * len(SETS)]
        for name, res in data.items():
            if name == args.ref:
                continue
            cells = []
            for s in SETS:
                m, lo, hi = boot_diff(res[s]["per_prompt_cp_tv"], data[args.ref][s]["per_prompt_cp_tv"])
                mark = "≈" if lo <= 0 <= hi else ("🟢" if m < 0 else "🔴")
                cells.append(f"{m:+.4f} [{lo:+.4f}, {hi:+.4f}] {mark}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    txt = "\n".join(lines)
    print(txt)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
