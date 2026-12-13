"""Re-analysis of the existing quant_lab real_bench*.json files (no GPU): frame counts actually generated, within-
session spread vs between-session spread of the same config. Evidence for review items T1 / T3.
usage: python reanalyze_timing.py [quant_lab/results] > reanalysis/timing.md
"""
import glob
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "quant_lab" / "results")
runs = {}
print("> ↓ 越低越好。CV = 標準差 ÷ 平均。frames_seen = 名目 150 frames 的 7 個 trials 實際生成的 frame 數（min_new_tokens 無效）。\n")
print("## A　每個 session 的 trials\n")
print("| 檔案 | 配置 | ms/frame 中位數 ↓ | session 內 CV ↓ | frames_seen |")
print("|---|---|---:|---:|---|")
for f in sorted(glob.glob(str(root / "real_bench*.json"))):
    d = json.load(open(f))
    for name, v in d["results"].items():
        if "trials_s" not in v:
            continue
        ms = [t / d["frames"] * 1000 for t in v["trials_s"]]
        cv = statistics.stdev(ms) / statistics.fmean(ms) * 100
        print(f"| {Path(f).name} | {name} | {statistics.median(ms):.3f} | {cv:.2f}% | {v.get('frames_seen', '（未記錄）')} |")
        runs.setdefault(name.replace("(repeat)", ""), []).append((Path(f).name, statistics.median(ms), cv))
print("\n## B　同一配置在不同 session（同一份乾淨 100ee98 副本：real_bench_team100ee98 與 real_bench_qad）\n")
print("| 配置 | session 中位數 | session 間差異 ↓ | session 內 CV 中位數 ↓ |")
print("|---|---|---:|---:|")
for name, rs in runs.items():
    clean = [r for r in rs if r[0] in ("real_bench_team100ee98.json", "real_bench_qad.json")]
    files = {r[0] for r in clean}
    if len(files) < 2:
        continue
    meds = [r[1] for r in clean]
    spread = (max(meds) - min(meds)) / min(meds) * 100
    print(f"| {name} | {', '.join(f'{m:.3f}' for m in meds)} | {spread:.2f}% | {statistics.median(r[2] for r in clean):.2f}% |")
