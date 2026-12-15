"""Kernel-busy vs idle-gap breakdown of an nsys report (kernels traced inside CUDA graphs with --cuda-graph-trace=node).

usage: python nsys_gaps.py <report.nsys-rep | report.sqlite> [frames] [out.json]
Prints: wall time (first kernel start -> last kernel end), GPU busy time (union of kernel intervals), idle, kernels per
frame, the gap distribution between consecutive kernels, and the top kernels by total time.
"""
import json
import os
import sqlite3
import subprocess
import sys
from collections import defaultdict


def to_sqlite(path):
    if path.endswith(".sqlite"):
        return path
    out = path.rsplit(".", 1)[0] + ".sqlite"
    if not os.path.exists(out):
        subprocess.run(["nsys", "export", "--type", "sqlite", "--force-overwrite", "true", "-o", out, path], check=True,
                       stdout=subprocess.DEVNULL)
    return out


def main():
    db = sqlite3.connect(to_sqlite(sys.argv[1]))
    frames = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rows = db.execute("""SELECT k.start, k.end, s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
                         JOIN StringIds s ON s.id = k.shortName ORDER BY k.start""").fetchall()
    if not rows:
        sys.exit("no kernels in the report")
    t0, t_end = rows[0][0], max(r[1] for r in rows)
    busy, cur_s, cur_e = 0, rows[0][0], rows[0][1]
    gaps = []
    per = defaultdict(lambda: [0, 0])
    for s, e, n in rows:
        per[n][0] += 1
        per[n][1] += e - s
        if s > cur_e:
            busy += cur_e - cur_s
            gaps.append(s - cur_e)
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    wall = t_end - t0
    bins = [(0, 1000), (1000, 2000), (2000, 4000), (4000, 10000), (10000, 100000), (100000, 10 ** 12)]
    hist = []
    for lo, hi in bins:
        g = [x for x in gaps if lo <= x < hi]
        hist.append(dict(range_us=[lo / 1000, hi / 1000], count=len(g), total_ms=sum(g) / 1e6))
    res = dict(kernels=len(rows), wall_ms=wall / 1e6, busy_ms=busy / 1e6, idle_ms=(wall - busy) / 1e6,
               busy_frac=busy / wall, gaps=len(gaps), gap_median_us=sorted(gaps)[len(gaps) // 2] / 1000 if gaps else 0,
               gap_hist=hist,
               top=[dict(name=n[:80], count=c, total_ms=t / 1e6, avg_us=t / c / 1000)
                    for n, (c, t) in sorted(per.items(), key=lambda kv: -kv[1][1])[:15]])
    if frames:
        res.update(frames=frames, ms_per_frame=wall / 1e6 / frames, busy_ms_per_frame=busy / 1e6 / frames,
                   idle_ms_per_frame=(wall - busy) / 1e6 / frames, kernels_per_frame=len(rows) / frames)
    print(f"kernels {res['kernels']}  wall {res['wall_ms']:.2f} ms  busy {res['busy_ms']:.2f} ms ({res['busy_frac']:.1%})  "
          f"idle {res['idle_ms']:.2f} ms  gaps {res['gaps']} (median {res['gap_median_us']:.2f} us)")
    if frames:
        print(f"per frame: {res['ms_per_frame']:.3f} ms = busy {res['busy_ms_per_frame']:.3f} + idle "
              f"{res['idle_ms_per_frame']:.3f}  ({res['kernels_per_frame']:.0f} kernels)")
    for h in hist:
        print(f"  gap {h['range_us'][0]:>6.0f}-{h['range_us'][1]:<8.0f}us  n={h['count']:6d}  total {h['total_ms']:.2f} ms")
    for t in res["top"]:
        print(f"  {t['total_ms']:8.2f} ms  {t['count']:6d} x {t['avg_us']:7.2f} us  {t['name']}")
    if len(sys.argv) > 3:
        json.dump(res, open(sys.argv[3], "w"), indent=1)


if __name__ == "__main__":
    main()
