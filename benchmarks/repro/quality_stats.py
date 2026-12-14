"""Re-analysis of eval_score.py transcripts (no GPU, pure Python): robust, *same-seed* paired statistics.

Problems with the published "≈" verdicts this addresses (details: BENCHMARK_METHODOLOGY_REVIEW_zh-TW.md §4):
  1. the reference of every seed set was `hf` (seed set A) — seed sets B / C were "paired" with different random draws;
     here each seed set is paired with the BF16 reference generated with the *same* seeds (A: hf, B: hf-seedB,
     C: bf16-seedC, or --refs);
  2. mean WER is dominated by single runaway clips (one 1715 % clip turns 2 % into 38 %): report the clipped error
     min(err, 1), the median and the anomaly rate separately;
  3. CIs bootstrap clips as if independent; here the bootstrap resamples *sentences* (cluster = sentence, all
     speakers / seeds / seed sets of a sentence move together);
  4. no minimum detectable effect was reported: MDE80 = 2.8 x bootstrap SE (80 % power, alpha 0.05, two-sided);
  5. many configs x metrics are tested at once: a Holm-adjusted p-value is reported next to each paired difference.

usage: python quality_stats.py <quality dir with transcripts.json + testset.json> [--refs A=hf,B=hf-seedB,C=bf16-seedC]
"""
import argparse
import json
import math
import random
import re
import statistics
from pathlib import Path

ANOM_ERR = 0.5


def norm_len(text, zh):
    if zh:
        return len(re.sub(r"[^一-鿿0-9a-zA-Z]", "", text))
    return len(re.sub(r"[^a-z0-9' ]+", " ", text.lower()).replace(" ", ""))


def split_impl(impl):
    for s in ("B", "C"):
        if impl.endswith(f"-seed{s}"):
            return impl[: -len(f"-seed{s}")], s
    return impl, "A"


def load(qdir):
    T = json.load(open(Path(qdir) / "transcripts.json", encoding="utf-8"))
    items = {x["id"]: x for x in json.load(open(Path(qdir) / "testset.json", encoding="utf-8"))}
    rows = {}
    for key, r in T.items():
        impl, clip = key.split("/")
        iid, si = clip.rsplit("_s", 1)
        x = items[iid]
        zh = x["lang"] == "Chinese"
        dur = r["dur_per_char"] * max(norm_len(x["text"], zh), 1)
        rows[(impl, iid, int(si))] = dict(err=r["err"], sim=r["sim"], dpc=r["dur_per_char"], dur=dur,
                                          zh=zh, sent=iid.split("_")[0], spk=x["spk"])
    return rows


def cluster_boot(pairs, stat, n=4000, seed=0):
    """pairs: list of (cluster, value). Returns (estimate, se, lo, hi, p_two_sided)."""
    by = {}
    for c, v in pairs:
        by.setdefault(c, []).append(v)
    keys = sorted(by)
    est = stat([v for c in keys for v in by[c]])
    rng = random.Random(seed)
    bs = []
    for _ in range(n):
        vals = []
        for _ in keys:
            vals += by[keys[rng.randrange(len(keys))]]
        bs.append(stat(vals))
    bs.sort()
    se = statistics.stdev(bs)
    lo, hi = bs[int(0.025 * n)], bs[int(0.975 * n) - 1]
    # bootstrap p-value for H0: stat == 0 (centred percentile method)
    p = sum(abs(b - est) >= abs(est) for b in bs) / n if est != 0 else 1.0
    return est, se, lo, hi, p


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj = [0.0] * len(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


METRICS = [  # name, lang filter, per-clip value, better
    ("WER_en_clipped_%", False, lambda r: min(r["err"], 1.0) * 100, "lower"),
    ("CER_zh_clipped_%", True, lambda r: min(r["err"], 1.0) * 100, "lower"),
    ("anomaly_rate_%", None, None, "lower"),   # err > 0.5 or duration > 2x same-seed reference and > 8 s
    ("SIM", None, lambda r: r["sim"], "higher"),
    ("sec_per_char", None, lambda r: r["dpc"], "neutral"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("qdir")
    ap.add_argument("--refs", default="A=hf,B=hf-seedB,C=bf16-seedC")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = load(args.qdir)
    refs = dict(kv.split("=") for kv in args.refs.split(","))
    impls = sorted({k[0] for k in rows})
    fams = {}
    for impl in impls:
        base, s = split_impl(impl)
        fams.setdefault(base, {})[s] = impl
    ref_impls = set(refs.values())
    keys = sorted({(k[1], k[2]) for k in rows})

    def anomaly(r, ref):
        return 1.0 if (r["err"] > ANOM_ERR or (r["dur"] > 2 * ref["dur"] and r["dur"] > 8)) else 0.0

    # descriptive per family (all seed sets pooled, raw mean vs clipped vs median)
    desc = {}
    for fam, sets in fams.items():
        clips = [rows[(impl, i, si)] for s, impl in sets.items() for i, si in keys]
        en = [r["err"] * 100 for r in clips if not r["zh"]]
        zh = [r["err"] * 100 for r in clips if r["zh"]]
        desc[fam] = dict(seed_sets="".join(sorted(sets)), n=len(clips), wer_mean=statistics.fmean(en),
                         wer_clipped=statistics.fmean(min(v, 100) for v in en), wer_median=statistics.median(en),
                         cer_mean=statistics.fmean(zh), cer_clipped=statistics.fmean(min(v, 100) for v in zh),
                         anomalies=sum(anomaly(rows[(impl, i, si)], rows[(refs[s], i, si)])
                                       for s, impl in sets.items() if s in refs for i, si in keys))

    # paired differences vs the same-seed reference
    tests = []
    for fam, sets in fams.items():
        usable = {s: impl for s, impl in sets.items() if s in refs and impl != refs[s]}
        if not usable:      # reference families (hf, hf-seedB, bf16-seedC) are not tested against themselves
            continue
        for name, zh, fn, better in METRICS:
            pairs = []
            for s, impl in usable.items():
                for i, si in keys:
                    a, b = rows[(impl, i, si)], rows[(refs[s], i, si)]
                    if zh is not None and a["zh"] != zh:
                        continue
                    v = (anomaly(a, b) - anomaly(b, a)) * 100 if fn is None else fn(a) - fn(b)
                    pairs.append((a["sent"], v))
            est, se, lo, hi, p = cluster_boot(pairs, statistics.fmean)
            tests.append(dict(config=fam, seed_sets="".join(sorted(usable)), metric=name, n=len(pairs), diff=est,
                              ci=[lo, hi], se=se, mde80=2.8 * se, p=p, better=better))
    for t, padj in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = padj

    # reference-vs-reference noise floor (BF16 resampled with other seeds, same pipeline as the SIM centroid)
    floor = []
    if "A" in refs and "B" in refs:
        for name, zh, fn, _ in METRICS:
            if fn is None:
                continue
            pairs = [(rows[(refs["B"], i, si)]["sent"], fn(rows[(refs["B"], i, si)]) - fn(rows[(refs["A"], i, si)]))
                     for i, si in keys if zh is None or rows[(refs["A"], i, si)]["zh"] == zh]
            est, se, lo, hi, p = cluster_boot(pairs, statistics.fmean)
            floor.append(dict(metric=name, diff=est, ci=[lo, hi], p=p))

    lines = ["> ↓ 越低越好、↑ 越高越好；Δ = 配置 − 同 seed 的 BF16 參考；CI 為以句子為 cluster 的 bootstrap；"
             "MDE80 = 80% 檢定力下可偵測的最小差異；p_holm 已對所有配置 × 指標做多重比較校正。", "",
             "## A　描述統計（三組 seed 合併）", "",
             "| 配置 | seed 組 | clips | WER 平均 % ↓ | WER 截斷平均 % ↓ | WER 中位數 % ↓ | CER 平均 % ↓ | CER 截斷平均 % ↓ | 異常句 ↓ |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for fam, d in desc.items():
        lines.append(f"| {fam} | {d['seed_sets']} | {d['n']} | {d['wer_mean']:.2f} | {d['wer_clipped']:.2f} | "
                     f"{d['wer_median']:.2f} | {d['cer_mean']:.2f} | {d['cer_clipped']:.2f} | {d['anomalies']:.0f} |")
    lines += ["", "## B　與同 seed BF16 參考的配對差異", "",
              "| 配置 | seed 組 | 指標 | n | Δ（95% CI） | MDE80 | p | p_holm | 判定 |", "|---|---|---|---:|---|---:|---:|---:|---|"]
    for t in tests:
        sig = t["p_holm"] < 0.05
        if not sig:
            v = "≈"
        elif t["better"] == "neutral":
            v = "差異（中性）"
        else:
            good = (t["diff"] < 0) == (t["better"] == "lower")
            v = "🟢" if good else "🔴"
        arrow = {"lower": "↓", "higher": "↑", "neutral": ""}[t["better"]]
        lines.append(f"| {t['config']} | {t['seed_sets']} | {t['metric']} {arrow} | {t['n']} | {t['diff']:+.3f} "
                     f"[{t['ci'][0]:+.3f}, {t['ci'][1]:+.3f}] | {t['mde80']:.3f} | {t['p']:.3f} | {t['p_holm']:.3f} | {v} |")
    if floor:
        lines += ["", f"## C　噪音底：{refs['B']} − {refs['A']}（同一 BF16 實作，只換 seed）", "",
                  "| 指標 | Δ（95% CI） | p |", "|---|---|---:|"]
        for f in floor:
            lines.append(f"| {f['metric']} | {f['diff']:+.3f} [{f['ci'][0]:+.3f}, {f['ci'][1]:+.3f}] | {f['p']:.3f} |")
    txt = "\n".join(lines)
    print(txt)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
        Path(args.out).with_suffix(".json").write_text(json.dumps(dict(desc=desc, tests=tests, floor=floor), indent=1,
                                                                  ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
