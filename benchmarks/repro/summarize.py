"""Turn block JSONs into tables (pure Python, no numpy) — markdown + JSON.

Statistics (see BENCHMARK_METHODOLOGY_REVIEW_zh-TW.md §3 for the reasoning):
  * unit of replication = one round (fresh process). Trials inside a block are *not* independent replicates:
    earlier data show within-session CV 0.1–0.3 % but between-session differences up to ~1.5 % for the same config.
  * per config: mean of the per-round medians, 95 % t-interval over rounds, between-round CV.
  * vs baseline: per-round ratio (same round => paired), mean of log ratios, 95 % t-interval -> % change.
  * a change is coloured 🟢/🔴 only if its 95 % CI excludes 0 AND |change| >= min_effect_pct; otherwise "≈".
"""
import glob
import json
import math
import statistics
from pathlib import Path

# two-sided 95 % Student t quantiles, df = 1..30
T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t975(df):
    return T975[df - 1] if 1 <= df <= 30 else 1.96


def mean_ci(xs):
    n = len(xs)
    m = statistics.fmean(xs)
    if n < 2:
        return m, None, None
    h = t975(n - 1) * statistics.stdev(xs) / math.sqrt(n)
    return m, m - h, m + h


def cv(xs):
    return statistics.stdev(xs) / statistics.fmean(xs) if len(xs) > 1 else None


def change_pct(ratios):
    """ratios = cfg / baseline per round -> (mean %, lo %, hi %) via log ratios."""
    logs = [math.log(r) for r in ratios]
    m, lo, hi = mean_ci(logs)
    f = lambda v: None if v is None else (math.exp(v) - 1) * 100
    return f(m), f(lo), f(hi)


def verdict(m, lo, hi, lower_is_better=True, min_effect=1.0):
    if lo is None or hi is None:
        return "（1 round，無 CI）"
    if lo <= 0 <= hi or abs(m) < min_effect:
        return "≈"
    better = (m < 0) == lower_is_better
    return "🟢" if better else "🔴"


def cell(m, lo, hi, lower_is_better=True, min_effect=1.0):
    if m is None:
        return "—"
    arrow = "▼" if m < 0 else "▲"
    ci = f" [{lo:+.1f}, {hi:+.1f}]" if lo is not None else ""
    return f"{arrow}{abs(m):.1f}%{verdict(m, lo, hi, lower_is_better, min_effect)}{ci}"


def load_failures(out):
    return [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(str(Path(out) / "blocks" / "*.failed.json")))]


def load_blocks(out):
    blocks = [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(str(Path(out) / "blocks" / "*.json")))
              if not p.endswith(".failed.json")]
    by = {}
    for b in blocks:
        by.setdefault(b["config"]["name"], {})[b["round"]] = b
    return by


def analyze(by, baseline, metric):
    """metric in amortized | marginal | fixed. Returns {config: dict(...)}."""
    base = by.get(baseline, {})
    res = {}
    for name, rounds in by.items():
        vals = [rounds[r]["median"][metric] for r in sorted(rounds)]
        m, lo, hi = mean_ci(vals)
        within = [cv(rounds[r][f"{metric}_ms_per_frame" if metric != "fixed" else "fixed_overhead_ms"])
                  for r in sorted(rounds)]
        within = [w for w in within if w is not None]
        paired = [rounds[r]["median"][metric] / base[r]["median"][metric] for r in sorted(rounds) if r in base
                  and rounds[r]["median"][metric] > 0 and base[r]["median"][metric] > 0]
        ch = change_pct(paired) if len(paired) >= 1 and name != baseline else (None, None, None)
        res[name] = dict(rounds=len(vals), values=vals, mean=m, ci=[lo, hi], between_cv=cv(vals),
                         within_cv_median=statistics.median(within) if within else None,
                         change_pct=ch, speedup=(1 / (1 + ch[0] / 100)) if ch[0] is not None else 1.0)
    return res


def fmt(v, p=3):
    return "—" if v is None else f"{v:.{p}f}"


def timing_table(by, suite):
    base = suite["baseline"]
    minfx = suite.get("report", {}).get("min_effect_pct", 1.0)
    order = [c["name"] for c in suite["configs"] if c["name"] in by]
    A, M, F = analyze(by, base, "amortized"), analyze(by, base, "marginal"), analyze(by, base, "fixed")
    lines = [
        f"| 配置 | marginal ms/frame ↓ | Δ vs {base}（95% CI） | 加速 ↑ | amortized ms/frame ↓ | 固定開銷 ms ↓ | rounds | round 間 CV ↓ | round 內 CV ↓ | SM MHz | 最高溫 °C | throttle |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n in order:
        a, m, f = A[n], M[n], F[n]
        tele = [b["telemetry"] for b in by[n].values()]
        sm = [t["sm"]["mean"] for t in tele if "sm" in t]
        tmax = [t["temp"]["max"] for t in tele if "temp" in t]
        thr = [t.get("throttle_frac", 0) for t in tele]
        ci = f" ±{(m['ci'][1] - m['mean']):.3f}" if m["ci"][1] is not None else ""
        lines.append(
            f"| {n} | {fmt(m['mean'])}{ci} | {cell(*m['change_pct'], True, minfx) if n != base else '—'} | "
            f"{m['speedup']:.2f}× | {fmt(a['mean'])} | {fmt(f['mean'], 1)} | {m['rounds']} | "
            f"{fmt(m['between_cv'] * 100 if m['between_cv'] is not None else None, 2)}% | {fmt(m['within_cv_median'] * 100 if m['within_cv_median'] is not None else None, 2)}% | "
            f"{fmt(statistics.fmean(sm) if sm else None, 0)} | {fmt(max(tmax) if tmax else None, 0)} | "
            f"{fmt(max(thr) * 100 if thr else None, 0)}% |")
    return "\n".join(lines), dict(amortized=A, marginal=M, fixed=F)


def pair_table(by, suite):
    """Explicit A-vs-B comparisons (paired by round), e.g. QAD vs clip-GPTQ (same kernel => expect ≈)."""
    pairs = suite.get("report", {}).get("pairs", [])
    minfx = suite.get("report", {}).get("min_effect_pct", 1.0)
    rows = ["| A | B | Δ marginal A vs B（95% CI） | Δ amortized A vs B（95% CI） | rounds |", "|---|---|---|---|---:|"]
    for a, b in pairs:
        if a not in by or b not in by:
            continue
        rs = sorted(set(by[a]) & set(by[b]))
        cells = []
        for metric in ("marginal", "amortized"):
            rat = [by[a][r]["median"][metric] / by[b][r]["median"][metric] for r in rs]
            cells.append(cell(*change_pct(rat), True, minfx))
        rows.append(f"| {a} | {b} | {cells[0]} | {cells[1]} | {len(rs)} |")
    return "\n".join(rows) if len(rows) > 2 else ""


def e2e_table(by, suite):
    rows = []
    base = suite["baseline"]
    order = [c["name"] for c in suite["configs"] if c["name"] in by]
    if not any("e2e" in b for r in by.values() for b in r.values()):
        return ""
    texts = next(b["e2e"] for r in by.values() for b in r.values() if "e2e" in b).keys()
    rows += ["| 配置 | 文本 | frames（自然 EOS） | talker ms ↓ | decoder ms ↓ | RTF ↓ | Δ RTF vs 基準 | TTFA proxy ms ↓ |",
             "|---|---|---:|---:|---:|---:|---|---:|"]
    for n in order:
        for t in texts:
            per = [b["e2e"][t] for b in by[n].values() if "e2e" in b]
            bper = {r: b["e2e"][t] for r, b in by.get(base, {}).items() if "e2e" in b}
            rat = [b["e2e"][t]["rtf"] / bper[r]["rtf"] for r, b in by[n].items() if "e2e" in b and r in bper]
            ch = change_pct(rat) if n != base and rat else (None, None, None)
            mean = lambda k: statistics.fmean(p[k] for p in per)
            rows.append(f"| {n} | {t} | {mean('frames'):.0f} | {mean('talker_ms'):.0f} | {mean('decode_ms'):.0f} | "
                        f"{mean('rtf'):.4f} | {cell(*ch) if n != base else '—'} | {mean('ttfa_proxy_ms'):.0f} |")
    return "\n".join(rows)


def tv_table(out, suite=None):
    files = sorted(glob.glob(str(Path(out) / "tv" / "*.json")))
    if not files:
        return ""
    rows = ["| 配置 | 集合 | 軌跡 | Talker TV ↓（95% CI） | CP TV ↓（95% CI） | CP argmax ↑ | frames | prompts |",
            "|---|---|---|---|---|---:|---:|---:|"]
    for p in files:
        d = json.load(open(p, encoding="utf-8"))
        for key, r in d["results"].items():
            pset, traj = key.split("/")
            f = lambda x: f"{x['mean']:.4f} [{x['ci'][0]:.4f}, {x['ci'][1]:.4f}]"
            rows.append(f"| {d['config']} | {pset} | {traj} | {f(r['talker_tv'])} | {f(r['cp_tv'])} | "
                        f"{r['cp_argmax']:.3f} | {r['frames']} | {r['prompts']} |")
    return "\n".join(rows)


def write(out, suite):
    out = Path(out)
    by = load_blocks(out)
    if not by:
        return "no blocks"
    t, stats = timing_table(by, suite)
    e = e_tab = e2e_table(by, suite)
    tv = tv_table(out, suite)
    any_b = next(b for r in by.values() for b in r.values())
    env = any_b["env"]
    T = suite["timing"]
    md = [
        "> 圖例：**↓** 越低越好、**↑** 越高越好；▼/▲ 為相對基準的變化；🟢/🔴 只在 95% CI 不含 0 且 |變化| ≥ "
        f"{suite.get('report', {}).get('min_effect_pct', 1.0)}% 時標示，否則 **≈**（量測不出差異）。",
        "",
        f"# Benchmark 結果（{env.get('gpu')}，torch {env.get('torch')}，driver {(env.get('nvidia_smi') or {}).get('driver_version')}）",
        "",
        f"- 方法：每個 (round, config) 一個新 process；round 內 config 順序隨機（seed 記錄於 run_meta.json）；"
        f"固定長度 {T['frames_short']} / {T['frames_long']} frames（EOS 封鎖並檢查 frame 數），每 block {T['trials']} 對 trials、"
        f"warmup {T.get('warmup', 3)}；文本 `{T.get('text', 'medium')}`，batch 1，取樣開啟。",
        "- **marginal ms/frame** = (t(F_long) − t(F_short)) / (F_long − F_short)，扣掉 prefill 與每次呼叫的固定成本，是穩態 decode 速度；"
        "**amortized** = t(F_long) / F_long，與舊 `real_bench.py` 定義相同（但舊數字的 frame 數並不固定）。",
        f"- 被測程式：repo rev `{env.get('repo_rev')}`、fingerprint `{env.get('repo_fp')}`；harness `{env.get('harness_rev')}`。",
        "",
        "## 1　Decode 速度",
        "",
        t,
        "",
    ]
    pt = pair_table(by, suite)
    if pt:
        md += ["### 指定配對比較（同 round 配對）", "", pt, ""]
    if e:
        md += ["## 2　End-to-end（自然 EOS；frames 各配置不同，RTF 已按音訊秒數正規化；TTFA 為 proxy，非串流 API）", "", e, ""]
    if tv:
        md += ["## 3　Teacher-forced TV（真實 kernel；CI 為以 prompt 為單位的 cluster bootstrap）", "", tv, ""]
    fails = load_failures(out)
    if fails:
        md += ["## 失敗或隔離的 block（不計入上表）", "", "| 配置 | round | 狀態 | 原因 |", "|---|---:|---|---|"]
        for f in fails:
            why = f.get("reason") or next((l for l in reversed(f.get("log_tail", [])) if "Error" in l or "error" in l),
                                          f"exit {f.get('exit_code')}")
            md.append(f"| {f['config']} | {f['round']} | {f['status']} | {why[:160].replace('|', '/')} |")
        md.append("")
    text = "\n".join(md)
    (out / "summary.md").write_text(text, encoding="utf-8")
    json.dump({k: v for k, v in stats.items()}, open(out / "summary.json", "w"), indent=1, default=str)
    return text
