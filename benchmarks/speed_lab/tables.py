"""Markdown tables (zh-TW, ↓/↑ arrows) for speed_lab results. No GPU needed.

  python tables.py tv <tv_speed.json>                       # per-config TV (test12), Δ vs kopt
  python tables.py codec <codec_dir>                         # decoder-only truncation: spectral + Whisper/WavLM
  python tables.py frontier <timing_dir> <tv_speed.json> [quality_dir]   # ms/frame vs TV (+ quality) in one table
"""
import json
import sys
from pathlib import Path

REF = "kopt"


def ci(e, p=3):
    return f"{e['mean']:.{p}f} [{e['ci'][0]:.{p}f}, {e['ci'][1]:.{p}f}]"


def delta(a, b):
    if b == 0:
        return "—"
    d = 100 * (a - b) / b
    return f"{'▲' if d > 0 else '▼'}{abs(d):.0f}%"


def tv_table(path, keys=("test12/sampled", "test12/greedy")):
    d = json.load(open(path, encoding="utf-8"))["configs"]
    out = []
    for key in keys:
        if not any(key in v["results"] for v in d.values()):
            continue
        out += [f"### TV vs BF16（{key}，teacher-forced，95% cluster-bootstrap CI）", "",
                "| 配置 | CP passes | Talker TV ↓ | CP TV（全部 15）↓ | CP TV（已生成）↓ | CP TV（tail）↓ | argmax 一致（已生成）↑ |",
                "|---|---:|---|---|---|---|---:|"]
        ref = d.get(REF, {}).get("results", {}).get(key)
        for name, v in d.items():
            r = v["results"].get(key)
            if r is None:
                continue
            tail = ci(r["cp_tv_tail"]) if r["cp_tv_tail"] else "—"
            dt = f"（{delta(r['talker_tv']['mean'], ref['talker_tv']['mean'])}）" if ref and name != REF else ""
            dc = f"（{delta(r['cp_tv']['mean'], ref['cp_tv']['mean'])}）" if ref and name != REF else ""
            out.append(f"| {name} | {r['cp_tv_generated']['codebooks']} | {ci(r['talker_tv'])}{dt} | {ci(r['cp_tv'])}{dc} | "
                       f"{ci(r['cp_tv_generated'])} | {tail} | {100 * r['cp_argmax_generated']:.1f}% |")
        out += ["", "每個 codebook 的 CP TV ↓（1 → 15）：", "",
                "| 配置 | " + " | ".join(str(q) for q in range(1, 16)) + " |", "|---|" + "---:|" * 15]
        for name, v in d.items():
            r = v["results"].get(key)
            if r:
                out.append(f"| {name} | " + " | ".join(f"{x:.2f}" for x in r["cp_tv_per_codebook"]) + " |")
        out.append("")
    return "\n".join(out)


def codec_table(d):
    d = Path(d)
    spec = json.load(open(d / "codec_trunc.json"))["variants"]
    q = json.load(open(d / "quality_report.json")) if (d / "quality_report.json").exists() else {}
    out = ["### Decoder-only codebook 截斷（BF16 codes，96 clips；參考 = codec_full）", "",
           "| 變體 | 保留 codebooks | tail | log-mel L1 dB ↓ | MR-STFT L1 dB ↓ | WER en ΔPP ↓ | CER zh ΔPP ↓ | SIM Δ ↑ |",
           "|---|---:|---|---:|---:|---|---|---|"]

    def dd(name, k, p=2):
        e = q.get(name, {}).get(k, {}).get("diff_vs_hf")
        return "—" if not e else f"{e['mean']:+.{p}f} [{e['ci95'][0]:+.{p}f}, {e['ci95'][1]:+.{p}f}]"
    for name, v in sorted(spec.items(), key=lambda kv: (-kv[1]["K"], kv[1]["mode"])):
        out.append(f"| {name} | 1+{v['K']} | {v['mode']} | {v['logmel_l1_db']:.2f} | {v['mrstft_l1_db']:.2f} | "
                   f"{dd(name, 'wer_en')} | {dd(name, 'cer_zh')} | {dd(name, 'sim', 3)} |")
    return "\n".join(out) + "\n"


def frontier(timing_dir, tv_path, quality_dir=None, key="test12/sampled"):
    s = json.load(open(Path(timing_dir) / "summary.json"))["marginal"]
    tv = json.load(open(tv_path, encoding="utf-8"))["configs"]
    qrep = {}
    if quality_dir:
        p = Path(quality_dir) / "quality" / "quality_report.json"
        qrep = json.load(open(p)) if p.exists() else {}
    base = s[REF]["mean"]
    rows = ["| 配置 | marginal ms/frame ↓ | Δ vs kopt | 加速 vs kopt ↑ | Talker TV ↓ | CP TV ↓ | CER zh ΔPP ↓（seed A） | SIM Δ ↑ |",
            "|---|---:|---|---:|---:|---:|---|---|"]
    for name, e in sorted(s.items(), key=lambda kv: kv[1]["mean"]):
        if name == "bf16":
            continue
        r = tv.get(name, {}).get("results", {}).get(key)
        qq = qrep.get(name.replace("+", "_"), {})
        cer = qq.get("cer_zh", {}).get("diff_vs_hf")
        sim = qq.get("sim", {}).get("diff_vs_hf")
        rows.append(f"| {name} | {e['mean']:.3f} | {delta(e['mean'], base) if name != REF else '—'} | {base / e['mean']:.2f}× | "
                    f"{r['talker_tv']['mean']:.3f} | {r['cp_tv']['mean']:.3f} | " if r else
                    f"| {name} | {e['mean']:.3f} | {delta(e['mean'], base) if name != REF else '—'} | {base / e['mean']:.2f}× | — | — | ")
        rows[-1] += (f"{cer['mean']:+.2f} | " if cer else "— | ") + (f"{sim['mean']:+.3f} |" if sim else "— |")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "tv":
        print(tv_table(sys.argv[2]))
    elif cmd == "codec":
        print(codec_table(sys.argv[2]))
    elif cmd == "frontier":
        print(frontier(*sys.argv[2:5]))
    else:
        sys.exit(__doc__)
