"""Ablation tables from a harness run (blocks/*.json) + the bench_e2e ladder -> markdown fragments + ablation_summary.json
usage: python ablation_report.py <run_dir> <e2e_modes_dir> <out_dir>
Robust statistics: per-config value = median over rounds of the per-round median; spread = min..max over rounds.
Change vs a reference = median over rounds of the same-round paired ratio; marked 🟢/🔴 only if all rounds agree in sign and |median| >= 2% (cross-session drift floor), else ≈."""
import json, glob, statistics as st, sys
from pathlib import Path
RUN, E2E, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
by = {}
for p in sorted(glob.glob(str(RUN / "blocks" / "*.json"))):
    if p.endswith(".failed.json"): continue
    b = json.load(open(p, encoding="utf-8")); by.setdefault(b["config"]["name"], {})[b["round"]] = b

def marg(n): return {r: b["median"]["marginal"] for r, b in by[n].items()}
def val(n): v = list(marg(n).values()); return st.median(v), min(v), max(v), len(v)
def paired(n, ref):
    a, b = marg(n), marg(ref); rs = [a[r] / b[r] - 1 for r in a if r in b]
    m = st.median(rs); same = all(x < 0 for x in rs) or all(x > 0 for x in rs)
    mark = "≈" if (abs(m) < 0.02 or not same) else ("🟢" if m < 0 else "🔴")
    return m * 100, mark, len(rs)
def e2e(n, text="medium", key="rtf"):
    xs = []
    for b in by[n].values():
        t = b.get("e2e", {}).get(text, {}).get("trials", [])[1:]      # drop the first (cold) trial
        xs += [x[key] for x in t]
    return st.median(xs) if xs else None
def ttfa(n, text="medium"):
    xs = []
    for b in by[n].values(): xs += [x["ttfa_proxy_ms"] for x in b.get("e2e", {}).get(text, {}).get("trials", [])[1:]]
    return st.median(xs) if xs else None
def peak(n): return st.median(b["peak_GiB"] for b in by[n].values())

def row(n, ref, label=None):
    m, lo, hi, k = val(n); d, mk, _ = paired(n, ref) if n != ref else (0, "", 0)
    r = e2e(n); t = ttfa(n)
    dtxt = "—" if n == ref else f"{'▼' if d < 0 else '▲'}{abs(d):.1f}%{mk}"
    return f"| {label or n} | {m:.3f}（{lo:.3f}–{hi:.3f}） | {dtxt} | {ref and (val(ref)[0] / m):.2f}× | {r:.4f} | {t:.0f} | {peak(n):.2f} |" if r else f"| {label or n} | {m:.3f}（{lo:.3f}–{hi:.3f}） | {dtxt} | {val(ref)[0] / m:.2f}× | — | — | {peak(n):.2f} |"
H = "| 配置 | marginal ms/frame ↓（中位數；min–max） | 變化（同 round 配對中位數） | 對參考加速 ↑ | RTF（medium）↓ | TTFA proxy ms ↓ | peak GiB ↓ |\n|---|---|---|---:|---:|---:|---:|\n"
def table(items, ref, note=""):
    return H + "\n".join(row(n, ref, l) for n, l in items if n in by)

frag = {}
frag["ladder_team"] = table([("fast-eager", "team fast generator，無 Graph／Triton"), ("fast-eager-triton", "＋Triton"), ("fast-graph", "CUDA Graph（無 Triton）"), ("bf16", "team fast path（Graph＋Triton）")], "fast-eager")
frag["ladder_ours"] = table([("bf16", "team fast path（BF16）"), ("cp4qad+h8+T8", "＋量化（CP W4 QAD + heads W8 + Talker W8）"), ("+fusedT", "＋fused CP／Talker"), ("koptT", "＋kopt P1–P6（預設推薦）"), ("kopt+T4tc_qg+K12h", "＋速度選項（Talker W4 + K12h）"), ("kopt+T4tc_qg+K10h", "＋速度選項（Talker W4 + K10h）")], "bf16")
frag["quant_add"] = table([("bf16", "BF16（參考）"), ("bf16+gemv16", "BF16 權重＋自製 batch-1 GEMV（只換 kernel）"), ("T8_only", "只做 Talker W8"), ("cp4qad", "只做 CP W4 QAD"), ("cp4qad+h8", "CP W4 QAD + heads W8"), ("cp4qad+T8", "CP W4 QAD + Talker W8（無 heads W8）"), ("cp4qad+h8+T8", "量化全套")], "bf16")
frag["quant_loo"] = table([("cp4qad+h8+T8", "量化全套（參考）"), ("cp4qad+T8", "拿掉 CP heads W8"), ("cp4qad+h8+T8-nopf", "拿掉 CP prefill GEMV"), ("cp4+h8+T8", "CP 用 clip-GPTQ 取代 QAD（同 kernel；差別在品質）")], "cp4qad+h8+T8")
frag["kopt_loo"] = table([("koptT", "koptT 全開（參考）"), ("koptT-noPDL", "拿掉 P2 PDL"), ("koptT-noSAMPLE", "拿掉 P4 CUDA sampler"), ("koptT-noSTEP0", "拿掉 P5 step-0 融合"), ("koptT-noTC", "拿掉 P6 Tensor Core GEMV"), ("koptT-noNW", "拿掉 8 warps/block（P1 block 形狀）"), ("kopt-cp-only", "kopt 只裝在 CP（Talker 走量化路徑）")], "koptT")
frag["kopt_add"] = table([("cp4qad+h8+T8", "量化全套（參考）"), ("+fused", "＋fused CP"), ("+fusedT", "＋fused Talker"), ("koptT", "＋kopt P1–P6")], "cp4qad+h8+T8")
frag["speed_loo"] = table([("kopt", "kopt（參考）"), ("kopt+K12h", "＋CP tail heads K12"), ("kopt+T4tc_qg", "＋Talker W4（TC qkv／gu）"), ("kopt+T4tc_qg+K12h", "兩者疊加"), ("kopt+T4tc_qg+K10h", "Talker W4 + K10")], "kopt")
# bench_e2e ladder (incl. HF original)
rows = ["| 模式 | ms/step（talker，自然 EOS）↓ | RTF short／medium／long ↓ | decoder ms（medium）↓ | peak GiB ↓ |", "|---|---:|---|---:|---:|"]
mod = {}
for m, lab in [("hf", "HF 原版 generate（eager，bf16）"), ("fast-eager", "team fast generator，無 Graph／Triton"), ("fast-eager-triton", "＋Triton"), ("fast-graph", "＋CUDA Graph（無 Triton）"), ("fast", "team fast path（Graph＋Triton）")]:
    fs = sorted(glob.glob(str(E2E / f"{m}_r*.json")))
    if not fs: continue
    js = [json.load(open(f)) for f in fs]
    ms = st.median(j[c]["talker_ms_per_step"] for j in js for c in ("short", "medium", "long"))
    rt = [st.median(j[c]["rtf"] for j in js) for c in ("short", "medium", "long")]
    dec = st.median(j["medium"]["decode_s"] for j in js) * 1000
    pk = st.median(j["_meta"]["peak_mem_gib"] for j in js)
    mod[m] = dict(ms_step=ms, rtf=rt, dec_ms=dec, repeats=len(js))
    rows.append(f"| {lab}（{len(js)} 次） | {ms:.2f} | {rt[0]:.3f}／{rt[1]:.3f}／{rt[2]:.3f} | {dec:.0f} | {pk:.2f} |")
frag["hf_ladder"] = "\n".join(rows)
summ = {n: dict(marginal_median=val(n)[0], min=val(n)[1], max=val(n)[2], rounds=val(n)[3], rtf_medium=e2e(n), ttfa_medium=ttfa(n), peak_GiB=peak(n)) for n in by}
json.dump(dict(configs=summ, e2e_modes=mod), open(OUT / "ablation_summary.json", "w"), indent=1, ensure_ascii=False)
for k, v in frag.items(): (OUT / f"frag_{k}.md").write_text(v + "\n", encoding="utf-8")
print("\n\n".join(f"### {k}\n{v}" for k, v in frag.items()))
