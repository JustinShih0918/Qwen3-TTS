"""Offline analysis of bn_prof.py --kind kineto dumps -> bn_summary.json + bottleneck_shift.png
usage: python bn_analyze.py <bn_dir> <out_png> [out_json]
Per frame: wall ms (graph-replay wall from the same run), kernel time by class (exclusive attribution when kernels overlap, e.g. PDL: each instant
belongs to the earliest-started running kernel (PDL successors start early and only wait)), GPU idle (no kernel running = launch / dependency / host-sync gaps), and a Talker / CP split
(CP segment = events from the Talker's sampler to the 15th CP sample; the Talker segment is the longest run of events between two samplers)."""
import json, sys, re, statistics as st
from pathlib import Path

D = Path(sys.argv[1]); PNG = sys.argv[2]; OUTJ = sys.argv[3] if len(sys.argv) > 3 else str(D / "bn_summary.json")
CFG = [  # (file, label)
    ("kin_bf16_hf", "HF 原版\n(eager)"), ("kin_fast-eager", "team fast\n(eager)"), ("kin_bf16", "team fast\n(Graph+Triton)"),
    ("kin_cp4qad_h8_T8", "+ 量化\n(W4 QAD/W8)"), ("kin_koptT", "+ kopt\n(koptT)"), ("kin_kopt_T4tc_qg_K12h", "+ 速度選項\n(T4+K12h)")]
CLS = ["GEMV/GEMM（權重串流）", "attention", "sampling", "norm／elementwise／其他", "GPU idle（launch／同步）"]

def klass(n):
    l = n.lower()
    if "sample" in l or "topk" in l: return 2
    if any(s in l for s in ("gemv", "gemm", "cutlass", "tc_gemv", "kv_gemv")): return 0
    if any(s in l for s in ("flash", "attn", "softmax")): return 1
    return 3

def attribute(ev):
    """ev: list of (start, dur, name) sorted by start -> per-event exclusive time (earliest-started wins: a PDL successor launched early only waits at griddepcontrol.wait) and idle slices [(t0, t1)]."""
    pts = sorted({e[0] for e in ev} | {e[0] + e[1] for e in ev})
    excl = [0.0] * len(ev); idle = []
    import heapq
    h = []; j = 0
    for a, b in zip(pts, pts[1:]):
        while j < len(ev) and ev[j][0] <= a:
            heapq.heappush(h, (ev[j][0], j)); j += 1
        while h and ev[h[0][1]][0] + ev[h[0][1]][1] <= a: heapq.heappop(h)
        if h: excl[h[0][1]] += b - a
        else: idle.append((a, b))
    return excl, idle

out = {}
for stem, label in CFG:
    f = D / f"{stem}.json"
    if not f.exists(): continue
    d = json.load(open(f)); F = d["frames"]; wall = d["wall_ms_per_frame"]
    r = dict(label=label.replace("\n", " "), wall_ms_per_frame=wall, kernels_per_frame=d["kernels_per_frame"], kernel_sum_ms_per_frame=d["kernel_busy_ms"] / F)
    if d["kernels_per_frame"] > 3000:     # eager: ~no overlap, slice is < 1 frame -> use whole-run aggregates
        cl = [0.0] * 4
        for n, v in d["agg"].items(): cl[klass(n)] += v["us"] / 1000 / F
        r["class_ms"] = cl + [max(wall - sum(cl), 0.0)]
        r["phase_ms"] = None
    else:
        ev = [(e["s"], e["d"], e["n"]) for e in d["mid"]]
        sm = [i for i, e in enumerate(ev) if "sample" in e[2] or "topk" in e[2]]
        diffs = [b - a for a, b in zip(sm, sm[1:])]
        big = [k + 1 for k, x in enumerate(diffs) if x > 3 * st.median(diffs)]   # index (in sm) of the Talker sampler of each frame
        if len(big) < 3: raise SystemExit(f"{stem}: cannot segment frames")
        per = round(len(sm) / max(len(big), 1)) if False else None
        # frame boundary = just after the last CP sample before each Talker sampler
        starts = [sm[k - 1] + 1 for k in big]            # first event after the previous frame's last CP sample
        lo, hi = starts[0], starts[-1]; K = len(starts) - 1
        seg = ev[lo:hi]; excl, idle = attribute(seg); off = lo
        tal_s = {sm[k] for k in big}                      # Talker sampler event ids
        cl = [0.0] * 4; ph = {"talker": 0.0, "cp": 0.0}
        cur = "talker"; role = {}
        for i in range(lo, hi):                           # walk events: before a Talker sampler (inclusive) = Talker, after it = CP
            role[i] = cur
            if i in tal_s: cur = "cp"
            if i + 1 in set(starts): cur = "talker"
        for i, e in enumerate(seg):
            cl[klass(e[2])] += excl[i]; ph[role[off + i]] += excl[i]
        t_idle = sum(b - a for a, b in idle); span = (seg[-1][0] + seg[-1][1] - seg[0][0])
        scale = wall / (span / 1000 / K) if span else 1.0         # slice span/frame vs profiled-run wall/frame (small host sync gaps outside the slice)
        r["class_ms"] = [x / 1000 / K for x in cl] + [t_idle / 1000 / K]
        r["phase_ms"] = dict(talker=ph["talker"] / 1000 / K, cp=ph["cp"] / 1000 / K, idle=t_idle / 1000 / K)
        r["slice_ms_per_frame"] = span / 1000 / K
        r["frames_in_slice"] = K
        # idle also absorbs the per-frame host sync that the in-slice span does not see: report the remainder against wall
        r["unaccounted_vs_wall_ms"] = wall - span / 1000 / K
    out[stem] = r
json.dump(out, open(OUTJ, "w"), indent=1, ensure_ascii=False)
for k, v in out.items():
    print(f"{v['label']:34s} wall {v['wall_ms_per_frame']:7.3f}  class(ms) " + " ".join(f"{x:6.3f}" for x in v["class_ms"]) + ("  phase " + " ".join(f"{k2}={x:.3f}" for k2, x in v["phase_ms"].items()) if v["phase_ms"] else ""))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "DejaVu Sans"]; plt.rcParams["axes.unicode_minus"] = False
COL = ["#2f6fb0", "#e08a1e", "#7a5aa6", "#8c8c8c", "#d94a4a"]
keys = [k for k, _ in CFG if k in out]
fig, ax = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw=dict(width_ratios=[1.0, 1.25, 1.25]))
def stack(a, ks, norm):
    bot = [0] * len(ks)
    for c in range(5):
        vals = [out[k]["class_ms"][c] for k in ks]
        if norm: vals = [v / sum(out[k]["class_ms"]) * 100 for v, k in zip(vals, ks)]
        a.bar(range(len(ks)), vals, bottom=bot, color=COL[c], label=CLS[c], width=0.62)
        for i, (v, b) in enumerate(zip(vals, bot)):
            if v > (4 if norm else max(sum(out[k]['class_ms']) for k in ks) * 0.045): a.text(i, b + v / 2, f"{v:.0f}%" if norm else f"{v:.2f}", ha="center", va="center", color="white", fontsize=8)
        bot = [x + y for x, y in zip(bot, vals)]
    a.set_xticks(range(len(ks))); a.set_xticklabels([out[k]["label"].replace(" (", "\n(").replace("  ", "\n") for k in ks], fontsize=7)
    return bot
b0 = stack(ax[0], keys, False); ax[0].set_title("每 frame 時間（ms ↓，全部配置）"); ax[0].set_ylabel("ms / frame ↓")
for i, v in enumerate(b0): ax[0].text(i, v + 1, f"{v:.1f}", ha="center", fontsize=8)
zk = [k for k in keys if k not in ("kin_bf16_hf", "kin_fast-eager")]
b1 = stack(ax[1], zk, False); ax[1].set_title("放大：已有 CUDA Graph 的配置（ms ↓）")
for i, v in enumerate(b1): ax[1].text(i, v + 0.08, f"{v:.2f}", ha="center", fontsize=8)
stack(ax[2], keys, True); ax[2].set_title("時間占比（% of wall，瓶頸轉移）"); ax[2].set_ylim(0, 100)
ax[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8, frameon=False)
for a in ax[:2]: a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Bottleneck 轉移：HF eager 受 launch／Python 限制 → Graph 後 GEMV 權重串流 → 量化後 attention／小 kernel／idle 變重 → kopt 後剩 GEMV 本體", fontsize=10)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(PNG, dpi=150); print("saved", PNG)
