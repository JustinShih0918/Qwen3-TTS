"""ncu long-form CSVs (run_bn.sh ... ncu) -> roofline_summary.json + roofline.png
usage: python ncu_roofline.py <bn_dir> <out_png> [out_json]
Per kernel: time = gpu__time_duration, bytes = dram read+write, FLOP = 2*ffma+fadd+fmul (fp32) + 2*hfma+hadd+hmul (half, per thread-inst) + tensor ops (ncu 'ops').
Points are kernel families (name up to '(' / 48 chars) summed over the profiled range (the last 2 x kernels/frame launches = 2 decode frames; prefill dropped).
Roofs: DRAM 896 GB/s (spec) and 768 GB/s (measured device copy, cp_reuse_lab), FP32 = 70 SM x 128 lanes x 2 x SM clock (ncu sm__cycles_elapsed.per_second)."""
import csv, json, re, sys, collections
from pathlib import Path
D = Path(sys.argv[1]); PNG = sys.argv[2]; OUTJ = sys.argv[3] if len(sys.argv) > 3 else str(D / "roofline_summary.json")
CFG = [("ncu_bf16_hf", "HF 原版 (eager)", "#d94a4a", "x"), ("ncu_bf16", "team fast path", "#e08a1e", "s"), ("ncu_cp4qad_h8_T8", "+ 量化", "#7a5aa6", "D"),
       ("ncu_koptT", "+ kopt (koptT)", "#2f6fb0", "o"), ("ncu_kopt_T4tc_qg_K12h", "+ 速度選項", "#1f9d6b", "^")]
TC_PAD = 16   # tc_gemv issues m16n8k16 with 1 valid activation row of 16 (B = 1): ncu counts the padded ops; /16 gives the useful FLOP (AI then matches kv_gemv's ~4 FLOP/B for W4)
SM = 70; LANES = 128; BW_SPEC = 896e9; BW_MEAS = 768e9

def fam(n):
    n = re.sub(r"^void ", "", n); n = n.split("(")[0]; n = re.sub(r"<.*", "", n); n = n.replace("std::enable_if", "gemvx").strip()
    return n[:48] or "?"

def load(p):
    ks = collections.OrderedDict()
    for r in csv.reader(open(p, encoding="utf-8", errors="replace")):
        if len(r) > 14 and r[0].isdigit():
            k = ks.setdefault(r[0], dict(name=r[4], m={}))
            try: k["m"][r[12]] = float(r[14].replace(",", ""))
            except ValueError: pass
    return list(ks.values())

def unit(m, key):  # gpu__time_duration in ns ('nsecond'), bytes in 'byte' (ncu may switch to Kbyte/Mbyte: normalised by the writer's unit column below)
    return m.get(key, 0.0)

out = {}; fams = {}
for stem, label, col, mk in CFG:
    p = D / f"{stem}.csv"
    if not p.exists(): continue
    rows = list(csv.reader(open(p, encoding="utf-8", errors="replace")))
    scale_t = {}; scale_b = {}
    ks = collections.OrderedDict()
    for r in rows:
        if len(r) > 14 and r[0].isdigit():
            k = ks.setdefault(r[0], dict(name=r[4], m={}, grid=r[8], block=r[7]))
            try: v = float(r[14].replace(",", ""))
            except ValueError: continue
            u = r[13]
            if r[12] == "gpu__time_duration.sum": v *= {"nsecond": 1e-9, "usecond": 1e-6, "msecond": 1e-3, "second": 1}.get(u, 1e-9)
            if r[12].startswith("dram__bytes"): v *= {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9}.get(u, 1)
            if r[12] == "sm__cycles_elapsed.avg.per_second": v *= {"Ghz": 1e9, "Mhz": 1e6, "hz": 1}.get(u.lower().replace("cycle/", ""), 1e9)
            k["m"][r[12]] = v
    if not ks: continue
    kj = D / (stem.replace("ncu_", "kin_") + ".json")                 # keep only the decode frames (the profiled range also holds the prefill)
    if kj.exists():
        kd = json.load(open(kj)); keep = int(round(2 * kd["kernels_per_frame"]))
        ids = list(ks)[-keep:] if keep < len(ks) else list(ks)
        ks = collections.OrderedDict((i, ks[i]) for i in ids)
    agg = collections.OrderedDict()
    clk = [k["m"].get("sm__cycles_elapsed.avg.per_second", 0) for k in ks.values()]
    for k in ks.values():
        m = k["m"]; t = m.get("gpu__time_duration.sum", 0); b = m.get("dram__bytes_read.sum", 0) + m.get("dram__bytes_write.sum", 0)
        fl = (2 * m.get("smsp__sass_thread_inst_executed_op_ffma_pred_on.sum", 0) + m.get("smsp__sass_thread_inst_executed_op_fadd_pred_on.sum", 0) + m.get("smsp__sass_thread_inst_executed_op_fmul_pred_on.sum", 0)
              + 2 * m.get("smsp__sass_thread_inst_executed_op_hfma_pred_on.sum", 0) + m.get("smsp__sass_thread_inst_executed_op_hadd_pred_on.sum", 0) + m.get("smsp__sass_thread_inst_executed_op_hmul_pred_on.sum", 0)
              + (m.get("sm__ops_path_tensor_src_bf16_dst_fp32.sum", 0) + m.get("sm__ops_path_tensor_src_fp16_dst_fp32.sum", 0)) / (TC_PAD if "tc_gemv" in k["name"] else 1))
        a = agg.setdefault(fam(k["name"]), dict(n=0, t=0.0, b=0.0, fl=0.0, dram_pct=0.0, occ=0.0, grid=k["grid"]))
        a["n"] += 1; a["t"] += t; a["b"] += b; a["fl"] += fl; a["dram_pct"] += m.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", 0) * t; a["occ"] += m.get("sm__warps_active.avg.pct_of_peak_sustained_active", 0) * t
    T = sum(a["t"] for a in agg.values()); B = sum(a["b"] for a in agg.values()); FL = sum(a["fl"] for a in agg.values())
    peak32 = SM * LANES * 2 * (sorted(clk)[len(clk) // 2] or 2.9e9)
    out[stem] = dict(label=label, kernels=len(ks), gpu_time_ms=T * 1e3, dram_MB=B / 1e6, GFLOP=FL / 1e9, AI=FL / B if B else 0, GFLOPs=FL / T / 1e9 if T else 0, GBs=B / T / 1e9 if T else 0, peak_fp32_GFLOPs=peak32 / 1e9,
                     families=[dict(name=n, n=a["n"], time_us=a["t"] * 1e6, time_pct=a["t"] / T * 100, MB=a["b"] / 1e6, AI=(a["fl"] / a["b"] if a["b"] else 0), GFLOPs=a["fl"] / a["t"] / 1e9 if a["t"] else 0,
                                    GBs=a["b"] / a["t"] / 1e9 if a["t"] else 0, dram_pct=a["dram_pct"] / a["t"] if a["t"] else 0, occ_pct=a["occ"] / a["t"] if a["t"] else 0, grid=a["grid"])
                               for n, a in sorted(agg.items(), key=lambda kv: -kv[1]["t"])[:14]])
    fams[stem] = agg
json.dump(out, open(OUTJ, "w"), indent=1, ensure_ascii=False)
for s, v in out.items():
    print(f"{v['label']:22s} kernels {v['kernels']:5d}  gpu {v['gpu_time_ms']:7.2f} ms  DRAM {v['dram_MB']:8.1f} MB  AI {v['AI']:.2f} FLOP/B  {v['GFLOPs']:.0f} GFLOP/s  {v['GBs']:.0f} GB/s")
    for f in v["families"][:5]: print(f"     {f['time_pct']:5.1f}%  n={f['n']:4d}  {f['GBs']:6.0f} GB/s  DRAM {f['dram_pct']:4.1f}%  AI {f['AI']:5.2f}  {f['name']}")

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Noto Sans CJK TC", "DejaVu Sans"]; plt.rcParams["axes.unicode_minus"] = False; plt.rcParams["axes.formatter.use_mathtext"] = False
fig, ax = plt.subplots(1, 2, figsize=(15.5, 6.2))
pk = max(v["peak_fp32_GFLOPs"] for v in out.values())
x = np.logspace(-2, 3, 200)
for a in ax:
    a.plot(x, np.minimum(BW_SPEC / 1e9 * x, pk), color="k", lw=1.4); a.plot(x, np.minimum(BW_MEAS / 1e9 * x, pk), color="k", lw=1, ls="--")
    a.text(0.013, BW_SPEC / 1e9 * 0.013 * 1.25, "DRAM 896 GB/s（規格）", rotation=33, fontsize=8); a.text(0.05, BW_MEAS / 1e9 * 0.05 * 0.55, "768 GB/s（實測 copy）", rotation=33, fontsize=8)
    a.axhline(pk, color="k", lw=1.4); a.text(0.012, pk * 1.12, f"FP32 CUDA core {pk/1e3:.0f} TFLOP/s", fontsize=8)
    a.set_xscale("log"); a.set_yscale("log"); a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}")); a.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}")); a.set_xlim(0.01, 1000); a.set_ylim(0.5, pk * 3); a.set_xlabel("arithmetic intensity（FLOP / DRAM byte）"); a.set_ylabel("achieved GFLOP/s ↑")
    a.spines[["top", "right"]].set_visible(False)
for stem, label, col, mk in CFG:
    if stem not in out: continue
    v = out[stem]
    ax[0].scatter([v["AI"]], [v["GFLOPs"]], s=190, marker=mk, color=col, edgecolor="k", zorder=5, label=f"{label}：{v['GBs']:.0f} GB/s、{v['gpu_time_ms']/2:.2f} ms/frame(ncu)")
    big = [f for f in v["families"] if f["time_pct"] >= 3 and f["AI"] > 0 and f["GFLOPs"] > 0]
    ax[1].scatter([f["AI"] for f in big], [f["GFLOPs"] for f in big], s=[30 + f["time_pct"] * 5 for f in big], marker=mk, color=col, alpha=0.75, edgecolor="k", lw=0.5, label=label)
ax[0].set_title("每個配置的整體位置（全部 kernel 合計）"); ax[0].legend(fontsize=7.5, loc="lower right", frameon=False)
ax[1].set_title("主要 kernel family（面積隨時間占比，只畫 3% 以上）"); ax[1].legend(fontsize=8, loc="lower right", frameon=False)
fig.suptitle("RTX 5070 Ti roofline（ncu，B = 1 decode；ncu 逐 kernel 重放，絕對時間僅作比例參考）", fontsize=10); fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(PNG, dpi=150); print("saved", PNG)
